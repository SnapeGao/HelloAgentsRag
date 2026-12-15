"""建库脚本：把 hello-agents-main 的 Markdown/Python 源文件切块、向量化，存成 FAISS 索引。

运行方式（项目根目录）：
    python -m src.ingest

产物：
    faiss_index/index.faiss + index.pkl —— 由 graph.py 的 FAISS.load_local 加载。

这是 RAG 的「离线索引」阶段，只需在数据变化时重跑；
graph.py 负责「在线查询」阶段，每次对话都会用这里的索引。
"""

import os,re,argparse,zipfile
from pydantic import SecretStr
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# 注入 .env 中的 EMBED_* 变量，供下面 os.environ[...] 读取。
load_dotenv()

# 被索引的仓库目录（相对项目根目录）。
# 已挪进 resource/，路径同步更新；load_documents 用 relative_to(repo) 算相对路径，
# 所以 id 仍是 "docs/..." 开头，第 6 步标注的 answer_id 不受影响。
REPO_ROOT=Path("resource/hello-agents-main")

# 向量库输出目录，必须与 graph.py 的 DB_PATH 一致。
DB_PATH="faiss_index"

# 英文版文件名形如 Chapter1-xxx.md，用正则识别并在中文库里排除，
# 避免中英文重复内容同时进入索引、干扰检索结果。
ENGLISH_PATTERN = re.compile(r"^Chapter\d+-")   # 英文版文件名特征

# 电子书目录：只用中文书，和 docs 的 md 格式不同，走独立的 load_books 解析。
# ENbook_data 暂不入库——英文书切块参数与中文不同，且会挤占 top-k，
# 先用中文库把评估跑通，之后再决定是否单独建英文库。
BOOK_DIR = Path("resource/CNbook_data")

def collect_files(repo:Path)->list[Path]:
    """收集待索引的源文件。

    参数：
        repo: 仓库根目录 Path。

    返回：
        Path 列表，包含：
        - docs/ 下所有 .md，但排除英文版；
        - code/ 下所有 .py。
    """
    files:list[Path]=[]
    # docs/ 下中文 排除英文 md
    for p in (repo / "docs").rglob("*.md"):
        # rglob 递归匹配任意层级；match 只看文件名，命中英文特征就跳过。
        if not ENGLISH_PATTERN.match(p.name):
            files.append(p)
    # code/ 下 .py
    for p in (repo/"code").rglob("*.py"):
        files.append(p)
    return files

def load_documents(files:list[Path],repo:Path)->list[Document]:
    """把每个文件读成 LangChain Document。

    参数：
        files: collect_files 返回的文件列表；
        repo:  仓库根目录，用于计算相对路径。

    返回：
        Document 列表。每个 Document：
        - page_content：文件全文（utf-8 读取）；
        - metadata：source 和 id 都记为相对路径，如 "docs/第1章.md"。
          相对路径比绝对路径稳定，换机器也能用。
    """
    docs:list[Document]=[]
    for p in files:
        rel=p.relative_to(repo).as_posix()  # 统一成正斜杠，跨平台一致
        docs.append(Document(
            page_content=p.read_text(encoding="utf-8"),
            metadata={"source":rel,"id":rel}
        ))
    return docs

def normalize_cjk_spacing(text:str)->str:
    """去掉「汉字之间」被 epub 按字排版的空格，还原因文（如『提 示 词』→『提示词』）。

    用途（B1 数据质量优化的第二步）：
        中文 epub 正文在解析后被按字加空格拆碎（"文 本 切 分 器"、
        "提 示 词 的 类 型"）。验证发现：
        - BM25 词项匹配因此对不上（单独 top-4 命中率仅 0.48）；
        - 向量检索的语义也被稀释，是 3 道漏检题的真正病根。
        在 embed 之前把汉字间的空格去掉，让查询与文档落在同一语言形态。

    参数：
        text: Document.page_content 全文。

    返回：
        清洗后的文本。只动「汉字 空格 汉字」这一处，其余原样。

    为什么只匹配汉字之间（(?<=[汉])空格+(?=[汉])）：
        教程 md 里有大量合法空格——标题"第一章 初识智能体"、README 链接文字、
        代码字符串"学习计划 学习经验"——这些空格是有意义的，绝不能吞。
        所以调用处只对 epub 书块（source 带 resource/CNbook_data/）调用本函数，
        教程块原样保留（验证：教程块零变化）。

    坑：
        - 必须在「编号之后」调用：本函数只改 page_content 不改 id，
          放在 split_documents 末尾才不会影响 50 个已标注的 answer_id。
        - 不改切块边界：清洗在切块完成后进行，chunk 数/id 都不变。
    """
    return re.sub(r"(?<=[\u4e00-\u9fff])[ \u3000]+(?=[\u4e00-\u9fff])","",text)

def is_stub_chunk(text:str)->bool:
    """判断一个切块是不是「空壳标题块」——正文只有一行书名/章节标题，没有实质内容。

    用途（B1 检索优化的根治手段）：
        epub 每章标题被切成独立块，形如「【第2章 大模型驱动的Agent技术框架】」，
        或解析失败留下的「【未知】」。这类块正文只有标题，但因为标题词和
        问题里的关键词高度重合，向量检索会把它排到 top-1，霸占坑位把真正的
        正文块挤出去——这正是第6步评估里 4 道漏检题的共同病根。
        在切块后、建库前把它们剔除，检索结果才会被正文块占据。

    参数：
        text: Document.page_content 全文。

    返回：
        True  = 纯标题空壳块，应丢弃；
        False = 有实质正文，保留。

    判定规则（全库验证过）：
        去掉首尾空白后，整块形如「【任意内容】」——以【开头、】结尾，
        中间不含别的正文——即判为空壳。
        验证数据（7145 块）：命中 230 块，全是标题块，50 个评估 gold 零误伤。

    坑：
        - 判定必须在「编号之后」做，不能在编号之前。cut 掉块会让后续块
          下标前移；若先过滤再编号，所有 id 的 #n 都会变，第6步标注的
          50 个 answer_id 全部失效、要重标。保留原编号则 gold 原样有效。
        - 不能用「长度 < N 字」当规则：教程里的代码块、短定义也有短块，
          会误伤。只认「纯【】包裹」这个 epub 标题特征，精准且不碰教程。
    """
    s=text.strip()
    # fullmatch：整行必须是一个完整的【...】；中间允许任意字符（含书名号里的空格）
    # 但不能有【】之外的正文。{1,80} 限制标题长度，避免误吞正常段落。
    return bool(re.fullmatch(r"【[^】]{1,80}】",s))

def split_documents(docs:list[Document])->list[Document]:
    """把整篇文档切成适合检索的小块，并给每块编唯一 id。

    为什么要切块：
        - 整篇文章太长，向量表达会稀释主题，检索精度下降；
        - Embedding 模型有输入长度上限；
        - 一次只把相关片段塞进 prompt，节省 token。

    参数：
        docs: load_documents 产出的整篇文档列表。

    返回：
        切块后的 Document 列表，metadata["id"] 形如 "docs/第1章.md#0"。
    """
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=500,        # 每块目标字符数
        chunk_overlap=50,      # 相邻块重叠 50 字符，避免一句话被切断后语义丢失
        # 分隔符按优先级从大到小：优先在空行切，其次换行、句号、逗号、空格，
        # 最后才按字符硬切，尽量保持语义完整。
        separators=["\n\n","\n","。","，"," ","",],
    )
    chunks=splitter.split_documents(docs)

    # 为同一源文件内的每个块编号，生成全局唯一 id。
    # 这个 id 会写进检索结果的【出处：...】，是后续做评估、
    # 回溯「答案来自哪一块」的地基 —— 没有唯一 id 就无法自动核对引用是否正确。
    counter:dict[str,int]={}
    for c in chunks:
        src:str=c.metadata["source"]
        n=counter.get(src,0)
        counter[src]=n+1
        c.metadata["id"]=f"{src}#{n}" # 唯一id，评估地基

    # B1 优化：剔除 epub 空壳标题块（正文只有一行【标题】）。
    # 位置很关键——放在编号「之后」：保留块的 id 不变，第6步的 50 个
    # answer_id 继续有效，不用重新标注；只把这些垃圾块从建库列表里去掉。
    before=len(chunks)
    chunks=[c for c in chunks if not is_stub_chunk(c.page_content)]
    dropped=before-len(chunks)
    if dropped:
        print(f"[B1] 已剔除 {dropped} 个空壳标题块（{before} → {len(chunks)} 块）")

    # B1 第二步：修复 epub 的按字拆字空格。只处理书块（source 带 CNbook_data），
    # 教程 md 的合法空格（章节标题、目录链接、代码字符串）原样保留。
    # 放在编号/过滤之后 → id 不变，50 个 answer_id 继续有效、无需重标。
    cleaned=0
    for c in chunks:
        if "CNbook_data" in c.metadata["source"]:
            fixed=normalize_cjk_spacing(c.page_content)
            if fixed!=c.page_content:
                c.page_content=fixed
                cleaned+=1
    if cleaned:
        print(f"[B1] 已修复 {cleaned} 个 epub 块的拆字空格（教程块不受影响）")
    return chunks

def load_books(book_dir: Path) -> list[Document]:
    """解析 book_data/ 下的电子书，每个章节转成一个 Document。

    用途：把新增的电子书并进向量库，扩充检索语料。
    参数：book_dir —— 电子书目录 Path（相对项目根）。
    返回：Document 列表，metadata["source"] 形如 "book_data/书名.epub::第3章"，
          这样切块后的 id 会带 book_data/ 前缀，检索时能一眼分清"教程"还是"书"。

    为什么用标准库 zipfile 手写、不装 ebooklib：
        epub 本质就是 zip 包 + XHTML 文本；前面已验证正则去标签能提出完整文字，
        零新增依赖（主人不用 pip 装任何包），且能自己控制只保留正文、丢掉封面/版权页。

    已知限制：
        - 只处理 .epub；.mobi 是 Amazon 专有格式，标准库读不了，明确跳过并提示。
        - 正则去标签会把 <pre> 代码块和正文混在一起，对向量检索够用，
          但不要指望它保持代码缩进——这是"检索语料"不是"排版还原"。
    """
    import html  # 标准库：把 &amp; 这类 HTML 实体还原成 &

    docs: list[Document] = []
    # glob 只匹配 epub；mobi 单独统计后提示，不静默忽略。
    for p in sorted(book_dir.glob("*.epub")):
        rel = p.as_posix()  # book_dir 是相对路径，p 形如 "book_data/书名.epub"
        with zipfile.ZipFile(p) as z:
            # 只取 XHTML/HTML 正文页；图片、css、opf 等一律跳过。
            pages = [n for n in z.namelist() if re.search(r"\.(x?html|htm)$", n, re.I)]
            for name in sorted(pages):
                raw = z.read(name).decode("utf-8", "ignore")
                # 先抽章节标题：<title> 或第一个 <h1/h2>，用于出处标注。
                title_m = re.search(r"<title[^>]*>(.*?)</title>", raw, re.S | re.I)
                if not title_m:
                    title_m = re.search(r"<h[12][^>]*>(.*?)</h[12]>", raw, re.S | re.I)
                title = re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""
                # 去标签 → 还原实体 → 压缩空白。
                text = re.sub(r"<[^>]+>", " ", raw)
                text = html.unescape(text)
                text = re.sub(r"\s+", " ", text).strip()
                # 过滤封面/版权页/空页：少于 100 字的页没有检索价值。
                if len(text) < 100:
                    continue
                # 把章节名拼进正文，让向量里带上章节语义，检索命中后出处也更清晰。
                page_content = f"【{title or name}】\n{text}" if title else text
                docs.append(Document(
                    page_content=page_content,
                    metadata={"source": f"{rel}::{title or name}"},
                ))
    # mobi 提示：不静默跳过，明确告诉主人哪些书没进库。
    mobis = [p.name for p in book_dir.glob("*.mobi")]
    if mobis:
        print("以下 mobi 未处理（需先用 Calibre 等转成 epub）：")
        for name in mobis:
            print(f"  - {name}")
    return docs

def build_embeddings() -> OpenAIEmbeddings:
    """构造 embedding，建库与增量入库共用，保证参数完全一致。

    为什么必须共用：查询时 graph.py 用的是同一组参数；
    一旦这里的 model / check_embedding_ctx_length 与查询端不一致，
    新加的向量和旧向量就不在同一空间，检索会失真。
    """
    return OpenAIEmbeddings(
        model=os.environ["EMBED_MODEL_ID"],
        api_key=SecretStr(os.environ["EMBED_API_KEY"]),
        base_url=os.environ["EMBED_BASE_URL"],
        check_embedding_ctx_length=False,
        chunk_size=20,
    )

def add_books(book_dir: Path):
    """增量把电子书加入现有向量库——不重建、不重复给教程块计费。

    参数：book_dir —— 电子书目录 Path。
    关键：用 load_local 打开已有库，再 add_documents 追加，最后 save_local 落盘。
          绝不碰 FAISS.from_documents（那会重建全库、把原有 4105 块重新 embed 一遍）。
    坑：重复运行会重复追加同样的块——加完一次就别再跑第二次。
    """
    db_path = Path(DB_PATH)
    if not (db_path / "index.faiss").exists():
        print("未找到现有向量库，请先跑一次全量建库：python -m src.ingest")
        return
    book_docs = load_books(book_dir)
    if not book_docs:
        print("book_data/ 下没有可解析的 epub。")
        return
    chunks = split_documents(book_docs)  # 复用同一套切块 + id 编号逻辑
    db = FAISS.load_local(DB_PATH, build_embeddings(), allow_dangerous_deserialization=True)
    db.add_documents(chunks)             # 只 embed 新块，这是省钱的核心
    db.save_local(DB_PATH)
    print(f"已增量加入 {len(book_docs)} 个章节 / 切出 {len(chunks)} 块 → {DB_PATH}/")

def main(include_books: bool = False):
    """全量重建向量库：收集 → 读取 → 切块 → 向量化 → 保存 → 打印摘要。

    参数：
        include_books —— True：把 book_data/ 的电子书和 git 仓库知识合并建库；
                         False：只建 hello-agents-main（原有行为）。
    注意：本函数用 FAISS.from_documents 全量重建，所有块都会重新 embed、重新计费。
    """
    files=collect_files(REPO_ROOT)
    docs=load_documents(files,REPO_ROOT)

    # 全量重建时把书并进来：书的 source 带 book_data/ 前缀，
    # 和仓库的 docs/... 不重名，split_documents 里 id 编号不会冲突。
    if include_books:
        book_docs = load_books(BOOK_DIR)
        docs += book_docs
        print(f"并入电子书 {len(book_docs)} 个章节（仓库文件 {len(files)} 个）")

    chunks=split_documents(docs)

    # 建库用的 embeddings：复用 build_embeddings，确保与增量入库、graph.py 查询
    # 三者参数完全一致（model / check_embedding_ctx_length 任一不同都会检索失真）。
    embeddings = build_embeddings()

    # 向量化全部切块并构建 FAISS 索引。
    db=FAISS.from_documents(chunks,embeddings)
    db.save_local(DB_PATH)  # 落盘到 faiss_index/，供 graph.py 加载

    print(f"文件数:{len(files)} 文档数:{len(docs)} 切块数:{len(chunks)}")
    for c in chunks[:3]:
        # 打印前 3 块做抽样检查：id 是否唯一、内容是否来自预期文件。
        # chr(10) 是换行符，替换成空格便于单行显示。
        print(f"  {c.metadata['id']}  |  {c.page_content[:50].replace(chr(10), ' ')}")
    print(f"已存到 {DB_PATH}/")

if __name__=="__main__":
    # 三种模式，命令行开关分发：
    #   python -m src.ingest         —— 只重建教程库（不含书），全部块重新 embed
    #   python -m src.ingest --books —— 增量加书到现有库（省钱，但会重复追加）
    #   python -m src.ingest --all   —— 删库后一次性重建：教程 + 书合并（你现在要的）
    parser = argparse.ArgumentParser(description="向量库建库 / 增量加书 / 全量重建")
    parser.add_argument("--books", action="store_true", help="增量加入 book_data/ 的电子书")
    parser.add_argument("--all", action="store_true", help="全量重建：git 教程 + 电子书合并建库")
    args = parser.parse_args()
    if args.all:
        main(include_books=True)   # 一步到位，无需先删库
    elif args.books:
        add_books(BOOK_DIR)
    else:
        main()




