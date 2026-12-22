"""建库脚本：把 hello-agents-main 的 Markdown/Python 源文件切块、向量化，存成 FAISS 索引。

运行方式（项目根目录）：
    python -m src.rag.ingest --all --db faiss_index_v2

产物：
    faiss_index_v2/index.faiss + index.pkl —— 由 src/rag/retriever.py 的
    FAISS.load_local 加载（V1 库 faiss_index 已删除，--db faiss_index 仅留作历史对照）。

这是 RAG 的「离线索引」阶段，只需在数据变化时重跑；
src/graphs/ 负责「在线查询」阶段，每次对话都会用这里的索引。
"""

import os, re, argparse, zipfile
from pydantic import SecretStr
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)
from dotenv import load_dotenv

# 注入 .env 中的 EMBED_* 变量，供下面 os.environ[...] 读取。
load_dotenv()

# 被索引的仓库目录（相对项目根目录）。
# 已挪进 resource/，路径同步更新；load_documents 用 relative_to(repo) 算相对路径，
# 所以 id 仍是 "docs/..." 开头，第 6 步标注的 answer_id 不受影响。
REPO_ROOT = Path("resource/hello-agents-main")

# 向量库输出目录（V1 历史对照用；线上检索已切 DB_PATH_V2，见 src/rag/retriever.py）。
DB_PATH = "faiss_index"

# V2 切分策略的副本库路径：按标题两级切分，独立于主库。
# 为什么不直接覆盖主库：切分算法改变会让块的边界/数量变化，
# 已标注 GT 对应的内容也会变，指标必须重新测。
# V1 库已删除，线上检索（retriever.py）现默认加载本库。
DB_PATH_V2 = "faiss_index_v2"

# 英文版文件名形如 Chapter1-xxx.md，用正则识别并在中文库里排除，
# 避免中英文重复内容同时进入索引、干扰检索结果。
ENGLISH_PATTERN = re.compile(r"^Chapter\d+-")  # 英文版文件名特征

# 电子书目录：只用中文书，和 docs 的 md 格式不同，走独立的 load_books 解析。
# ENbook_data 暂不入库——英文书切块参数与中文不同，且会挤占 top-k，
# 先用中文库把评估跑通，之后再决定是否单独建英文库。
BOOK_DIR = Path("resource/CNbook_data")


def collect_files(repo: Path) -> list[Path]:
    """收集待索引的源文件。

    参数：
        repo: 仓库根目录 Path。

    返回：
        Path 列表，包含：
        - docs/ 下所有 .md，但排除英文版；
        - code/ 下所有 .py。
    """
    files: list[Path] = []
    # docs/ 下中文 排除英文 md
    for p in (repo / "docs").rglob("*.md"):
        # rglob 递归匹配任意层级；match 只看文件名，命中英文特征就跳过。
        if not ENGLISH_PATTERN.match(p.name):
            files.append(p)
    # code/ 下 .py
    # 先不入库代码
    # for p in (repo / "code").rglob("*.py"):
    #     files.append(p)
    return files


def load_documents(files: list[Path], repo: Path) -> list[Document]:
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
    docs: list[Document] = []
    for p in files:
        rel = p.relative_to(repo).as_posix()  # 统一成正斜杠，跨平台一致
        docs.append(
            Document(
                page_content=p.read_text(encoding="utf-8"),
                metadata={"source": rel, "id": rel},
            )
        )
    return docs


def normalize_cjk_spacing(text: str) -> str:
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
    return re.sub(r"(?<=[\u4e00-\u9fff])[ \u3000]+(?=[\u4e00-\u9fff])", "", text)


def is_stub_chunk(text: str) -> bool:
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
    s = text.strip()
    # fullmatch：整行必须是一个完整的【...】；中间允许任意字符（含书名号里的空格）
    # 但不能有【】之外的正文。{1,80} 限制标题长度，避免误吞正常段落。
    return bool(re.fullmatch(r"【[^】]{1,80}】", s))


def html_to_markdown(raw: str) -> str:
    """把 epub 内的 XHTML 页转成「带 markdown 标题」的纯文本。

    用途：让电子书也能走和教程 md 一样的两级切分（先按标题分节）。
    原来的 load_books 用 re.sub("<[^>]+>", " ", raw) 一把抹掉所有标签，
    连 <h1>/<h2>/<h3> 表达的标题层级也没了——结果 2810 个书块里
    只有 1 块含 markdown 标题，MarkdownHeaderTextSplitter 对它完全无效。

    三步顺序是关键，换一步就失效：
      1) 先把 <h1>/<h2>/<h3> 换成 #/##/###，并让标题独占一行。
         必须在去标签之前做：一旦 re.sub 抹掉 "<...>"，标题信息永久丢失。
      2) 再去其余标签（p/div/span 等），保留正文。
      3) 按行压缩空白，但保留换行符 \\n。
         MarkdownHeaderTextSplitter 靠「行首 #」识别标题；
         旧代码 re.sub(r"\\s+", " ", text) 会把换行一起压成空格，标题就废了。

    参数：
        raw: XHTML 页的原始字符串（已 decode 为 utf-8）。
    返回：
        保留 # 标题层级、按行组织的纯文本。
    """
    import html  # 标准库：把 &amp; &lt; 这类实体还原成字符

    text = raw
    # 第 1 步：h1/h2/h3 → #/##/###，前后补 \n 让标题独占一行。
    # re.S 让 (.*?) 能跨行匹配标题内的嵌套标签；re.I 兼容 <H1> 大写。
    # 捕获组里的嵌套标签（如 <span>标题</span>）下一步会被统一去掉。
    for lvl in (1, 2, 3):
        text = re.sub(
            rf"<h{lvl}[^>]*>(.*?)</h{lvl}>",
            lambda m, l=lvl: f"\n{'#' * l} {re.sub(r'<[^>]+>', '', m.group(1)).strip()}\n",
            text,
            flags=re.S | re.I,
        )

    # 第 2 步：去掉其余所有标签，实体还原。
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)

    # 第 3 步：逐行压缩行内空白，但保留行结构（splitlines + join）。
    # 不能用 re.sub(r"\s+", " ") —— 那会把 \n 也吃掉，标题识别就失效。
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def split_by_heading(doc: Document) -> list[Document]:
    """两级切分：第一级按 markdown 标题分节，第二级按字符数切块。

    用途：教程 md 与电子书（经 html_to_markdown 处理）共用这一套，
    让标题进入 metadata 而不是混在正文里——这是 V2 相对旧策略的核心改进。

    两级切分缺一不可：
      - 只有第一级：一个长章节可能几千字，超过 embedding 输入上限、主题被稀释；
      - 只有第二级：就是旧策略，标题混进正文（教程 43.5% 的块中招）。

    参数：
        doc: load_documents / load_books 产出的整篇 Document，
             page_content 必须含行首 # 标题（md 原生就有，epub 由 html_to_markdown 还原）。
    返回：
        切块列表，每块 metadata 含：
          - source / id：沿用原逻辑（老 id 由 split_documents 统一编号）
          - heading_path：如 "第2章 ReAct > 2.1 原理"，供检索过滤 / 出处标注
          - h1 / h2 / h3：各级标题原文，MarkdownHeaderTextSplitter 自动填入

    坑：
        - MarkdownHeaderTextSplitter 产出的节 metadata 只有 h1/h2/h3，
          source 是空的；必须手动把 doc.metadata 的 source 并回去，
          否则后面 split_documents 编号时 c.metadata["source"] 会 KeyError。
        - 没有 # 标题的文档（如 .py）它也会返回整篇作为一个节，不会报错，
          所以分流由 split_documents 负责：.py 直接走字符切分，不进这里。
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", ";", "?", "!", " ", ""],
    )

    out: list[Document] = []
    # 第一级：按标题切成"节"，标题从正文移到节 metadata。
    for sec in header_splitter.split_text(doc.page_content):
        # 把各级标题拼成可读路径；没命中的级别是空串，join 时跳过。
        path = " > ".join(v for v in sec.metadata.values() if v)
        # 第二级：节内按 600 字符切，每块继承节 metadata（标题）。
        for chunk in char_splitter.split_documents([sec]):
            # 并回 source，否则编号阶段取不到 source。
            chunk.metadata = {**doc.metadata, **chunk.metadata, "heading_path": path}
            out.append(chunk)
    return out


def split_documents(docs: list[Document]) -> list[Document]:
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
    # V2 分流：按来源决定切法，三类资料各有归处。
    #   - .py 代码：没有 markdown 标题层级，硬套 split_by_heading 只会被注释里的
    #     # 误识别成标题，所以仍走原来的字符切分；
    #   - 教程 .md 与 epub（source 带 CNbook_data）：都含行首 # 标题，
    #     统一走两级切分，标题进 metadata、正文保持干净。
    # 判断顺序：先判 .py（精确），再判 book，其余默认是教程 md。
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,  # 每块目标字符数
        chunk_overlap=80,  # 相邻块重叠 80 字符，避免一句话被切断后语义丢失
        # 分隔符按优先级从大到小：优先在空行切，其次换行、句号、逗号、空格，
        # 最后才按字符硬切，尽量保持语义完整。
        separators=[
            "\n\n",
            "\n",
            "。",
            "，",
            " ",
            "",
        ],
    )
    chunks: list[Document] = []
    for d in docs:
        src = d.metadata["source"]
        if src.endswith(".py"):
            continue
            # 先不切分代码
            # chunks.extend(splitter.split_documents([d]))  # 代码：旧字符切分
        else:
            chunks.extend(split_by_heading(d))  # 教程 md + epub：两级切分

    # 为同一源文件内的每个块编号，生成全局唯一 id。
    # 这个 id 会写进检索结果的【出处：...】，是后续做评估、
    # 回溯「答案来自哪一块」的地基 —— 没有唯一 id 就无法自动核对引用是否正确。
    counter: dict[str, int] = {}
    for c in chunks:
        src: str = c.metadata["source"]
        n = counter.get(src, 0)
        counter[src] = n + 1
        c.metadata["id"] = f"{src}#{n}"  # 唯一id，评估地基

    # B1 优化：剔除 epub 空壳标题块（正文只有一行【标题】）。
    # 位置很关键——放在编号「之后」：保留块的 id 不变，第6步的 50 个
    # answer_id 继续有效，不用重新标注；只把这些垃圾块从建库列表里去掉。
    before = len(chunks)
    chunks = [c for c in chunks if not is_stub_chunk(c.page_content)]
    dropped = before - len(chunks)
    if dropped:
        print(f"[B1] 已剔除 {dropped} 个空壳标题块（{before} → {len(chunks)} 块）")

    # B1 第二步：修复 epub 的按字拆字空格。只处理书块（source 带 CNbook_data），
    # 教程 md 的合法空格（章节标题、目录链接、代码字符串）原样保留。
    # 放在编号/过滤之后 → id 不变，50 个 answer_id 继续有效、无需重标。
    cleaned = 0
    for c in chunks:
        if "CNbook_data" in c.metadata["source"]:
            fixed = normalize_cjk_spacing(c.page_content)
            if fixed != c.page_content:
                c.page_content = fixed
                cleaned += 1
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
                title = (
                    re.sub(r"<[^>]+>", "", title_m.group(1)).strip() if title_m else ""
                )
                # V2：用 html_to_markdown 而非一把抹掉标签。
                # 关键差异：先把 <h1>/<h2>/<h3> 还原成 #/##/### 并保留换行，
                # 后续 split_by_heading 才能按标题分节；旧写法会把标题层级全抹平。
                text = html_to_markdown(raw)
                # 过滤封面/版权页/空页：少于 100 字的页没有检索价值。
                if len(text) < 100:
                    continue
                # V2：不再把「【章节名】」拼进正文。
                # 旧做法 page_content = f"【{title}】\n{text}" 有两处毛病：
                #   1) XHTML 正文里本来就有章节标题，再拼一次造成重复
                #      （实测 "【版权信息】\n版权信息版权信息..."）；
                #   2) 标题混在正文里，无法进 metadata 供过滤/标注。
                # 现在标题由 html_to_markdown 的 # 行承载，切块时自动进 metadata。
                page_content = text
                docs.append(
                    Document(
                        page_content=page_content,
                        metadata={"source": f"{rel}::{title or name}"},
                    )
                )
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
    db = FAISS.load_local(
        DB_PATH, build_embeddings(), allow_dangerous_deserialization=True
    )
    db.add_documents(chunks)  # 只 embed 新块，这是省钱的核心
    db.save_local(DB_PATH)
    print(f"已增量加入 {len(book_docs)} 个章节 / 切出 {len(chunks)} 块 → {DB_PATH}/")


def main(include_books: bool = False, db_path: str = DB_PATH_V2):
    """全量重建向量库：收集 → 读取 → 切块 → 向量化 → 保存 → 打印摘要。

    参数：
        include_books —— True：把 CNbook_data/ 的电子书和 git 教程合并建库；
                         False：只建 hello-agents-main。
        db_path       —— 输出目录。默认 DB_PATH_V2（faiss_index_v2），
                         故意不覆盖主库 faiss_index：V2 切分边界变了，
                         必须先在新库上验证 Hit Rate 再决定是否切换。
    注意：本函数用 FAISS.from_documents 全量重建，所有块都会重新 embed、重新计费。
    """
    files = collect_files(REPO_ROOT)
    docs = load_documents(files, REPO_ROOT)

    # 全量重建时把书并进来：书的 source 带 book_data/ 前缀，
    # 和仓库的 docs/... 不重名，split_documents 里 id 编号不会冲突。
    if include_books:
        book_docs = load_books(BOOK_DIR)
        docs += book_docs
        print(f"并入电子书 {len(book_docs)} 个章节（仓库文件 {len(files)} 个）")

    chunks = split_documents(docs)

    # 建库用的 embeddings：复用 build_embeddings，确保与增量入库、graph.py 查询
    # 三者参数完全一致（model / check_embedding_ctx_length 任一不同都会检索失真）。
    embeddings = build_embeddings()

    # 向量化全部切块并构建 FAISS 索引。
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(db_path)  # 落盘到目标库（默认 faiss_index_v2/）

    print(f"文件数:{len(files)} 文档数:{len(docs)} 切块数:{len(chunks)}")
    for c in chunks[:2]:
        # 打印前 2 块做抽样检查：id 是否唯一、标题是否进了 metadata。
        heading = c.metadata.get("heading_path", "(无标题)")
        print(
            f"  {c.metadata['id']}  |  标题:{heading}  |  {c.page_content[:50].replace(chr(10), ' ')}"
        )
    # 额外抽样一个书块，确认 epub 标题也进了 metadata。
    book_sample = next(
        (c for c in chunks if "CNbook_data" in c.metadata["source"]), None
    )
    if book_sample:
        print(
            f"  [书块样本] {book_sample.metadata['id']}  |  标题:{book_sample.metadata.get('heading_path', '(无)')}"
        )
    print(f"已存到 {db_path}/")


if __name__ == "__main__":
    # 命令行开关分发（正确模块路径是 src.rag.ingest，不是 src.ingest）：
    #   python -m src.rag.ingest        —— 只重建教程库（不含书），写入 faiss_index_v2/
    #   python -m src.rag.ingest --all  —— 一次性重建：教程 + 电子书，写入 faiss_index_v2/
    #   python -m src.rag.ingest --books —— 增量加书到现有库（走旧库，不推荐在 V2 阶段用）
    #   python -m src.rag.ingest --all --db faiss_index —— 显式覆盖主库（验证通过后才会用）
    parser = argparse.ArgumentParser(description="向量库建库 / 增量加书 / 全量重建")
    parser.add_argument(
        "--books", action="store_true", help="增量加入 CNbook_data/ 的电子书"
    )
    parser.add_argument(
        "--all", action="store_true", help="全量重建：git 教程 + 电子书合并建库"
    )
    parser.add_argument(
        "--db",
        default=DB_PATH_V2,
        help=f"输出库目录（默认 {DB_PATH_V2}；验证通过后传 faiss_index 切主库）",
    )
    args = parser.parse_args()
    if args.all:
        main(include_books=True, db_path=args.db)  # 全量重建到目标库
    elif args.books:
        add_books(BOOK_DIR)
    else:
        main(db_path=args.db)
