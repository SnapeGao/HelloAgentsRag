# 切分策略 V2 实现手册：git 教程与电子书都按标题切分

> 本文档是**自包含的手册**：两个问题的答案、改哪里动哪里、每段完整代码（带原理注释）、建库与验证、风险，全部写在下面。照着做即可，不必翻聊天记录。

---

## 0. 先读：代码当前状态（重要）

- 本轮严格按你的要求：**没有改动任何 `.py` 代码文件**。只写了本文档，并提前建好了副本库目录 `faiss_index_v2/`。
- 但必须如实说明：`src/rag/ingest.py` 在**上一轮**会话里已经被改成了这套 V2 实现（`git diff` 可见约 174 行改动），`test/inspect_chunks.py`、`test/t01.py`、`test/t02.py` 也有你此前的改动。
- 因此你有两个选择，自己定：
  1. **回退后照手册重写**：`git checkout -- src/rag/ingest.py`（只回退这个文件，会丢弃上一轮对该文件的改动），再按第 3 节逐处写。
  2. **在现有代码上核对**：不回退，拿第 3 节的代码逐处对照，缺哪段补哪段。
- 无论哪种，主库 `faiss_index/`（28 MB + 6 MB）本轮**完全没有触碰**，可随时回退。

---

## 1. 两个问题的答案

### 1.1 问题一：现在是什么切分策略？有没有更好的？

**当前策略（旧）**：全部集中在 `src/rag/ingest.py` 的 `split_documents()` 函数——

| 代码要素 | 作用 |
| --- | --- |
| `RecursiveCharacterTextSplitter` | `chunk_size=500`、`chunk_overlap=50` |
| 分隔符优先级 | `\n\n` → `\n` → `。` → `，` → 空格 → 硬切 |
| 编号逻辑 | `id = source#n`（评估 `answer_id` 的地基） |
| `is_stub_chunk()` | 过滤纯 `【标题】` 空壳块 |
| `normalize_cjk_spacing()` | 修 epub 按字排版的字间空格 |

**本质：纯字符切分，完全不看标题结构。**

**实测诊断（旧库 6915 块）**：

```
来源分布：教程 md 2281 + 代码 1824 + 电子书 2810
字数 min/中位/max = 1 / 442 / 500
字数 < 20: 52 块    < 50: 130 块    < 100: 317 块
最短块：'。'(1字) / ')\n]'(3字) / '。另外'(3字)
教程 md 含行首 Markdown 标题的块：994 块（43.5%）
epub 含行首 Markdown 标题的块：1 块（2810 块里只有 1 块）
```

**两个病根**：

1. **标题混入正文**：教程 md 本来就是 Markdown，`#` 标题却没被当作结构；分隔符只在空行/换行处切，`# 第2章` 和正文被拼进同一块，稀释向量语义。→ **转 Markdown 解决不了，它本来就是 Markdown；问题在"没按标题切"。**
2. **epub 标题被抹平**：`load_books()` 用 `re.sub(r"<[^>]+>", " ", raw)` 一把抹掉所有 HTML 标签，`<h1>/<h2>` 连同层级一起没了，只在正文前拼一个 `【章节名】`。所以书块里几乎没有 `#`，标题切分器对它无从下手。

**更好的策略：两级切分 + 标题进 metadata**（借鉴 hello-agents 第八章 `_split_paragraphs_with_headings` 的思想）：

- **第一级**：`MarkdownHeaderTextSplitter` 按 `# / ## / ###` 切"节"，标题**移出正文、存进 metadata**（`h1/h2/h3` + 自定义 `heading_path`）。
- **第二级**：`RecursiveCharacterTextSplitter` 在每节内部按 800 字符切块，每块继承所属节的标题 metadata。

**缺一不可**：只有第一级，一个长章节可能几千字（超 embedding 上限、主题被稀释）；只有第二级，就是现状（标题混进正文）。

### 1.2 问题二：上一轮的代码是不是两类资料都按标题切了？逻辑是什么？

**结论：最终方案覆盖了两类资料，但不是靠"同一段代码自动搞定"，而是三条路径分流。** 关键在于两条路进入切分器之前，正文形态不同：

```
路径 A · git 教程 .md
  collect_files() → load_documents()：整篇 .md 原文读进 Document
    → split_by_heading() 第一级按行首 # 切节，标题进 metadata
    → 第二级按 800 字符切块
    → 结果：正文干净，标题在 metadata

路径 B · epub 电子书
  load_books()：zipfile 读 XHTML → 【关键】html_to_markdown() 先把
      <h1>/<h2>/<h3> 转成 #/##/### 且独占一行，再去其他标签
    → split_by_heading()：与路径 A 完全相同的两级切分
    → 结果：正文干净，标题在 metadata

路径 C · 代码 .py（不参与标题切分）
  split_documents() 按 source 分流：.py 仍走旧字符切分
  理由：Python 用 class/def 缩进表达层级，没有 # 标题；
        硬套第一级切分器只会把注释里的 # 误识别成标题。
```

**`html_to_markdown()` 里三步的顺序是整条路径 B 的命门**：

```python
# 错误顺序（旧代码）：先去标签 → 标题层级彻底丢失，之后无 # 可识别
text = re.sub(r"<[^>]+>", " ", raw)
text = re.sub(r"\s+", " ", text)   # 连换行都压成空格，标题更不可能被识别

# 正确顺序：
# 1) 先把 <h1>/<h2>/<h3> 换成 #/##/###，并让标题独占一行
# 2) 再去其余标签（p/div/span）
# 3) 逐行压缩空白但保留 \n —— 第一级切分器靠「行首 #」识别标题
```

---

## 2. 改动总览：改哪里、动哪里

**全部 8 处改动都在 `src/rag/ingest.py` 一个文件里**，按出现顺序：

| # | 位置（函数 / 区域） | 动作 | 一句话作用 |
| --- | --- | --- | --- |
| 1 | 文件头 import 区 | 改 | 引入第一级切分器 `MarkdownHeaderTextSplitter` |
| 2 | `DB_PATH` 常量之后 | 增 | 新增 `DB_PATH_V2 = "faiss_index_v2"` |
| 3 | `is_stub_chunk()` 之后 | 增 | 新增 `html_to_markdown()`：保住 epub 标题层级 |
| 4 | `html_to_markdown()` 之后 | 增 | 新增 `split_by_heading()`：两级切分核心 |
| 5 | `split_documents()` 内 `chunks = splitter.split_documents(docs)` 处 | 改 | 按来源分流：`.py` 走旧法，其余走两级切分 |
| 6 | `load_books()` 内正文处理处 | 改 | 正文改用 `html_to_markdown()`，去掉 `【章节名】` 拼接 |
| 7 | `main()` 定义与末尾 `save_local` | 改 | 加 `db_path` 参数，默认写副本库 |
| 8 | `if __name__ == "__main__"` | 改 | 新增 `--db` 命令行参数 |

**必须保持的原有顺序**：`split_documents()` 里的**编号在过滤之前**（先 `id = f"{src}#{n}"`，再 `is_stub_chunk` 过滤、再 `normalize_cjk_spacing`）。这样在同一切分方案内，增删垃圾块不会让后续 id 前移——是"微调垃圾块规则时 id 稳定"的保证。

⚠️ **但这次是切分算法本身变更，情况不同**：两级切分后块的数量、边界、顺序全变了，同一个 `source#n` 指向的内容已不是原来那段。因此 **50 个手工标注的 `answer_id` 会指向错误内容，必须重新标注**，否则旧 id 在新库上跑出的 Hit Rate 是假的。

---

## 3. 逐处改动：完整代码 + 原理注释

### 改动 1 · import 区

**位置**：`src/rag/ingest.py` 文件头，原单行 `from langchain_text_splitters import RecursiveCharacterTextSplitter`。

```python
# 原：只导入第二级切分器
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# 改：两个切分器分工明确
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,   # 第二级：按字符数切块（旧策略已在用）
    MarkdownHeaderTextSplitter,       # 第一级：按 # / ## / ### 标题分节（V2 新增）
)
```

**原理**：V2 的核心是"先按结构切、再按长度切"，需要两个切分器配合。缺第一级则标题混进正文，缺第二级则长章节超长。

---

### 改动 2 · 副本库常量

**位置**：`DB_PATH = "faiss_index"` 那一行之后。

```python
# 向量库输出目录（旧库，保持不动）
DB_PATH = "faiss_index"

# V2 切分策略的副本库路径。
# 为什么不直接覆盖主库：切分算法变了，块边界/数量全变，
# 50 个已标注 answer_id 会失效，Hit Rate 必须重新测。
# 先用副本库做 A/B 对比，指标涨了再切主库。
DB_PATH_V2 = "faiss_index_v2"
```

**原理**：物理隔离。主库是已验证过的基线（Hit Rate@3 = 0.94、faithfulness = 0.92），新方案先在副本上跑，留好退路。

---

### 改动 3 · `html_to_markdown(raw)`：保住 epub 标题层级

**位置**：`is_stub_chunk()` 定义之后，`split_documents()` 之前，新增整个函数。

```python
def html_to_markdown(raw: str) -> str:
    """把 epub 内的 XHTML 页转成「带 markdown 标题」的纯文本。

    用途：让电子书也能走和教程 md 一样的两级切分（先按标题分节）。
    旧写法 re.sub(r"<[^>]+>", " ", raw) 把 <h1>/<h2> 连层级一起抹掉，
    结果 2810 个书块里只有 1 块含行首 # —— 第一级切分器完全失效。

    三步顺序是关键，换一步就失效：
      1) 先把 <h1>/<h2>/<h3> 换成 #/##/###，并让标题独占一行；
         必须赶在去标签之前——一旦 <...> 被抹掉，标题信息永久丢失；
      2) 再去其余标签（p/div/span），保留正文；
      3) 逐行压缩空白但保留 \n —— 第一级切分器靠「行首 #」识别标题，
         旧代码 re.sub(r"\\s+", " ") 会把换行吃掉，标题就废了。

    参数：raw —— 单个 XHTML 页的原始字符串（已 decode）。
    返回：保留 # 标题层级、按行组织的纯文本。
    """
    import html  # 标准库：把 &amp; &lt; 这类实体还原成字符

    text = raw

    # 第 1 步：<hN> -> #*N，前后补 \n 让标题独占一行。
    # re.S 让 (.*?) 能跨行匹配标题里的嵌套标签；re.I 兼容 <H1> 大写。
    # lambda 里先剥掉标题内部的标签（如 <span>），避免 # 行里混入标记。
    for lvl in (1, 2, 3):
        text = re.sub(
            rf"<h{lvl}[^>]*>(.*?)</h{lvl}>",
            lambda m, l=lvl: f"\n{'#' * l} {re.sub(r'<[^>]+>', '', m.group(1)).strip()}\n",
            text,
            flags=re.S | re.I,
        )

    # 第 2 步：去掉其余所有标签，还原 HTML 实体。
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)

    # 第 3 步：逐行压缩行内空白（空格/制表/全角空格），但保留行结构。
    # 不能用 re.sub(r"\s+", " ") —— 它连 \n 一起吃，标题识别立刻失效。
    lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)
```

**原理**：这一步是"多模态文档转 Markdown 再切分"思路的落地——epub 本质是 XHTML，不是二进制黑盒，用标准库 `zipfile` + 正则还原出 Markdown 标题，零新增依赖，也不需要多模态模型。

---

### 改动 4 · `split_by_heading(doc)`：两级切分核心

**位置**：紧跟 `html_to_markdown()` 之后，新增整个函数。

```python
def split_by_heading(doc: Document) -> list[Document]:
    """两级切分：第一级按 markdown 标题分节，第二级按字符数切块。

    教程 md（原生带 #）与电子书（经 html_to_markdown 还原出 #）共用这套。
    核心改进：标题进 metadata，不再混在正文里稀释向量语义。

    两级缺一不可：
      - 只有第一级：长章节几千字一块，超 embedding 上限、主题被稀释；
      - 只有第二级：就是旧策略，教程 43.5% 的块混着标题。

    参数：doc —— load_documents / load_books 产出的整篇 Document，
          page_content 必须含行首 # 标题。
    返回：切块列表，每块 metadata 含：
          - source / id：沿用原逻辑（id 由 split_documents 统一编号）；
          - h1 / h2 / h3：各级标题原文，第一级切分器自动填入；
          - heading_path：如 "第2章 > 2.1 原理"，供检索过滤 / 出处标注。

    坑：
      - 第一级切分器产出的节 metadata 只有 h1/h2/h3，source 是空的；
        必须把 doc.metadata 并回去，否则后面取 c.metadata["source"] 会 KeyError。
      - 没有 # 标题的文档它也会返回整篇作为一个节，不报错；
        所以 .py 的分流由 split_documents 负责，不进这里。
    """
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")]
    )
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )

    out: list[Document] = []
    # 第一级：按标题切成"节"，标题从正文移到节的 metadata。
    for sec in header_splitter.split_text(doc.page_content):
        # 把命中的各级标题拼成可读路径；没命中的级别不在 metadata 里，自动跳过。
        path = " > ".join(v for v in sec.metadata.values() if v)
        # 第二级：节内按 800 字符切块，每块继承节的 metadata（标题）。
        for chunk in char_splitter.split_documents([sec]):
            # 并回原 doc 的 source/id；右边的 chunk.metadata 覆盖同名键，
            # 再加 heading_path 供人读。这样编号阶段能拿到 source。
            chunk.metadata = {**doc.metadata, **chunk.metadata, "heading_path": path}
            out.append(chunk)
    return out
```

**原理**：`MarkdownHeaderTextSplitter.split_text()` 会把标题行从正文中剥离，写进 `Document.metadata`；`RecursiveCharacterTextSplitter.split_documents()` 切分时会把传入 Document 的 metadata 复制给每个子块——正是这个机制让每块都带上标题，而正文保持干净。

---

### 改动 5 · `split_documents()`：按来源分流

**位置**：函数内，找到原来这一行——

```python
chunks = splitter.split_documents(docs)
```

**改成**（`splitter` 的构造保持不变，仍在上方）：

```python
    # V2 分流：按来源决定切法，三类资料各有归处。
    #   - .py 代码：没有 markdown 标题层级，硬套两级切分只会被注释里的 #
    #     误识别成标题，所以仍走原来的字符切分；
    #   - 教程 .md（原生 # 标题）与 epub（source 带 CNbook_data，
    #     经 html_to_markdown 还原出 # 标题）：统一走两级切分。
    chunks: list[Document] = []
    for d in docs:
        src = d.metadata["source"]
        if src.endswith(".py"):
            chunks.extend(splitter.split_documents([d]))   # 代码：旧字符切分
        else:
            chunks.extend(split_by_heading(d))             # 教程 md + epub：两级切分

    # ⬇️ 以下的编号 / 过滤 / 清洗逻辑全部保持原样，不要动 ⬇️
    # counter 编号（id = f"{src}#{n}"）→ is_stub_chunk 过滤
    # → normalize_cjk_spacing 修字间空格
```

**原理**：不是"所有资料都按标题切"，而是"有标题结构的按标题切，没有的走原路"。代码文件用缩进表达层级，`#` 在 Python 里是注释符，误判风险高，所以明确排除。

---

### 改动 6 · `load_books()`：让正文带标题、去掉重复前缀

**位置**：函数内解析出 `text` 到构造 `Document` 的那一段。找到原来的三行——

```python
text = re.sub(r"<[^>]+>", " ", raw)
text = html.unescape(text)
text = re.sub(r"\s+", " ", text).strip()
...
page_content = f"【{title or name}】\n{text}" if title else text
```

**改成**：

```python
                # V2：用 html_to_markdown 代替"一把抹掉标签"。
                # 关键差异：先把 <h1>/<h2>/<h3> 还原成 #/##/### 并保留换行，
                # 后续 split_by_heading 才能按标题分节；旧写法会把层级全抹平。
                text = html_to_markdown(raw)

                # 过滤封面/版权页/空页：少于 100 字的页没有检索价值（原逻辑保留）。
                if len(text) < 100:
                    continue

                # V2：不再把「【章节名】」拼进正文。旧做法有两处毛病：
                #   1) XHTML 正文里本来就有章节标题，再拼一次造成重复
                #      （实测 "【版权信息】\n版权信息版权信息..."）；
                #   2) 标题混在正文里，无法进 metadata 供过滤/出处标注。
                # 现在标题由 html_to_markdown 的 # 行承载，切块时自动进 metadata。
                page_content = text

                docs.append(Document(
                    page_content=page_content,
                    metadata={"source": f"{rel}::{title or name}"},  # 原逻辑保留
                ))
```

**原理**：`title` 变量仍保留——它用于 `metadata["source"]` 的出处标注，只是不再重复拼进 `page_content`。标题只在一个地方存在（metadata），避免"正文一份 + 前缀一份"的语义稀释。

---

### 改动 7 · `main()`：默认写副本库

**位置**：函数签名与末尾 `db.save_local(...)`。

```python
def main(include_books: bool = False, db_path: str = DB_PATH_V2):
    """全量重建向量库。
    ...
    db_path —— 输出目录。默认 DB_PATH_V2（faiss_index_v2），
               故意不覆盖主库 faiss_index：V2 切分边界变了，
               必须先在新库上验证 Hit Rate 再决定是否切换。
    """
    # ... 收集、读取、切块、build_embeddings() 全部保持原样 ...

    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(db_path)   # 改：原来固定写 DB_PATH，现在写目标库（默认副本库）

    print(f"文件数:{len(files)} 文档数:{len(docs)} 切块数:{len(chunks)}")
    for c in chunks[:2]:
        # 抽样检查：标题是否进了 metadata
        heading = c.metadata.get("heading_path", "(无标题)")
        print(f"  {c.metadata['id']}  |  标题:{heading}  |  {c.page_content[:50]}")
    # 额外抽一个书块，确认 epub 标题也进了 metadata
    book_sample = next((c for c in chunks if "CNbook_data" in c.metadata["source"]), None)
    if book_sample:
        print(f"  [书块样本] {book_sample.metadata['id']}  |  标题:{book_sample.metadata.get('heading_path', '(无)')}")
    print(f"已存到 {db_path}/")
```

**原理**：把"写哪个库"从硬编码变成参数，默认值指向副本库。这样即使误跑全量重建，也不会覆盖验证过的主库。

---

### 改动 8 · `__main__`：新增 `--db` 参数

**位置**：文件末尾 `if __name__ == "__main__":` 块。

```python
if __name__ == "__main__":
    # 命令行开关（正确模块路径是 src.rag.ingest，不是 src.ingest）：
    #   python -m src.rag.ingest --all                     → 教程+电子书，写副本库
    #   python -m src.rag.ingest                           → 只重建教程，写副本库
    #   python -m src.rag.ingest --all --db faiss_index    → 显式覆盖主库（验证通过后）
    parser = argparse.ArgumentParser(description="向量库建库 / 增量加书 / 全量重建")
    parser.add_argument("--books", action="store_true", help="增量加入 CNbook_data/ 的电子书")
    parser.add_argument("--all", action="store_true", help="全量重建：git 教程 + 电子书合并建库")
    # 新增：可指定输出库目录，默认副本库
    parser.add_argument("--db", default=DB_PATH_V2,
                        help=f"输出库目录（默认 {DB_PATH_V2}；验证通过后传 faiss_index 切主库）")
    args = parser.parse_args()
    if args.all:
        main(include_books=True, db_path=args.db)
    elif args.books:
        add_books(BOOK_DIR)
    else:
        main(db_path=args.db)
```

**原理**：命令行显式可控目标库，A/B 对比时不用改代码——同一个脚本加不同 `--db` 就能建两个库。

---

## 4. 建库与验证

副本库目录 `faiss_index_v2/` **已提前建好**（本轮创建，当前为空；主库 `faiss_index/` 未动）。

```bash
# 在项目根目录、langgraph 环境下：全量重建到副本库（会重新 embed，会计费）
python -m src.rag.ingest --all --db faiss_index_v2

# 不加 --db 也一样，默认就是副本库：
python -m src.rag.ingest --all
```

建完后验证（零成本，只读 docstore，不调 API）：

```bash
python -m test.inspect_chunks --stats                    # 对比新旧字数分布、标题混入比例
python -m test.inspect_chunks --source CNbook_data -n 5  # 看电子书块标题是否干净
python -m test.inspect_chunks --source docs -n 5         # 看教程块标题是否干净
```

**切库做 A/B 对比**：改 `src/rag/retriever.py:18` 的 `DB_PATH` 指向 `faiss_index_v2`，再跑 `python -m test.t01 --find "ReAct"` 和 Hit Rate。指标涨了再正式切主库，跌了就退回主库（把 `DB_PATH` 改回 `faiss_index`）。

**answer_id 重标**：用 `python -m test.inspect_chunks --id <id>` 在新库里找到每个答案所在的块 id，逐个更新 `test/eval_set.json` 里的 50 个 gold id，再跑评估。

---

## 5. 风险与取舍（必须先读）

1. **answer_id 必须重标**：切分边界变了，`source#n` 对应的正文也变了，旧的 50 个 gold id 在新库上指向错误块。不重标，Hit Rate 数字没有意义。
2. **指标可能波动**：标题从正文移到 metadata 后，靠标题关键词命中的题召回可能下降——这正是要 A/B 对比的原因。当前 Hit Rate@3 = 0.94、faithfulness = 0.92 已经很高，不要为了"看着顺眼"直接替换主库。
3. **epub 解析是启发式**：`html_to_markdown` 基于标准 XHTML 的 `<h1>/<h2>/<h3>`。若某本书用 `<p class="title">` 之类表达标题，本方案识别不了——实测样本里标题都在标准 h 标签中。
4. **metadata 多出字段**：书块的 metadata 会多出 `h1/h2/h3` / `heading_path`。`ingest.py` 里所有 `metadata["id"]` 读取点不受影响；`retriever.py` 只按 id 和 source 取用，也不受影响。
5. **编号顺序别动**：`split_documents()` 里"编号 → 过滤 → 清洗"的顺序保持不变。它保证今后只增删垃圾块时 id 稳定（但不保证这次算法变更后的兼容）。

---

## 6. 一句话总结

旧策略是纯字符切分，病根是"教程标题没被识别 + epub 标题被抹平"。V2 用两级切分（先按标题分节、再按字数切块）统一处理两类资料：教程 md 直接切，epub 先在解析阶段把 `<hN>` 还原成 `#`；`.py` 代码走原路。产物写进副本库 `faiss_index_v2/`，主库不动；因切分边界变化，**50 个 answer_id 必须在副本库上重标**才能跑评估，指标上涨后再决定是否切主库。
