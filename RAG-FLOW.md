# HelloAgentsRAG 完整流程：函数、输入输出与 LLM 调用点

本文按**真实代码**逐段拆解数据怎么流动、每个函数吃什么吐什么、哪几处调用 LLM（花 token），以及哪些是本地计算（不花钱）。

> 基线说明：代码中 MQE 由环境变量 `USE_MQE=1` 开启，默认关闭。本文主线按**默认关闭**讲，MQE 分支单独标出。

---

## 一、总览：两条链路、三张图

```text
离线建库（一次性，计费 embedding）
  src/ingest.py: collect_files → load_documents/load_books → split_documents → FAISS.from_documents → save_local
                                                                                      ↓ 落盘 faiss_index/

在线问答（每次提问）
  src/cli.py（入口）→ src/agent.py（门面）→ src/graph.py（三张图）→ src/retriever.py（检索）→ faiss_index/
                                                     ↓
                                            LLM（改写 / 路由 / 生成 / rerank / 扩展）
```

三张图都由 `src/graph.py` 编译，**共用同一个 `retriever` 实例**（导入自 `src/retriever.py`）：

| 图对象 | 状态类 | 链路 | 何时使用 |
|---|---|---|---|
| `graph` | `RagState`（graph.py 内定义） | route → rewrite → retrieve → generate | `HelloAgentsRAG(mode="rag")`；评估脚本 |
| `react_graph` | `ReActState`（state.py） | agent ⇄ tools（带人工审批） | **CLI 默认**（`main` / `main_stream`） |
| `supervisor_graph` | 框架内部 | supervisor → researcher / writer | `mode="supervisor"` |

⚠️ 关键事实：CLI 的 `__main__` 现在跑的是 `main()`，即**默认走 ReAct 图**，不是固定 RAG 图。想验证新加的 route/MQE，必须显式用 `mode="rag"` 或 `python -m src.graph`。

---

## 二、离线建库链路（`src/ingest.py`）

一次性把语料变成 FAISS 索引。只有这一步会写 `faiss_index/`。

### 2.1 `collect_files(repo: Path) -> list[Path]`
- **输入**：`REPO_ROOT = Path("resource/hello-agents-main")`
- **输出**：文件路径列表。含 `docs/**/*.md`（排除英文版 `Chapter\d+-`）+ `code/**/*.py`
- **LLM**：无，纯文件系统遍历

### 2.2 `load_documents(files, repo) -> list[Document]`
- **输入**：上面的路径列表 + 仓库根
- **输出**：`Document` 列表，每篇一个 Document：
  - `page_content`: 文件全文字符串
  - `metadata`: `{"source": "docs/第1章.md", "id": "docs/第1章.md"}`
- **LLM**：无

### 2.3 `load_books(book_dir) -> list[Document]`
- **输入**：`BOOK_DIR = Path("resource/CNbook_data")`
- **输出**：每章一个 Document：
  - `page_content`: `【章节名】\n正文`
  - `metadata`: `{"source": "resource/CNbook_data/书名.epub::第3章"}`
- **LLM**：无。标准库 `zipfile` 解 epub + 正则去 HTML 标签，过滤 <100 字的页

### 2.4 `split_documents(docs) -> list[Document]`
- **输入**：整篇 Document 列表（教程 + 可选书籍）
- **输出**：切块后的 Document：
  - `page_content`: 约 500 字，overlap 50
  - `metadata["id"]`: `f"{source}#{n}"`，如 `docs/第8章.md#12`
- **内部顺序（关键，别改）**：
  1. `RecursiveCharacterTextSplitter` 切块
  2. **先编号**（写 `id`）→ 这是 55 题 gold 标注的地基
  3. `is_stub_chunk()` 过滤 `【第X章】` 空壳块（实测剔除 230 块）
  4. `normalize_cjk_spacing()` 只清洗 epub 书的汉字间空格
- **LLM**：无

### 2.5 `build_embeddings() -> OpenAIEmbeddings`
- **输出**：embedding 客户端（DashScope 兼容端点）
- **调用点**：**计费**。参数 `check_embedding_ctx_length=False, chunk_size=20`

### 2.6 `main(include_books=False)` / `add_books(book_dir)`
- `main`: 全量重建 → `FAISS.from_documents(chunks, embeddings)` → `save_local("faiss_index")`（**所有块重新 embed，贵**）
- `add_books`: 打开已有库 → `add_documents`（只 embed 新块）→ 保存
- **LLM**：embedding 模型（非生成式 LLM），计费

---

## 三、在线检索链路（`src/retriever.py`）

### 3.0 模块加载时发生的事（import 即执行，无网络调用）
1. `load_dotenv()` → 读 `.env`
2. `embeddings = OpenAIEmbeddings(...)` → 构造客户端，不请求
3. `db = FAISS.load_local("faiss_index", ...)` → 加载索引到内存
4. `vector_retriever = db.as_retriever(k=10)`
5. `_all_docs = list(db.docstore._dict.values())` → 全库文档
6. `_corpus = [_tokenize(d.page_content) ...]` → jieba 分词建 BM25 语料
7. `bm25 = BM25Okapi(_corpus)`
8. `_mqe_llm = ChatOpenAI(...)` → 构造客户端（**此处有 bug，见第六节**）
9. `retriever = HybridRetriever()`

### 3.1 `_tokenize(text: str) -> list[str]`
- 输入：文档正文或查询词；输出：jieba 分词列表（小写、去空）
- LLM：无

### 3.2 `_bm25_topk(query: str, k: int) -> list[Document]`
- 输入：查询词 + 条数（通常 10）；输出：按 BM25 分数降序的文档，过滤 0 分
- LLM：无，纯本地计算

### 3.3 `_rrf_fuse(lists, k=60) -> list[Document]`
- 输入：多路召回列表 `[[Document], [Document]]`
- 输出：按 RRF 分数 `Σ 1/(60+排名)` 融合去重后的列表，用 `metadata["id"]` 去重
- LLM：无

### 3.4 `_rerank(query, docs, top_n=4) -> list[Document]`
- 输入：原查询 + 候选文档列表 + 返回条数
- 输出：百炼 qwen3-rerank 精排后的 top_n 文档
- **LLM**：调 dashscope rerank 模型（**计费**，非生成式）。原生 `urllib` HTTP，失败抛异常由上层降级

### 3.5 `HybridRetriever.invoke(query) -> list[Document]`（线上主入口）
- **输入**：查询字符串（来自 rewrite 节点）
- **输出**：**top-4** `Document` 列表
- **流程**：
  ```
  vec = vector_retriever.invoke(query)   # 向量 top-10，embedding 计费
  bm  = _bm25_topk(query, 10)            # BM25 top-10，本地
  fused = _rrf_fuse([vec, bm])[:10]      # 融合去重，取 10 送精排
  return _rerank(query, fused, top_n=4)  # 精排 top-4，计费
  ```
- **降级**：rerank 失败 → `fused[:3]`（⚠️ 这里少一条，见第六节）

### 3.6 `HybridRetriever.invoke_ranked(query, top_n=10) -> list[Document]`
- **输入**：查询 + 要返回的名次条数
- **输出**：精排后的有序列表，供评估一次检索切 `[:1]/[:3]/[:5]/[:10]`（省 rerank 钱）
- 与 `invoke` 逻辑相同，只是 `top_n` 可变，降级返回 `fused[:n]`

### 3.7 MQE 分支（`USE_MQE=1` 时才走）
- `_expand_query(query, n=2) -> list[str]`
  - 输入：原查询；输出：`[原查询] + n 个 LLM 改写`
  - **LLM**：`_mqe_llm.invoke(prompt)`（**计费**）；异常则降级为只有原查询
- `_retrieve_multi(query, top_n=4, n=2) -> list[Document]`
  - 每个改写各跑一遍「向量+BM25→RRF」，得到多个候选池
  - 二次 RRF 融合 → 取 top-10 → 用**原查询**精排（关键：用改写句会带偏）
  - **LLM**：`_expand_query` 一次 + rerank 一次

---

## 四、在线 RAG 固定图（`src/graph.py`）

### 4.1 状态 `RagState`（graph.py 第 57 行，真正生效的那个）

| 字段 | 类型 | 谁写入 | 谁读取 |
|---|---|---|---|
| `messages` | `Annotated[list, add_messages]` | 输入 + generate | route / rewrite / generate |
| `query` | `str` | rewrite | retrieve |
| `context` | `str` | retrieve（route 也预置 `""`） | generate |
| `route` | `str` | route | 条件边 lambda + generate |

> `src/state.py` 里还有一个同名 `RagState`（只有 messages），是教学最小示例，**没有被任何图使用**。别改错文件。

### 4.2 `route(state) -> dict`（新增的路由节点）

- **输入**：`state["messages"][-3:]`（最近 3 条消息，含 Human/AI）
- **处理**：拼成 `用户:xxx / 助手:xxx` 文本 + 路由指令 prompt
- **输出**：`{"route": "rag"|"chat", "context": ""}`
- **LLM**：✅ `llm.invoke(prompt)`，判断是否需要查资料
- **判定逻辑**：`decision = "chat" if "chat" in resp.content.lower() else "rag"`（默认偏 rag）
- **分支边**：`rag → rewrite`，`chat → generate`

### 4.3 `rewrite(state) -> dict`

- **输入**：`state["messages"]` 全部消息，只取 HumanMessage/AIMessage 拼文本
- **输出**：`{"query": str}`（改写后的独立检索问题）
- **LLM**：✅ `llm.invoke(prompt)`，补全「它」这类指代
- prompt：`把用户最后一句话改写成独立、完整的检索问题...只输出改写后的问题`

### 4.4 `retrieve(state) -> dict`

- **输入**：`state["query"]`
- **输出**：`{"context": str}`，格式为每段 `【出处：{metadata["id"]}】\n{page_content}`，段间 `\n\n`
- **LLM**：❌ 无生成式 LLM；但内部 `retriever.invoke` 会触发 **embedding + rerank 两次计费调用**

### 4.5 `generate(state) -> dict`

- **输入**：`state["messages"]` + `state["context"]` + `state.get("route")`
- **输出**：`{"messages": [AIMessage]}`（追加到历史，add_messages 归约）
- **LLM**：✅ `llm.invoke([SystemMessage(...)] + history)`
- **两条 system prompt**：
  - `route=="chat"`：`你是...问答助手。用户在闲聊，友好简洁地回应即可。`（不约束资料）
  - 否则（rag）：`只根据资料回答；资料里没有的说'资料中没有提到'；每条结论后用 [出处：xxx] 标注`

### 4.6 图的组装（编译）

```
START → route ─┬─ rag  → rewrite → retrieve ─┐
               └─ chat ───────────────────────┼→ generate → END
```
- `checkpointer = SqliteSaver(sqlite3.connect("checkpoints/checkpoints.db"))` → 多轮记忆持久化
  - 三个检查点库统一放在项目根 `checkpoints/` 目录：`checkpoints.db`（固定图）、
    `checkpoints_react.db`（ReAct，含 `-wal`/`-shm`）、`checkpoints_supervisor.db`（多 Agent）。
  - 路径由 `Path(__file__).resolve().parents[2] / "checkpoints"` 拼出，不依赖启动目录。
- `graph = builder.compile(checkpointer=checkpointer)`

---

## 五、LLM / 模型调用点汇总（成本地图）

| # | 位置 | 函数 | 模型 | 输入 → 输出 | 计费 |
|---|---|---|---|---|---|
| 1 | graph.py `route` | `llm.invoke(str)` | ChatOpenAI | 历史文本 → `rag`/`chat` | ✅ |
| 2 | graph.py `rewrite` | `llm.invoke(str)` | ChatOpenAI | 对话历史 → 改写 query | ✅ |
| 3 | graph.py `retrieve` | `retriever.invoke` → `_rerank` | qwen3-rerank | query+10 文档 → top-4 | ✅ |
| 4 | graph.py `retrieve` | `vector_retriever.invoke` | DashScope embedding | query → 向量 | ✅ |
| 5 | graph.py `generate` | `llm.invoke([SystemMessage]+msgs)` | ChatOpenAI | 资料+历史 → 带出处答案 | ✅ |
| 6 | retriever.py `_expand_query`（MQE） | `_mqe_llm.invoke` | ChatOpenAI | query → n 个改写 | ✅ 仅 MQE 开 |
| 7 | retriever.py `_bm25_topk` / `_rrf_fuse` | 纯 Python | 无 | 文本 → 文档 | ❌ |
| 8 | ingest.py `split_documents` | 切块/过滤/清洗 | 无 | 全文 → 500 字块 | ❌ |

**一次 rag 问答 = 4 次计费调用**（路由 LLM + 改写 LLM + embedding + rerank + 生成 LLM = 实际 5 次，其中 embedding/rerank 单独计）；**chat 分支 = 2 次**（路由 LLM + 生成 LLM，跳过检索）。**MQE 开启额外 +1 改写 LLM，且向量检索变 3 路。**

---

## 六、一次问答的完整数据流（以「ReAct 的核心循环是怎样的？」为例，mode=rag）

```text
① cli/agent 入口
   HelloAgentsRAG.ask(question)
   → graph.invoke({"messages":[("user", q)]}, config={thread_id, recursion_limit})
   
② route 节点  [LLM#1]
   in : messages[-3:] = [HumanMessage("ReAct 的核心循环是怎样的？")]
   out: {"route":"rag", "context":""}

③ 条件边 lambda s: s["route"] → "rag" → rewrite

④ rewrite 节点  [LLM#2]
   in : 全部 messages
   out: {"query":"ReAct 框架的核心循环包含哪些步骤？"}

⑤ retrieve 节点  [embedding + rerank 计费]
   in : state["query"]
   → vector top-10（FAISS）
   → BM25 top-10（本地）
   → RRF 融合去重取 10
   → rerank 精排 top-4
   out: {"context":"【出处：docs/第4章.md#12】\n...\n\n【出处：...#15】\n..."}

⑥ generate 节点  [LLM#3]
   in : SystemMessage("只根据资料回答...[出处:xxx]") + 历史 messages
   out: {"messages":[AIMessage("ReAct 核心循环是...[出处：docs/第4章.md#12]")]}

⑦ 门面取结果
   result["messages"][-1].content → str 返回给 CLI 打印
```

**ReAct 模式（`react_graph`，CLI 默认）走的是另一条路**，不经过上面四节点：
```
agent 节点 [LLM] → 决定是否调 search_knowledge 工具
  ├─ 调工具 → interrupt 抛出审批单 → 用户 y/n → approved_tools/Command(resume)
  │           → search_knowledge(query) → retriever.invoke → 带出处的文本 → 回 agent
  └─ 不调 → AIMessage 最终答案 → END
```

**Supervisor 模式**：主管 LLM 派活 → researcher（带 `search_knowledge` 工具，内部再走一次 ReAct 循环）或 writer（无工具，只组织语言）→ 主管汇总。

---

## 七、评估脚本的数据流（`test/t01.py`）

| 函数 | 走哪条链路 | 计费 | 输出 |
|---|---|---|---|
| `hit_rate` / `multi_gold_metrics` / `multi_k_metrics` | 直接 `retriever.invoke/.invoke_ranked`，**不经过图、不经过 route/rewrite** | 每次 rerank | Hit@k / Recall@k |
| `faithfulness` | `graph.invoke`（含 route→rewrite→retrieve→generate）+ judge LLM | 图全部调用 + judge | 忠实度 0~1 |
| `abstention_rate` | `graph.invoke` + 关键词启发式 | 图全部调用 | 拒答率 0~1 |
| `find_gold` | 遍历 `retriever.vectorstore.docstore._dict` | 零成本 | 打印块 id + 摘要 |

⚠️ 注意：`t01.py` 的 `multi_gold_metrics`/`faithfulness` 调 `graph.invoke` 时**没有设置 route 初值**，靠 route 节点现判。若某道评估题被判成 chat，会跳过检索 → `state["context"]` 为 `""` → faithfulness 判 0。评估前建议确认 55 题都判 rag（这也是加路由后要重跑评估的原因）。

---

## 八、代码审查发现的问题（按严重程度）

### 🔴 致命：项目当前无法导入
`src/retriever.py` 第 111 行使用 `ChatOpenAI(...)`，但顶部只 `from langchain_openai import OpenAIEmbeddings`，**没有导入 ChatOpenAI**。实测：
```
NameError: name 'ChatOpenAI' is not defined  (retriever.py line 111)
```
由于 `cli.py → agent.py → graph.py → retriever.py` 是链式导入，整个项目一启动就崩。

**修复**（加一行）：
```python
from langchain_openai import OpenAIEmbeddings, ChatOpenAI   # retriever.py 第 11 行
```

### 🟠 功能 bug：重复检索 + 降级少一条
1. `retriever.py` `invoke()` 第 161-162 行、`invoke_ranked()` 第 191-192 行：`vec = vector_retriever.invoke(query)` **写了两遍**，向量检索白跑一次（多一次 embedding 计费）。删掉重复行。
2. `invoke()` 降级路径 `return fused[:3]`，而正常路径是 `top_n=4`，降级时少返回一条。应改为 `return fused[:4]` 与注释/行为一致（`invoke_ranked` 的 `fused[:n]` 是对的）。

### 🟡 提示词 bug：路由 prompt 内嵌历史的结构
`route()` 把最近 3 条消息拼进 prompt，但没有区分这几条里可能含 `ToolMessage`（ReAct 场景），`isinstance` 判断只对 Human/AI 标了角色，工具消息会被标成「助手」，可能误导路由。当前固定图里没有工具消息，暂不影响。

### ⚪ 清理项（不影响运行）
- `graph.py`：未使用 import `Command`；`llm_stream` 实例定义后从未使用；顶部 docstring 仍写「线性链 START→rewrite→retrieve→generate」，与实际不符（已加 route 分支）。
- `retrieve()` 里变量名 `dosc` 是 `docs` 拼写笔误（作者已注释承认）。
- `state.py` 的 `RagState`（只有 messages）是死代码，与 graph.py 的同名类并存，容易改错文件。
- `search_knowledge` 里 f-string 用了同引号嵌套 `f"{d.metadata["id"]}"`，Python 3.12 支持（本项目正是 3.12.0），换 3.11 会语法错误。
