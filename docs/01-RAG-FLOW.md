# HelloAgentsRAG 完整流程：函数、输入输出与 LLM 调用点

本文按**真实代码**逐段拆解数据怎么流动、每个函数吃什么吐什么、哪几处调用 LLM（花 token），以及哪些是本地计算（不花钱）。

> 基线说明：检索模块配置由 `PRESETS` 开关组决定，线上默认 **exp2**（向量+BM25+RRF+rerank，无 MQE/HyDE，零改写成本）；
> MQE/HyDE 分别在 exp3/exp4 配置里启用，消融结论见 `test/README.md` 第八章。
>
> **2026-12-22 对齐现状**：代码经两轮重构——模块从 `src/graph.py` / `src/retriever.py` / `src/ingest.py`
> 拆分到 `src/graphs/`（rag / react / supervisor）与 `src/rag/`（retriever / ingest），
> LLM 客户端统一走 `src/core/llm.py` 的 `build_chat_model()` 工厂。本文已按新路径更新；
> 初建时记录的 8 条代码审查问题（第八节）已全部修复，从本文移除。

---

## 一、总览：两条链路、三张图

```text
离线建库（一次性，计费 embedding）
  src/rag/ingest.py: collect_files → load_documents/load_books → split_documents → FAISS.from_documents → save_local
                                                       ↓ V1 落盘 faiss_index/（已删除）；V2 标题切分落盘 faiss_index_v2/（现行）

在线问答（每次提问）
  src/cli.py（入口）→ src/agent.py（门面）→ src/graphs/*.py（三张图）→ src/rag/retriever.py（检索）→ faiss_index_v2/
                                                     ↓
                                            LLM（改写 / 路由 / 生成 / rerank / 扩展）
```

三张图拆分在 `src/graphs/` 三个文件里，**共用同一个 `retriever` 实例**（导入自 `src/rag/retriever.py`）：

| 图对象 | 所在文件 | 状态类 | 链路 | 何时使用 |
|---|---|---|---|---|
| `graph` / `build_graph(retriever=None)` | `graphs/rag.py` | `RagState`（state.py） | route → rewrite → retrieve → generate | `HelloAgentsRAG(mode="rag")`；评估脚本。工厂函数可注入消融检索器 |
| `react_graph` | `graphs/react.py` | `ReActState`（state.py） | agent ⇄ tools（带人工审批） | **CLI 默认**（`main` / `main_stream`） |
| `supervisor_graph` | `graphs/supervisor.py` | 框架内部 | supervisor → researcher / writer | `mode="supervisor"` |

⚠️ 关键事实：CLI 的 `__main__` 跑的是 `main()`，即**默认走 ReAct 图**，不是固定 RAG 图。想验证 route/MQE，必须显式用 `mode="rag"` 或 `python -m src.graphs.rag`。

✅ **同源已打通（2026-12-22）**：`retriever.py` 的 `DB_PATH` 已从已删除的 V1 库切到 `faiss_index_v2`，
线上检索与评估（消融六组）现在是**同一个库、同一套切分 id**，指标口径可直接迁移到线上。

---

## 二、离线建库链路（`src/rag/ingest.py`）

一次性把语料变成 FAISS 索引。只有这一步会写向量库目录。

> 现行是 **V2 建库**：标题两级切分（`split_by_heading` + chunk_overlap=80），落盘 `faiss_index_v2/`，约 4856 块；
> V1（500 字滑窗、`faiss_index/`）已废弃，目录已删除。V2 切分方案细节见 git 历史中的 `CHUNKING-V2.md`（已删除）。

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
  - `page_content`: 标题两级切分后的正文，节内按 600 字切、overlap 80
  - `metadata["id"]`: `f"{source}#{n}"`，如 `docs/第8章.md#12`
  - `metadata["heading_path"]`: 标题路径，如 `第2章 ReAct > 2.1 原理`（**只进 metadata，不拼进正文**）
- **内部顺序（关键，别改）**：
  1. 按来源分流：`.py` 直接跳过（不入库）；教程 md 与 epub 都走 `split_by_heading()`
  2. `split_by_heading()`：`MarkdownHeaderTextSplitter` 按 `#/##/###` 分节（标题进 metadata），
     节内再按 `chunk_size=600 / chunk_overlap=80` 二次切块
  3. **先编号**（写 `id`）→ 这是评估集 gold 标注的地基
  4. `is_stub_chunk()` 过滤 `【第X章】` 空壳块
  5. `normalize_cjk_spacing()` 只清洗 epub 书的汉字间空格
- **LLM**：无
- **为什么必须两级**：按标题切完的小节中位数约 1079 字、最大 9149 字，远超 600 字块；
  标题的真正价值是给块打章节路径（出处可读、可按章节检索），不是"切得更准"

### 2.5 `build_embeddings() -> OpenAIEmbeddings`
- **输出**：embedding 客户端（DashScope 兼容端点）
- **调用点**：**计费**。参数 `check_embedding_ctx_length=False, chunk_size=20`

### 2.6 `main(include_books=False)` / `add_books(book_dir)`
- `main`: 全量重建 → `FAISS.from_documents(chunks, embeddings)` → `save_local(db_path)`
  （默认 `faiss_index_v2`；`--db faiss_index` 可重建 V1 库，仅留作历史对照，**所有块重新 embed，贵**）
- `add_books`: 打开已有库 → `add_documents`（只 embed 新块）→ 保存
- **LLM**：embedding 模型（非生成式 LLM），计费

---

## 三、在线检索链路（`src/rag/retriever.py`，2026-12-22 起为唯一检索实现）

> 前身是两套并行实现：旧 `HybridRetriever`（本节原描述，已删除）与消融检索器 `ablation.py`。
> 合并后以消融检索器为底座：六个模块独立开关，`PRESETS` 六组配置，线上默认出口 exp2。

### 3.0 模块加载时发生的事（import 即执行，无网络调用）
1. `load_dotenv()` → 读 `.env`
2. `embeddings = OpenAIEmbeddings(...)` → 构造客户端，不请求
3. `db = FAISS.load_local("faiss_index_v2", ...)` → 加载索引到内存
4. `_all_docs` + jieba 分词 → `bm25 = BM25Okapi(_corpus)` 建关键词索引
5. `llm = ChatOpenAI(...)` → 构造客户端（仅 MQE/HyDE 开启时真正调用）
6. `retriever = AblationRetriever(PRESETS[2])` → **线上默认出口，exp2 配置**

### 3.1 六个模块函数（全部独立可开关）

| 函数 | 作用 | 计费 |
|---|---|---|
| `vec_recall(query, k)` | 向量召回 top-k | embedding ✅ |
| `bm25_recall(query, k)` | BM25 关键词召回，过滤 0 分 | ❌ 本地 |
| `rrf_fuse(lists, rrf_k)` | 多路融合去重，`Σ 1/(k+排名)` | ❌ 本地 |
| `rerank(query, docs, top_n)` | 百炼 qwen3-rerank 精排 | ✅ |
| `mqe_queries(query, n)` | LLM 把 1 问扩成 n 个改写 | ✅ 仅 exp3+ |
| `hyde_recall(query, k)` | LLM 生成假想文档 → 向量化 → 额外一路召回 | ✅ 仅 exp4+ |

### 3.2 `retrieve(query, cfg, top_n=None)` 统一编排

```
query
 ├─[use_mqe]→ mqe_queries 展开改写（关闭时 = [原查询]）
 ├─ 每个改写 → vec_recall + [use_bm25]→ bm25_recall
 ├─[use_hyde]→ hyde_recall 额外一路
 ├─ 多路 → rrf_fuse → 取 fuse_k 条（exp2 是 15）
 └─[use_rerank]→ rerank → top_n；关闭时直接截断
```

### 3.3 `AblationRetriever`（对外入口）

- `invoke(query)` → 返回 `INVOKE_TOP_N`（=5）条，这是线上 graph 实际喂进 context 的条数
- `invoke_ranked(query, top_n=10)` → 一次取满名次，评估本地切片省 rerank 钱
- `vectorstore = db` 属性保留，供全库扫描工具使用
- **降级**：rerank 失败打印 `[rerank 降级]` 并回退融合排序；MQE/HyDE 的 LLM 失败自动降级，不拖垮检索
- 模块级 `retriever = AblationRetriever(PRESETS[2])`：graphs 与 tools 引用的就是这个实例；换 exp4 只改这一个序位
- ⚠️ `AblationConfig.top_n`（默认 10）与 `INVOKE_TOP_N`（5）是两个值：前者只在 `retrieve(top_n=None)` 时生效，
  线上与评测都不走那条路，别把它当成"线上条数"

---

## 四、在线 RAG 固定图（`src/graphs/rag.py`）

### 4.1 状态 `RagState`（统一定义在 `src/state.py`，三个图共用）

| 字段 | 类型 | 谁写入 | 谁读取 |
|---|---|---|---|
| `messages` | `Annotated[list, add_messages]` | 输入 + generate | route / rewrite / generate |
| `query` | `str` | rewrite | retrieve |
| `context` | `str` | retrieve（route 也预置 `""`） | generate |
| `route` | `str` | route | 条件边 lambda + generate |

### 4.2 `route(state) -> dict`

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
- **工厂注入**：`build_graph(retriever=None)` 支持注入自定义检索器（消融实验用 `AblationRetriever` 传入），
  模块级 `graph = build_graph()` 保持旧 import 兼容。生成侧评估（exp2 vs exp4 对比）就靠这个注入把
  指标检索与生成检索统一到同一消融配置。

---

## 五、LLM / 模型调用点汇总（成本地图）

| # | 位置 | 函数 | 模型 | 输入 → 输出 | 计费 |
|---|---|---|---|---|---|
| 1 | graphs/rag.py `route` | `llm.invoke(str)` | ChatOpenAI | 历史文本 → `rag`/`chat` | ✅ |
| 2 | graphs/rag.py `rewrite` | `llm.invoke(str)` | ChatOpenAI | 对话历史 → 改写 query | ✅ |
| 3 | graphs/rag.py `retrieve` | `retriever.invoke` → `rerank` | qwen3-rerank | query+15 候选 → top-5 | ✅ |
| 4 | graphs/rag.py `retrieve` | `vec_recall` | DashScope embedding | query → 向量 | ✅ |
| 5 | graphs/rag.py `generate` | `llm.invoke([SystemMessage]+msgs)` | ChatOpenAI | 资料+历史 → 带出处答案 | ✅ |
| 6 | retriever.py `mqe_queries`（exp3+） | `llm.invoke` | ChatOpenAI | query → n 个改写 | ✅ 仅 exp3+ |
| 7 | retriever.py `bm25_recall` / `rrf_fuse` | 纯 Python | 无 | 文本 → 文档 | ❌ |
| 8 | ingest.py `split_documents` | 切块/过滤/清洗 | 无 | 全文 → 切分块 | ❌ |

**一次 rag 问答 = 5 次计费调用**（路由 LLM + 改写 LLM + embedding + rerank + 生成 LLM，其中 embedding/rerank 单独计）；**chat 分支 = 2 次**（路由 LLM + 生成 LLM，跳过检索）。**exp3 配置额外 +1 MQE 改写 LLM，exp4 再 +1 HyDE LLM（线上默认 exp2，两者都不调）。**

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
   → RRF 融合去重取 15（exp2 的 fuse_k）
   → rerank 精排 top-5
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

## 七、评估脚本的数据流（`test/eval_generation.py`）

现行评估三件套：`find`（定位 gold chunk）/ `run`（检索 + 生成 + LLM Judge）/ `report`（分组指标报表），
手册见 `test/README.md`。与本文相关的链路事实：

| 环节 | 走哪条链路 | 计费 | 说明 |
|---|---|---|---|
| 检索（唯一一次） | `ret.invoke_ranked(q, top_n=max_k)` 取满名次 | 每次 rerank + embedding | 结果同时写进 `top_ids` 并交给 graph 拼 context |
| 生成 | `build_graph(retriever=prefetched)` 注入后 `graph.invoke` | 路由 + 改写 + 生成 3 次 LLM | retrieve 节点直接拿已检索结果，**不再发请求** |
| Correctness | 逐 fact 判 0/1（judge LLM），`fact_list` 非空才算 | judge 计费 | 空数组跳过 |
| Faithfulness | judge 判答案是否忠于召回上下文，0/1 组平均 | judge 计费 | |
| 拒答率 | **judge 优先**（`refusal_judge` 字段），缺失时退化关键词启发式 | judge 计费 | 幻觉率 = 1 − 拒答率 |

⚠️ 两个已知口径风险：
1. `graph.invoke` 前未设 route 初值，靠 route 节点现判。若评估题被判成 chat 会跳过检索 → context 为空 → faithfulness 判 0。脚本会打印 ⚠️ 提示这类题，人工核查。
2. 检索结果已预取，rewrite 节点的改写不再影响检索——检索指标衡量的是检索配置本身，改写层要单独做实验。

---

## 八、V2 库与消融检索器（2026-12 新增）

- **V2 库**：`faiss_index_v2/`，标题两级切分约 4856 块（600/80 配比），chunk id 格式
  `docs/chapterN/<章节名>.md#<块序号>`，metadata 含 `heading_path`。现行评测全部基于 V2 库。
- **检索实现（2026-12-22 合并）**：原 `src/rag/ablation.py` 与旧 `HybridRetriever` 已合并为唯一检索实现
  `src/rag/retriever.py`——六个可拆卸模块（向量召回 / BM25 / RRF / rerank / MQE / HyDE）+ `PRESETS` 六组开关配置。
  线上默认出口 exp2（top-5、无 HyDE），与消融实验 exp2 组完全同源；后续若实测 exp4 更优，改一个 PRESETS 序位即可。
  方案与实验结论见 `docs/05-ABLATION-EXPERIMENT.md` 与 `test/README.md` 第八章。
