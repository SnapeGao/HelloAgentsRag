# HelloAgents-RAG

基于 HelloAgents 教程 + 7 本中文电子书构建的本地知识库问答系统。终端交互，ReAct 自主检索 + 人工审批 + 流式输出，带一套可量化的检索评估体系。

## 技术栈

| 层次 | 选型 |
|---|---|
| 流程编排 | LangGraph（StateGraph / 条件边 / 循环 / interrupt / checkpointer） |
| 大模型 | DeepSeek（ModelScope 兼容接口，ChatOpenAI 封装） |
| Embedding | 阿里云百炼 DashScope（OpenAI 兼容接口） |
| 向量库 | FAISS（本地索引） |
| 检索 | 向量召回 + BM25（rank_bm25 + jieba）→ RRF 融合 → qwen3-rerank 精排 |
| 查询增强 | 固定 RAG 图查询路由（rag/chat）+ MQE 多查询扩展（`USE_MQE=1` 开关） |
| 记忆 | SqliteSaver + thread_id 多轮持久化；另有工作/情景/语义三层记忆系统 |
| 工程封装 | `HelloAgentsRAG` 门面统一三种模式（rag / react / supervisor） |
| 评估 | 自建 55 题集（50 有答案 + 5 无答案）+ 多 gold Hit@k / Recall@k + 拒答率 + LLM-as-Judge 忠实度 |

## 环境准备

1. Python 3.12（项目用 `/Library/miniconda3/envs/langgraph` 这个 conda 环境）。
2. 安装依赖：`pip install -r requirements.txt`（清单已固定 LangGraph v1 / LangChain v1 版本）。
3. 项目根目录建 `.env`，填入：

```dotenv
LLM_BASE_URL=https://api-inference.modelscope.cn/v1
LLM_API_KEY=你的key
LLM_MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017
EMBED_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
EMBED_API_KEY=你的百炼key
EMBED_MODEL_ID=text-embedding-v3
# 可选：rerank 模型，不填默认 qwen3-rerank
RERANK_MODEL_ID=qwen3-rerank
```

> `.env` 含密钥，已加入 `.gitignore`，不要提交。

## 目录结构

完整目录树（运行时数据 / 依赖 / 缓存已标注；标注「忽略」的不会进 git）：

```text
HelloAgentsRag/
├── src/                              # 应用代码
│   ├── __init__.py
│   ├── cli.py                        # 终端入口：main() / main_stream() / main_supervisor()
│   ├── agent.py                      # HelloAgentsRAG 门面，ask() 统一三种模式
│   ├── state.py                      # 状态定义：RagState / ReActState
│   ├── core/
│   │   └── llm.py                    # 模型工厂：build_chat_model / build_embeddings
│   ├── graphs/
│   │   ├── __init__.py
│   │   ├── rag.py                    # 固定 RAG 图：route → rewrite → retrieve → generate
│   │   ├── react.py                  # ReAct 图：agent ⇄ tools + interrupt 审批
│   │   └── supervisor.py             # Supervisor 图：多 Agent 派活
│   ├── rag/
│   │   ├── ingest.py                 # 建库：md/epub → 切块 → 清洗 → 向量化 → FAISS
│   │   └── retriever.py              # 检索：向量+BM25 → RRF → rerank；含 MQE / 查询改写
│   ├── tools/
│   │   └── knowledge.py              # search_knowledge 工具，ReAct 与 Supervisor 共用
│   ├── memory/                       # 三层记忆系统（下方单列）
│   │   ├── __init__.py               # 统一导出：MemoryManager / get_manager / memory_tool 等
│   │   ├── base.py                   # BaseMemory 抽象基类：add / retrieve / forget
│   │   ├── item.py                   # MemoryItem 统一数据结构（Pydantic）
│   │   ├── manager.py                # MemoryManager 调度三层 + consolidate / forget；get_manager 单例
│   │   ├── working.py                # 工作记忆：TTLCache 纯内存、会话级、不落盘
│   │   ├── episodic.py               # 情景记忆：发生过什么；chromadb 向量 + SQLite 事件表
│   │   ├── semantic.py               # 语义记忆：事实与偏好；chromadb + networkx 关系图
│   │   └── tool.py                   # memory_tool：@tool 注册给 LangGraph agent
│   └── examples/
│       └── step3.py                  # 第3步学习对照（最小检索链，非主线）
├── test/
│   ├── __init__.py
│   ├── t01.py                        # 评估：Hit@k / Recall@k / 拒答率 / 忠实度 / --find
│   ├── t02.py                        # ReAct 路由观察（updates 模式）
│   ├── inspect_chunks.py             # 零成本抽查切块原文
│   ├── eval_set.json                 # 55 题评估集（50 有答案 + 5 无答案）
│   ├── eval_set.json.bak             # 评估集备份（迁移前）
│   └── eval_set.json.bak2            # 评估集备份（gold 修正前）
├── resource/                         # 语料源（忽略）
│   ├── hello-agents-main/            # 教程 md / py
│   └── CNbook_data/                  # 7 本中文 epub
├── faiss_index/                      # 向量库产物 index.faiss + index.pkl（忽略）
├── checkpoints/                      # SqliteSaver 对话检查点（忽略）
│   ├── checkpoints.db                # 固定 RAG 图
│   ├── checkpoints_react.db          # ReAct 图（配套 -wal / -shm）
│   └── checkpoints_supervisor.db     # Supervisor 图
├── memory_data/                      # 记忆系统 chromadb 默认落盘（忽略）
│   └── chroma/chroma.sqlite3
├── memory_data.chroma/               # 早期 chromadb 落盘目录（忽略）
├── .memory_data/                     # 记忆系统 SQLite：事件表 + 关系图（*.db 规则忽略）
│   ├── memory.db                     # 情景记忆事件表
│   └── graph.db                      # 语义记忆关系图
├── .env                              # 真实密钥（忽略，不提交）
├── .env.example                      # 环境变量模板（占位符，可提交）
├── .gitignore
├── .vscode/settings.json             # 编辑器配置（conda 环境 / 自动保存）
├── requirements.txt                  # 固定版本依赖清单
├── TEST-RESULTS.md                   # 评估结果与踩坑记录
├── RAG-FLOW.md                       # RAG 全链路函数、输入输出、LLM 调用点
├── ARCHITECTURE-COMPARISON.md        # 教学框架 vs 工程框架对照
├── PROMPT-ENGINEERING.md             # 提示词工程规划
├── MEMORY-DESIGN.md                  # 记忆系统设计
├── RESUME.md                         # 简历要点
└── README.md
```

### memory 三层记忆速查

| 层 | 文件 | 存什么 / 存哪里 | 关键能力 |
|---|---|---|---|
| 工作记忆 | `working.py` | 会话内临时事实；`TTLCache` 纯内存、不落盘 | 按重要度淘汰；`drain()` 把高价值项转入长期 |
| 情景记忆 | `episodic.py` | 「发生过什么」；`memory_data/chroma` 向量 + `.memory_data/memory.db` 事件表 | 向量检索 + 时间/重要度过滤；`list_events()` |
| 语义记忆 | `semantic.py` | 「事实与偏好」；同一 chroma 库 + `.memory_data/graph.db` 关系图 | `add_relation()` 建实体关系；`find_path()` 查路径 |
| 统一入口 | `manager.py` | 上层只认 `MemoryManager` / `get_manager()` | `add` / `retrieve` / `consolidate` / `forget` |
| 工具化 | `tool.py` | `@tool` 包成 `memory_tool`，注册给 agent | ReAct / Supervisor 图直接调用（`graphs/react.py`、`graphs/supervisor.py`） |

接口契约在 `base.py`（`BaseMemory` 的 `add` / `retrieve` / `forget`），数据结构在 `item.py`（`MemoryItem`）。三层共用一份 chroma 落盘目录，靠 metadata 区分来源。

## 运行

所有命令都在项目根目录执行，且必须用 `-m` 方式（包上下文）。

### 1. 建库（数据变化时才跑，会计费）

```bash
python -m src.rag.ingest           # 只重建教程库
python -m src.rag.ingest --books   # 增量加中文书到现有库（省钱，重复跑会重复追加）
python -m src.rag.ingest --all     # 全量重建：教程 + 中文书合并（剔除空壳块、清洗拆字空格）
```

### 2. 终端对话

```bash
python -m src.cli              # 当前入口 main()：ReAct + 人工审批
```

入口在 `src/cli.py` 末尾：当前调用 `main()`；`main_stream()`（流式）与 `main_supervisor()`（多 Agent）保留作对照，切换只需改入口那一行。

对话中模型要检索时会暂停等人工审批，输入 `y` 批准 / `n` 拒绝；输入 `q` 退出。

也可通过门面在代码里调用，一行切换三种模式：

```python
from src.agent import HelloAgentsRAG

agent = HelloAgentsRAG(mode="rag")       # 亦可 "react" / "supervisor"
agent.ask("ReAct 的核心循环是什么？")
agent.new_session("user-002")            # 换 thread_id，历史隔离
```

门面遇人工审批会抛 `RuntimeError`（它不替你批准）；需要 HITL 时用 `src.cli` 入口。

### 3. 评估

```bash
python -m test.t01                       # 多 gold Hit@4 + 拒答率（约 50 次 rerank）
python -m test.t01 --multi-k             # k=1/3/5/10 曲线；主口径 Hit@3 看这里
python -m test.t01 --faithfulness        # 追加忠实度（约 150 次 LLM 调用，最烧余额）
python -m test.t01 --find "关键词"        # 全库扫描定位答案块 id（零成本）
python -m test.t01 --bootstrap           # 换题后才跑：重建候选集供人工标 gold
```

**可选开关**：`USE_MQE=1 python -m test.t01 --multi-k` 打开 MQE 多查询扩展，与默认跑法 A/B（判据：Hit@3 不降、Recall@10 升才留）。

**成本提示**：每次 `retriever.invoke()` 会额外调一次百炼 rerank，评估 50 题约 50 次；`--faithfulness` 再加约 150 次 ModelScope LLM 调用。跑之前确认两个平台余额。

### 4. 诊断脚本

```bash
python -m test.inspect_chunks --stats    # 切块字数分布（零成本）
python -m test.inspect_chunks -n 5       # 随机抽查切块原文（零成本）
python -m test.t02                       # 看 ReAct 每步节点更新，验证路由
```
## 测试
### 基线 base 向量召回返回结果
实验1 base+BM25
实验2 base+BM25+rerank
实验3 base+BM25+rerank+MQE
实验4 base+BM25+rerank+MQE+HyDE
## 当前结果

主口径采用多 gold **Hit Rate@3**（k=1/3/5/10 是 IR 标准档位）：

| 指标 | 达标线 | 结果 |
|---|---|---|
| Hit Rate@3 | ≥ 0.9 | **0.94（47/50）** |
| faithfulness | ≥ 0.8 | **0.92** |
| 拒答率（5 道无答案题） | — | 5/5（关键词启发式，待换 judge LLM） |

| k | Hit@k | Recall@k |
|---|---|---|
| 1 | 0.58 | 0.20 |
| 3 | **0.94** | 0.41 |
| 5 | 0.96 | 0.45 |
| 10 | 0.98 | 0.54 |

**Recall 低不是检索差**：每题平均 3.14 个 gold、48/50 题的 gold 是连续切块，候选池上限 10 装不下整组 gold；它反映的是评估口径（覆盖完整度），不宜单独写进简历。详见 `TEST-RESULTS.md`。

## 关键设计

- **先编号再过滤**：切块时先编 `id`，再剔除空壳标题块、清洗 epub 拆字空格——只改 `page_content` 不改 id，gold 全程有效、无需重标。
- **gold 全库独立标注**：标准答案从全库定位真正回答问题的正文块，不从检索结果里挑，避免「自己检索自己判断」的虚高。
- **检索分层**：向量 + BM25 双路召回保证别漏，RRF 按排名融合（量纲无关），rerank 精排保证准；rerank 挂了自动降级回 RRF top-4。
- **查询路由**：固定 RAG 图先判 rag/chat，闲聊跳过检索直答；ReAct 图天然自带路由（模型自己决定调不调工具）。
- **MQE 开关**：`USE_MQE=1` 打开多查询扩展，收口在 retriever 内部，评估脚本无需改动，便于单变量 A/B。
- **人机回路**：工具执行前 `interrupt()` 暂停，用户批准才真正检索，拒绝则回一条拒绝消息给模型。
- **门面封装**：`HelloAgentsRAG.ask()` 统一三种图的调用与 config；遇审批抛错，不替用户擅自批准。


# 后记（自用）
- 切分后的字符能否去掉？像<strong>用户提示（System Prompt）</strong>   的“</strong>”
- 分块后的path有标题，是不是也可以用于搜索召回？
- 设计权限控制？
- 多查询扩展（MQE）和假设文档嵌入（HyDE