# HelloAgents-RAG

基于 HelloAgents 教程 + 7 本中文电子书构建的本地知识库问答系统。终端交互，ReAct 自主检索 + 人工审批 + 流式输出，带一套可量化的评估体系：61 题分组测试集 + 六组检索消融矩阵（base → BM25 → rerank → MQE → HyDE）。

## 数字从哪来、怎么重算

本文所有指标数字都来自 `test/result_ablation.json/` 下六个结果文件，**不手写、不估算**。重算分两档：

```bash
# ① 零成本重算（只读结果文件算指标，约 3 秒，不调任何 API）
python -m test.eval_generation report --result test/result_ablation.json/exp4_hyde.json --ks 3,5,7,10 --k 5
# 六个组各跑一次即可复现下方「消融实验结果」整张表

# ② 重新生成结果文件（计费：embedding + rerank，MQE/HyDE 组另调 LLM）
python -m test.run_ablation_retrieval --ks 3,5,7,10 --k 5
```

| 数字 | 出处 | 重算方式 |
|---|---|---|
| 六组检索指标（严格 Recall / 宽松 Hit / 自定义 Hit / Precision / 单源 Hit） | `test/result_ablation.json/*.json` | ① 零成本 |
| 重排降噪率 | 同上（需结果里的 `pre_rerank_ids`） | ① 零成本 |
| 生成侧 Correctness / Faithfulness / 拒答率 | `test/result_gen_exp2.json` / `result_gen_exp4.json` | ① 零成本（对比分析见 `test/README.md` 第九章） |
| 评估集规模（61 题 / 22 / 29 / 10） | `test/eval_set_v2.json` | 直接读文件 |
| 向量库块数 4856、切分 600/80 | `src/rag/ingest.py` + `faiss_index_v2/` | `python -m test.inspect_chunks --stats` |

> 口径变更必须同步重跑：改了切分 → chunk id 全变 → 评估集要重标；改了 `PRESETS` 参数 → 六组结果全部作废。

## 技术栈

| 层次 | 选型 |
|---|---|
| 流程编排 | LangGraph（StateGraph / 条件边 / 循环 / interrupt / checkpointer） |
| 大模型 | DeepSeek（ModelScope 兼容接口，ChatOpenAI 封装） |
| Embedding | 阿里云百炼 DashScope（OpenAI 兼容接口） |
| 向量库 | FAISS（本地索引，V2 库 4856 块，标题两级切分 600/80） |
| 检索 | 向量召回 + BM25（rank_bm25 + jieba）→ RRF 融合 → qwen3-rerank 精排 |
| 查询增强 | 查询路由（rag/chat）+ MQE / HyDE（`src/rag/retriever.py` 六模块独立开关；线上默认 exp2 配置） |
| 记忆 | SqliteSaver + thread_id 多轮持久化；另有工作/情景/语义三层记忆系统 |
| 工程封装 | `HelloAgentsRAG` 门面统一三种模式（rag / react / supervisor）；`build_graph(retriever=)` 支持注入消融配置检索器 |
| 评估 | 61 题分组集（单源 22 / 多源 29 / 无答案 10）+ Hit@k / 严格 Recall / 宽松 Hit / 自定义 Hit / Precision + 降噪率 + LLM-as-Judge（逐 fact Correctness / 忠实度 / 拒答）+ 六组消融 |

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
│   │   │                             #   build_graph(retriever=None)：评测时可注入消融配置检索器
│   │   ├── react.py                  # ReAct 图：agent ⇄ tools + interrupt 审批
│   │   └── supervisor.py             # Supervisor 图：多 Agent 派活
│   ├── rag/
│   │   ├── ingest.py                 # 建库 V2：md/epub → 标题两级切分 → 清洗 → 向量化 → FAISS
│   │   └── retriever.py              # 检索模块：六模块独立开关 + PRESETS 六组配置 + 线上默认出口（exp2）
│   ├── tools/
│   │   └── knowledge.py              # search_knowledge 工具，ReAct 与 Supervisor 共用
│   ├── memory/                       # 三层记忆系统（下方单列）
│   │   ├── __init__.py               # 统一导出：MemoryManager / get_manager / memory_tool 等
│   │   ├── base.py                   # BaseMemory 抽象基类：add / retrieve / forget
│   │   ├── item.py                   # MemoryItem 统一数据结构（Pydantic）
│   │   ├── manager.py                # MemoryManager 调度三层 + consolidate / forget；get_manager 按 user_id 缓存
│   │   ├── working.py                # 工作记忆：TTLCache 纯内存、会话级、不落盘
│   │   ├── episodic.py               # 情景记忆：发生过什么；chromadb 向量 + SQLite 事件表
│   │   ├── semantic.py               # 语义记忆：事实与偏好；chromadb + networkx 关系图
│   │   └── tool.py                   # memory_tool：@tool 注册给 LangGraph agent
├── test/                             # 评估体系（手册见 test/README.md）
│   ├── __init__.py
│   ├── eval_generation.py            # 生成侧评估 + 指标工具箱：find / run / report 三子命令
│   ├── run_ablation_retrieval.py     # 检索消融 runner：6 组配置批量跑 + 逐组对比
│   ├── eval_set_v2.json              # V2 评估集：61 题（单源 22 / 多源 29 / 无答案 10），GT 全填实
│   ├── result_ablation.json/         # 六组消融结果（base + exp1~exp5，同口径）
│   ├── inspect_chunks.py             # 零成本抽查切块原文（读 docstore，不调 embedding）
│   └── README.md                     # test 目录手册：命令 + 消融结果与分析
├── resource/                         # 语料源（忽略）
│   ├── hello-agents-main/            # 教程 md / py
│   └── CNbook_data/                  # 7 本中文 epub
├── faiss_index_v2/                   # 向量库产物 index.faiss + index.pkl（忽略，可重建）
├── checkpoints/                      # SqliteSaver 对话检查点（忽略）
├── memory_data/                      # 记忆系统 chromadb 默认落盘（忽略）
├── .memory_data/                     # 记忆系统 SQLite：事件表 + 关系图（忽略）
├── .env                              # 真实密钥（忽略，不提交）
├── .env.example                      # 环境变量模板（占位符，可提交）
├── .gitignore
├── .vscode/settings.json             # 编辑器配置（conda 环境 / 自动保存）
├── requirements.txt                  # 固定版本依赖清单
├── docs/                             # 设计与实验文档（按项目演进编号）
│   ├── 01-RAG-FLOW.md                # RAG 全链路函数、输入输出、LLM 调用点
│   ├── 03-PROMPT-ENGINEERING.md      # 提示词工程规划与进度
│   ├── 04-MEMORY-DESIGN.md           # 记忆系统设计（已落地 src/memory/）
│   └── 05-ABLATION-EXPERIMENT.md     # 消融实验方案与代码说明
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
python -m src.rag.ingest --all --db faiss_index_v2   # 全量重建 V2 库（标题切分 600/80，约 4856 块）
python -m src.rag.ingest --books                     # 增量加电子书到现有库（只 embed 新块；重复跑会重复追加）
```

> `--db` 默认就是 `faiss_index_v2`（与线上检索同库）。切分参数一改，chunk id 全变，评估集必须重标——不要为了试参数随手重建。

### 2. 终端对话

```bash
python -m src.cli              # 默认入口 main_stream()：ReAct + 流式输出 + 人工审批
```

入口在 `src/cli.py` 末尾：默认调用 `main_stream()`；`main()`（非流式）与 `main_supervisor()`（多 Agent）保留作对照，切换只需改入口那一行。

对话中模型要检索时会暂停等人工审批，输入 `y` 批准 / `n` 拒绝；输入 `q` 退出。

也可通过门面在代码里调用，一行切换三种模式：

```python
from src.agent import HelloAgentsRAG

agent = HelloAgentsRAG(mode="rag")       # 亦可 "react" / "supervisor"
agent.ask("ReAct 的核心循环是什么？")
agent.new_session("user-002")            # 换 thread_id，历史隔离
```

门面遇人工审批会抛 `RuntimeError`（它不替你批准）；需要 HITL 时用 `src.cli` 入口。

### 3. 检索消融实验（六组矩阵）

```bash
python -m test.run_ablation_retrieval                          # 全部 6 组
python -m test.run_ablation_retrieval --groups base exp2_rerank exp4_hyde   # 只跑指定组
python -m test.run_ablation_retrieval --ks 3,5,7,10 --k 5      # 默认即此口径
```

每组 = 一种模块开关组合（base / +BM25 / +rerank / +MQE / +HyDE / 全开），只做检索不生成答案，输出到 `test/result_ablation.json/`，自带逐组报告与 base 对比。MQE/HyDE 组每题多调 LLM（改写 / 假设文档）与 embedding。

### 4. 生成侧评估（端到端，计费高）

```bash
# 跑生成 + 3 个 judge（graph 生成答案 + 忠实度/逐fact正确性/拒答判定）
python -m test.eval_generation run --evalset test/eval_set_v2.json \
    --out test/result_gen_exp2.json --retriever exp2 --ks 3,5,7,10 --k 5
python -m test.eval_generation run --evalset test/eval_set_v2.json \
    --out test/result_gen_exp4.json --retriever exp4 --ks 3,5,7,10 --k 5

# 报表 + 对比（零成本，可反复跑）
python -m test.eval_generation report --result test/result_gen_exp4.json \
    --compare test/result_gen_exp2.json --ks 3,5,7,10 --k 5
```

`--retriever` 选择消融配置（exp2 = 向量+BM25+RRF+rerank 基线；exp4 = 再加 HyDE，消融推荐配置）。**每题只检索一次**：结果既用于算检索指标（`top_ids`），也直接喂给 graph 拼 context——指标与生成严格同源，且省掉一次 embedding + rerank。`--retrieval-only` 只跑检索不调 LLM。

**成本提示**：`run` 每题 1 次 graph 生成（含路由/改写 2 次 LLM）+ 约 2~3 次 judge 调用，61 题约 250+ 次 LLM 调用；跑之前确认 ModelScope / 百炼余额。

### 5. 辅助工具（零成本）

```bash
python -m test.eval_generation find "文本切块" --heading   # 扫 V2 库定位 gold id（支持标题路径搜索）
python -m test.inspect_chunks --stats                      # 切块字数分布
python -m test.inspect_chunks -n 5                         # 随机抽查切块原文
```

## 消融实验结果

评估口径：V2 库（600/80，4856 块）+ 61 题 + `ks=3,5,7,10` / `k=5`，六组同口径。多源指标 n=29、单源指标 n=22，无答案组不进检索指标（只算拒答率）。本表数字全部由结果文件重算核验（完整数据与逐模块分析见 `test/README.md` 第八章）。

| 组 | 配置 | 严格Recall@10 | 宽松Hit@10 | 自定义Hit@10 | Precision@3 | 单源Hit@10 |
|---|---|---|---|---|---|---|
| base | 纯向量 | 0.425 | 0.724 | 0.483 | 0.230 | 0.818 |
| exp1_bm25 | +BM25/RRF | 0.368 ↓ | 0.655 ↓ | 0.414 ↓ | 0.184 ↓ | 0.773 ↓ |
| exp2_rerank | +rerank | 0.445 | 0.759 | 0.483 | 0.287 | 0.818 |
| exp3_mqe | +MQE（4路） | 0.480 | **0.793** | 0.552 | 0.299 | 0.773 ↓ |
| **exp4_hyde** | **+HyDE（推荐）** | **0.488** | **0.793** | **0.586** | **0.299** | **0.864** |
| exp5_全开 | MQE+HyDE | 0.445 ↓ | 0.759 | 0.483 ↓ | 0.276 ↓ | 0.773 ↓ |

**exp4 对 base 的总收益**：严格 Recall@10 +0.063、宽松 Hit@10 +0.069、自定义 Hit@10 +0.103、Precision@3 +0.069、单源 Hit@10 +0.045，无任何指标回退；embedding 开销每题 2 次（次低）。

六条结论：

1. **BM25 单加为负增益**：RRF 融合把字面匹配块掺进前排，稀释语义命中；其价值在扩候选，代价由 rerank 偿还后转正（exp2 全面追平或超过 base，宽松 Hit@3 +0.172）。
2. **MQE（mqe_n=3）有真实多源增益**：严格 Recall@10 +0.034、自定义 Hit@10 +0.069，但单源全线 −0.045、embedding 1→4 次/题。
3. **HyDE 性价比最高**：exp4（无 MQE、每题 2 次 embedding）严格 Recall@10 = 0.488 ≥ exp3 的 0.480，单源 0.864 为六组最佳，全指标无回退——MQE 的多源增益被 HyDE 以一半成本覆盖并反超。
4. **全开反而退化（exp5 ≈ exp2）**：MQE 4 路 + HyDE 1 路共 9 路召回挤同一个 RRF 池（fuse_k=15），增益互相抵消——扩路类模块叠加存在稀释交互效应，每加一路都要重新验证全链路。
5. **排序收益要看 Precision@3，不是降噪率**：重排只改顺序不改集合，top-5 无关占比只降 0.02~0.03（口径钝感）；Precision@3 base 0.230 → exp4 0.299 才是排序质量的真增量。
6. **推荐配置 = exp4（向量 + BM25(RRF) + rerank + HyDE，MQE 关闭）；线上当前默认 = exp2**：exp4 指标最优但每题多一次 HyDE 的 LLM 调用，线上出于成本先取 exp2，切换只需改 `src/rag/retriever.py` 尾部 `PRESETS[2]` → `PRESETS[4]` 一个序位。

**V1 历史结果**（旧库 / 55 题，口径不同不可直接对比）：Hit@3=0.94、faithfulness=0.92、拒答 5/5。详细过程见 git 历史中的 `docs/02-TEST-RESULTS.md`（已删除）。

## 关键设计

- **先编号再过滤**：切块时先编 `id`，再剔除空壳标题块、清洗 epub 拆字空格——只改 `page_content` 不改 id，gold 全程有效、无需重标。
- **gold 全库独立标注**：标准答案从全库定位真正回答问题的正文块，不从检索结果里挑，避免「自己检索自己判断」的虚高。
- **检索分层**：向量 + BM25 双路召回保证别漏，RRF 按排名融合（量纲无关），rerank 精排保证准；rerank 挂了自动降级回融合排序。
- **评估与实现解耦**：`build_graph(retriever=None)` 支持注入消融配置检索器；生成侧评测里每题只检索一次，结果同时用于算指标和拼 context，`top_ids` 与生成资料严格同源。
- **查询路由**：固定 RAG 图先判 rag/chat，闲聊跳过检索直答；ReAct 图天然自带路由（模型自己决定调不调工具）。
- **消融驱动决策**：模块开关全部参数化（`AblationConfig`），上线哪个模块由实验数据决定，不拍脑袋——MQE 因稀释交互与成本被实验否决。
- **人机回路**：工具执行前 `interrupt()` 暂停，用户批准才真正检索，拒绝则回一条拒绝消息给模型。
- **门面封装**：`HelloAgentsRAG.ask()` 统一三种图的调用与 config；遇审批抛错，不替用户擅自批准。

# 后记（自用）
- 切分后去掉多余字符
- 分块后的 path（heading_path）是否可用于检索召回
- 设计权限控制
- MQE / HyDE 消融已做（见 `test/README.md` 第八章）；生成侧 exp2 vs exp4 端到端对比已跑完（第九章）：exp4 零回退、Faithfulness 1.000 / 幻觉率 0。**线上出于效率暂留 exp2**（零查询改写成本）；要切 exp4 改 `src/rag/retriever.py` 尾部 `PRESETS[2]` → `PRESETS[4]` 即可（代价：每题多 1 次 HyDE LLM 调用）
