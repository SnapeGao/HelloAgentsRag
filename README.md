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
| 记忆 | SqliteSaver + thread_id 持久化多轮对话 |
| 评估 | 自建 50 题集 + Hit Rate + LLM-as-Judge faithfulness |

## 环境准备

1. Python 3.12（项目用 `/Library/miniconda3/envs/langgraph` 这个 conda 环境）。
2. 安装依赖：`pip install -r requirements.txt`（依赖清单见文末，需要主人自己补齐该文件）。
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

```
HelloAgentsRag/
├── src/
│   ├── cli.py           # 终端入口：ReAct 流式对话（默认）/ 非流式 / Supervisor
│   ├── graph.py         # 图编排：固定 RAG 图 + ReAct 图 + Supervisor 图
│   ├── retriever.py     # 检索层：向量 + BM25 召回 → RRF → rerank（对外 .invoke）
│   ├── ingest.py        # 建库层：解析 md/epub → 切块 → 向量化 → FAISS
│   ├── state.py         # 状态定义：RagState / ReActState
│   └── step3.py         # 第3步学习对照（最小检索链，非主线）
├── test/
│   ├── t01.py           # 评估脚本：Hit Rate / faithfulness / --find 定位
│   └── eval_set.json    # 50 题评估集（gold 全库独立标注）
├── resource/
│   ├── hello-agents-main/   # 教程源文件（176 个 md/py）
│   └── CNbook_data/         # 7 本中文 epub（325 章）
├── faiss_index/         # 向量库产物（index.faiss + index.pkl）
├── checkpoints*.db      # SqliteSaver 对话检查点
├── TEST-RESULTS.md      # 验证结果记录
└── README.md
```

## 运行

所有命令都在项目根目录执行，且必须用 `-m` 方式（包上下文）。

### 1. 建库（数据变化时才跑，会计费）

```bash
python -m src.ingest           # 只重建教程库
python -m src.ingest --books   # 增量加中文书到现有库（省钱，重复跑会重复追加）
python -m src.ingest --all     # 全量重建：教程 + 中文书合并（剔除空壳块、清洗拆字空格）
```

### 2. 终端对话

```bash
python -m src.cli              # 默认：ReAct 流式 + 人工审批
```

入口在 `src/cli.py` 末尾：当前调用 `main_stream()`；`main()`（非流式）与 `main_supervisor()`（多 Agent）保留作对照，切换只需改入口那一行。

对话中模型要检索时会暂停等人工审批，输入 `y` 批准 / `n` 拒绝；输入 `q` 退出。

### 3. 评估

```bash
python -m test.t01                       # Hit Rate（只调 embedding + rerank）
python -m test.t01 --faithfulness        # 追加忠实度（约 150 次 LLM 调用，最烧余额）
python -m test.t01 --find "关键词"        # 全库检索定位，查某题的答案块 id
```

**成本提示**：拆分检索层后，每次 `retriever.invoke()` 会额外调一次百炼 rerank，评估 50 题约 50 次；`--faithfulness` 再加约 150 次 ModelScope LLM 调用。跑之前确认两个平台余额。

## 当前结果

| 指标 | 达标线 | 结果 |
|---|---|---|
| Hit Rate | ≥ 0.9 | 0.94（47/50） |
| faithfulness | ≥ 0.8 | 0.92 |

详见 `TEST-RESULTS.md`。

## 关键设计

- **先编号再过滤**：切块时先编 `id`，再剔除空壳标题块、清洗 epub 拆字空格——只改 `page_content` 不改 id，50 个标注 gold 全程有效、无需重标。
- **gold 全库独立标注**：标准答案从全库定位真正回答问题的正文块，不从检索结果里挑，避免「自己检索自己判断」的虚高。
- **检索分层**：向量 + BM25 双路召回保证别漏，RRF 按排名融合（量纲无关），rerank 精排保证准；rerank 挂了自动降级回 RRF top-4。
- **人机回路**：工具执行前 `interrupt()` 暂停，用户批准才真正检索，拒绝则回一条拒绝消息给模型。
