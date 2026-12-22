# 验证测试结果记录（V1 时代 · 历史存档）

> 记录日期：2026-12-11 ~ 12-12
> 工程：HelloAgentsRag —— HelloAgents 教程知识智能问答系统（终端 RAG）
> 说明：本文只记验证相关的技术与结果，实现细节见学习文档。
>
> **状态（2026-12-22）**：本文是 **V1 时代（旧库 / 55 题 / `test/t01.py`）的踩坑与结果存档**，
> 数字与结论不可与现行口径直接对比。现行评估体系（V2 库 / 61 题 / `eval_generation.py` /
> 消融六组）见 `test/README.md` 与 `docs/05-ABLATION-EXPERIMENT.md`。文中所有"待执行"事项
> 均已执行完毕，结果以正文为准。保留本文的价值：指标设计的推导过程、异常定位方法论、
> GT 标注的审阅标准。

## 一、现阶段技术

| 层次 | 技术 | 用途 |
|---|---|---|
| 流程编排 | LangGraph（StateGraph / 条件边 / 循环 / checkpointer） | RAG 固定图 + ReAct 图 + Supervisor 图 |
| 生成模型 | DeepSeek（ModelScope 兼容接口，ChatOpenAI 封装） | rewrite / generate / 评估 judge |
| 嵌入模型 | 阿里云百炼 DashScope（OpenAI 兼容 embedding） | 问题与文档的向量化 |
| 向量库 | FAISS（本地 `faiss_index/`，`index.faiss` + `index.pkl`） | 向量召回 top-10 |
| 检索层 | `src/retriever.py`：向量 + BM25(rank_bm25 + jieba) 双路召回 → RRF → qwen3-rerank | 混合检索，对外 `.invoke()` 返回 top-4 |
| 多轮记忆 | SqliteSaver（`checkpoints*.db` + `thread_id`） | 跨轮对话状态持久化 |
| RAG 工作流 | `START → rewrite → retrieve → generate → END` | 改写追问补全指代 → 检索 → 带出处生成 |
| Agent 能力 | ReAct（`bind_tools` + `ToolNode` + `tools_condition`） | 模型自主决定是否调用检索工具 |
| 人在回路 | `interrupt()` + `Command(resume=...)` | 工具执行前人工审批（HITL） |
| 流式输出 | `stream_mode=["messages","updates"]` | CLI 逐字打印回答 |
| 多 Agent | `create_react_agent` + `create_supervisor` | researcher / writer 分工（保留作对照） |
| 评估 | 自建 55 题测试集（50 有答案 + 5 无答案）+ 多 gold Hit Rate / Recall + LLM-as-Judge 忠实度 | 把「RAG 好不好」变成数字 |

语料：`hello-agents-main` 教程 176 文件 + 7 本中文 epub 325 章；英文书暂不入库。

## 二、测试集结构（V1，已被 v2 取代）

> 现行测试集是 `test/eval_set_v2.json`（61 题：single 22 / cross 29 / no_answer 10，字段与判分口径
> 详见 `test/README.md` 第五章）。本节仅描述 V1 的 55 题口径，保留作设计演进记录。

| 项 | 内容 |
|---|---|
| 规模 | 55 题 = 50 有答案题 + 5 无答案题（拒答测试） |
| 来源权重 | 8 个来源等权：教程 8 题 + 7 本中文书各 6 题（8 + 7×6 = 50） |
| 每题字段（新 schema，2026-12-11 迁移） | `question` / `reference_answer` / `relevant_chunk_ids`(列表) / `must_include_facts`(列表,可选) / `is_answerable`(bool) |
| `relevant_chunk_ids` | 该题**所有**能独立回答的完整块 id（多 gold）。来源＝原全库定位的 gold + 其同章节相邻切块，**逐块审阅剔除跑题/承接上文/纯代码块后定稿**（2026-12-12）。当前 157 块，每题 1~4 个 |
| `is_answerable` | 有无答案。false 的 5 题不进 Hit/Recall 分母，走拒答指标 |
| `must_include_facts` | 答案必须含的事实点，可选、当前留空，供生成层评估 |
| gold 标注原则 | 原 gold 用 `--find` 从**全库**定位（不从检索结果挑，避免自证）；多 gold 补的是同一知识点的相邻块，经关键词扫描验证——跨书"命中"多为通用词撞车（`核心`+`循环`），真实相关块是同书相邻切块 |
| 判定口径 | 主指标 **k=3**（`invoke_ranked(top_n=10)` 后取前 3），另报 k=1/5/10 曲线；线上生成仍用 top-4 |
| 多 gold Hit Rate@k | 有答案题：top-k 里**至少一个** gold 命中即算对，命中题数 / 有答案题数；主报 @3 |
| Recall@k | 有答案题：每题 `\|top-k ∩ gold\| / \|gold\|`，再对题取平均（覆盖比例）；主报 @3 |
| 无答案题 | 不进 Hit/Recall（空集分母无意义）；检索层看 top-1 相似度是否低于阈值，生成层看回答是否说"资料未提及" |
| faithfulness 算法 | 固定 RAG 图生成回答 + context，judge LLM 判 0/1，取平均分 |

## 三、结果

主口径采用多 gold **Hit Rate@3**（IR 评估常用 k=1/3/5/10，k=4 非标准档位、较少使用）：

| 指标 | 达标线 | 当前 | 说明 |
|---|---|---|---|
| **Hit Rate@3** | ≥ 0.9 | **0.94（47/50）** | 多 gold：top-3 里至少一个 gold 命中即算对 |
| faithfulness | ≥ 0.8 | **0.92** | 回答忠实于检索资料，未瞎编 |

两项均达标。

**多 k 曲线**（`multi_k_metrics`：一次 `invoke_ranked(top_n=10)` 拿满候选，本地切 k，多 k 不增加 rerank 调用）：

| k | Hit@k | Recall@k |
|---|---|---|
| 1 | 0.58 | 0.20 |
| 3 | **0.94** | 0.41 |
| 5 | 0.96 | 0.45 |
| 10 | 0.98 | 0.54 |

数据有效性：Hit 随 k 单调不降、Recall 全程 ≤ 1，符合指标定义。曾出现 Hit 全 1.00、Recall 高达 3.45 的异常，定位为实现时 `matched=[g for g in top_k]` 误把整个 top-k 当成命中集（应为 `golds` 与 `top_k` 的交集），修正后恢复正常——记住两条数学不变量可快速证伪：Recall 不可能 >1、Hit 不会随 k 增大而下降。

**Recall 低的原因（一段话）**：Recall@4=0.43、即使放宽到 k=10 也只有 0.54，这不是检索能力差，而是「多 gold + 候选池上限」共同造成的结构性低分——评估集每题平均 3.14 个 gold（50 题共 157 块），且 48/50 题的 gold 是**连续切块**（一个知识点被切成相邻 3-4 段），而检索管线的候选池上限是 10（向量召回 10 + BM25 召回 10 → RRF 取 top-10 → rerank）， rerank 面对的 10 个候选里不可能同时塞进某一知识点的全部 3-4 段；从 k=4 到 k=10 Recall 只涨 0.11、反推 k=10 时平均也只召回约 1.7 个 gold，说明剩余 gold 大多**根本没进候选池**（召回层就没捞到），而非排在后面被截断。Hit@3=0.94 恰好证明检索几乎总能把「至少一个能答的块」送进前列。因此 Recall@4 反映的是评估口径（多 gold 覆盖完整度）而非检索质量，不宜单独当「召回率」写进简历。

## 四、本轮优化（B1：根治 epub 空壳标题块）

- 病根：epub 每章标题被切成独立块（形如 `【第2章 …】` 或解析失败的 `【未知】`），正文只有一行标题，却因标题词与问题高度重合霸占 top-4，把正文块挤出去——这是原先 4 道漏检题的共同原因。
- 处理：`src/ingest.py` 新增 `is_stub_chunk()`，在 `split_documents` 编号之后剔除这类块。
- 验证：全库 7145 块 → 剔除 230 → 6915 块；50 个 gold 零误伤、无需重新标注（先编号再过滤，保留块 id 不变）。
- 效果：重建库后 Hit Rate 从 0.92 升至 0.94。

## 四·五、B2 验证失败 + CJK 拆字空格根治（2026-12-11）

**B2 混合检索：验证后放弃，未实施。**
零成本用纯标准库实现 BM25 验证（未装 `rank_bm25`）：
- 4 道漏检题的 gold 在 BM25 里排 9/99/99/5，BM25 单独 top-4 命中率仅 0.48；
- 结论：BM25 救不了这几题，不值得装包。

**真正的病根：epub 按字拆字空格。**
清洗 gold 正文后发现，epub 正文被按字加空格拆碎（`提 示 词 的 类 型`、
`文 本 切 分 器`），既让 BM25 词项失配，也稀释向量语义。
诊断确认 4 道题的 gold 标注本身正确（都是完整正文），不是标注问题。

**根治方案（src/ingest.py 增量改，未新建文件）：**
- 新增 `normalize_cjk_spacing()`：只去掉「汉字 空格 汉字」之间的空格。
- 在 `split_documents` 编号+空壳过滤**之后**调用，且**只处理 epub 书块**
  （source 含 `CNbook_data`）。教程 md 的合法空格（章节标题、README 链接、
  代码字符串如「学习计划 学习经验」）原样保留——这是验证中发现并规避的坑。
- 放在编号之后 → 只改 page_content、不改 id → 50 个 gold 无需重标。

**干跑验证（不 embed）**：6915 块，id 唯一，50 gold 全在库，修复 1513 个 epub 块，
教程块零变化，`py_compile` 通过。

**执行结果**：重建后 CJK 空格清洗生效（当时的命令 `python -m src.ingest --all`，现路径已迁至 `src/rag/ingest.py`）。

## 四·六、B2 混合召回 + B3 Rerank（2026-12-11）

本阶段出于项目完整性考虑补齐完整检索链路（不赌指标提升）。**只改 `src/graph.py`，未新建文件。**

**实现（对外接口不变，仍是 `retriever.invoke(query)` 返回 top-4，下游一行不用改）：**
1. **向量召回**：`vector_retriever` k 从 4 放大到 10，先宽召回。
2. **BM25 召回**：纯标准库实现（不装 `rank_bm25`），从 docstore 建倒排索引，中文按单字+双字切分，top-10。
3. **RRF 融合**：按排名聚合 `1/(60+排名)`，与量纲无关，去重后取 top-10。
4. **Rerank**：调百炼原生 HTTP 接口 `qwen3-rerank`（标准库 urllib，不装 `dashscope` 包），复用 `EMBED_API_KEY`，不需 WorkspaceId，精排输出 top-4。
5. **降级**：rerank 失败（余额/网络/模型）自动回退 RRF 的 top-4，系统不挂。

**静态验证（未调 API、不计费）**：py_compile 通过；`HybridRetriever` 保留了 `vectorstore` 属性（`--find` 依赖它）；
BM25 把 ReAct 正文块捞回 top-2；RRF 把两路 20 条去重成 13 条；rerank 请求体构造正确。

**⚠️ 成本结构变化**：以前 `python -m test.t01` 只调 embedding（便宜），现在每次
`retriever.invoke()` 多一次百炼 rerank 调用（50 题 ≈ 50 次）。走**百炼 EMBED_API_KEY**，
与 ModelScope 无关。跑评估前确认百炼余额。

**执行结果**：已跑完。混合召回 + rerank 成为线上标准检索配置；后续在 V2 库上做过消融验证（BM25 / rerank 的边际收益结论见 `test/README.md` 第八章）。

## 四·七、测试集 schema 迁移：支持多 gold + 无答案题（2026-12-11）

**为什么要改**：多本书切块后，一个问题常有多块能回答（同一知识点被切成连续几段）；
单 `answer_id` 会把"召回了另一个正确块"误判为未命中（假阴性），压低 Hit Rate，
且无法算 Recall（单 gold 时 Recall ≡ Hit）。

**新 schema**（一份数据同时支撑 Hit / Recall / 拒答）：
```
question / reference_answer / relevant_chunk_ids[] / must_include_facts[] / is_answerable
```

**迁移结果**：50 有答案 + 5 无答案 = 55 题；多 gold 共 175 块；
每题 gold 数分布 {1:1, 3:22, 4:27}；所有 gold id 均在库、无答案题 gold 全空。
原文件已备份为 `test/eval_set.json.bak`。

**无答案题**（5 道，已核验库中只有零散提及、无完整答案）：量子计算如何纠错 /
CUDA 显卡驱动配置 / 图像分类模型训练 / 区块链共识机制 / 本书售价。

**多 gold 逐块审阅定稿（2026-12-12）**：规则生成的 175 块里混入了不相关块——
承接上一节的碎片、跑题段、纯代码/图片块。这些块检索系统正确地没召回，却被计入 gold
分母，把 Recall@4 压到 0.40（假的低分）。逐块读正文后剔除 18 块，定稿 157 块。

| 题 | 删掉的块 | 原因 |
|---|---|---|
| 2 Plan-and-Solve | #54 | temperature 调参，属上一节 |
| 3 Reflection | #76 | Plan-and-Solve 工作流程，属上一节 |
| 4 Agent 记忆分类 | #10 | 讲 RAG 系统，非记忆分类 |
| 5 MCP | #17 | ANP 服务发现，是另一个协议 |
| 7 上下文工程 | #3 | 纯图片标签 |
| 8 Agentic RL | #173 | tokenizer 解码代码 |
| 9 Agent 技术框架 | #747 | 论文选读附录，跑题 |
| 23 三大应用模式 | #1 #4 | 四大优势 / Stable Diffusion 案例，非三种模式 |
| 24 向量数据库 | #6 | 合成数据，跑题 |
| 26 多模态跨模态 | #4 | RetNet 混合架构，跑题 |
| 33 LangChain 模块 | #5 | 聊天消息示例，跑题 |
| 34 向量模型构建 | #4 | 野生动植物湿地，完全跑题 |
| 42 AI 幻觉 | #99 | 本章小结 |
| 44 OpenAI API | #123 | HelloWorld 输出示例 |
| 45 感知力行动力 | #7 #8 | 两个纯代码块 |
| 48 LangChain 六模块 | #144 | LCEL 串联示例，跑题 |

定稿分布：每题 gold {1:2, 2:2, 3:33, 4:13}，共 157 块，全部 id 在库。
判定标准：**把该块单独拿给一个人，他能回答这道题吗？** 能则留、不能则删。
备份：修正前为 `test/eval_set.json.bak2`（`.bak` 是 schema 迁移前）。
**修正后需重跑评估**：`python -m test.t01` 看 Recall@4 是否回升——这是数据修正，不是检索变强。

**⚠️ 破坏性变更**：旧 `hit_rate()` 读 `item["answer_id"]`，新数据无此字段，
直接跑 `python -m test.t01` 会 `KeyError`。
必须先把评估函数换成读 `relevant_chunk_ids` 的新版（代码文本见上文评估函数改造一节）。

## 五、异常记录

| 项 | 内容 |
|---|---|
| 现象 | 运行 `python -m test.t01 --faithfulness` 报 `OpenAIRateLimitError: 429 - insufficient balance` |
| 位置 | `faithfulness()` → `graph.invoke()` → `rewrite` 节点 → `llm.invoke()` |
| 原因 | **ModelScope（魔搭）推理 API 余额耗尽**（`api-inference.modelscope.cn`，模型 `deepseek-ai/DeepSeek-V4.1-Flash-1017`），非代码缺陷、非评估逻辑错误 |
| 定位依据 | 报错在 `rewrite` 节点的 `llm.invoke()`，该 llm 的 base_url 指向 ModelScope；而 embedding 走阿里云百炼 DashScope，Hit Rate 能跑出 0.94 说明 DashScope 余额正常 |
| 影响 | 该次运行中断；此前已完整跑出的 0.94 / 0.92 结果有效 |
| 处理 | 给 **ModelScope** 账户充值后直接重跑（不是阿里云百炼），无需改代码、无需重建库 |
| 备注 | faithfulness 每题 3 次 LLM 调用（rewrite + generate + judge），50 题约 150 次，是评估中最耗余额的一环 |

## 六、复现命令（V1 历史，已失效）

以下命令对应当时的代码路径（`src/ingest.py` / `test/t01.py` 均已迁移或被取代），保留作记录。
现行命令见 `test/README.md`。

```bash
python -m src.ingest --all        # 全量重建向量库（含中文书，剔除空壳块；会计费）
python -m test.t01                 # 多 gold Hit Rate / Recall（含 rerank，50 次）
python -m test.t01 --multi-k       # k=1/3/5/10 曲线，一次检索切 k，成本同上
python -m test.t01 --faithfulness  # 追加忠实度（约 150 次 LLM 调用，成本高）
```
