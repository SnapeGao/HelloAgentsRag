# test/ 目录使用说明

本目录存放 RAG 项目的评测脚本与测试集。所有命令**在项目根目录**执行（不是 `test/` 内部）。

```
cd /Users/snape/workspace/vscode/HelloAgentsRag
```

## 文件清单

| 文件 | 用途 | 有无命令 |
|---|---|---|
| `eval_metrics.py` | **主力评测脚本**：定位 gold、跑评测、出指标报表 | 有，3 个子命令 |
| `inspect_chunks.py` | 随机抽查切块原文（**旧库**，见坑位说明） | 有 |
| `t01.py` | 旧版 RAG 评估脚本（已被 `eval_metrics.py` 取代） | 有，但已过时 |
| `t02.py` | 观察 ReAct 图的每步路由，确认 agent → tools → agent | 无参数，直接跑 |
| `eval_set_v2.json` | **当前测试集**：60 题（单源 20 / 多源 30 / 无答案 10） | 数据文件 |
| `eval_set.json` | 旧测试集（50 题，旧字段口径） | 数据文件 |
| `eval_set.json.bak` / `.bak2` | 旧测试集的历史备份 | 数据文件 |
| `__init__.py` | 使 `test` 成为 Python 包 | 无 |

---

## 一、eval_metrics.py（主力脚本）

三个子命令，`find` 和 `report` **零依赖、零 API 成本**；`run` 计费。

### 1. `find` —— 在 V2 库中按关键词定位 gold chunk id

扫的是冻结的 `faiss_index_v2`（按 800/80 重建，5032 块），不调 LLM、不向量化，标注测试集时用它找 id。

```bash
# 基本用法：搜正文关键词，输出 id / source / heading_path / 摘要
python -m test.eval_metrics find "提示词万能公式"

# 搜标题路径（章节标题已被剥进 metadata，正文里搜不到，用 --heading）
python -m test.eval_metrics find "4.2文本切块" --heading --source RAG实战

# 书名简称过滤 + 正则 + 控制条数与摘要长度
python -m test.eval_metrics find "提示词.*公式" --source CNbook_data --regex --limit 10 --chars 500

# 扫其他库（默认 faiss_index_v2）
python -m test.eval_metrics find "ReAct" --db faiss_index --limit 5
```

> **正文搜不到章节名？** 切分器把 `4.2文本切块` 这类标题剥进了 `heading_path`，正文不含标题行。
> 按章节定位必须加 `--heading` 改搜标题路径；再配合 `--source RAG实战` 这类书名简称就能精确定位。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `keyword`（位置参数） | 必填 | 搜索关键词，默认子串匹配 |
| `--db` | `faiss_index_v2` | 要扫的库目录 |
| `--source` | 无 | 按来源过滤（子串），如 `CNbook_data` / `RAG实战` / `docs` |
| `--heading` | 关 | 关键词改搜 `heading_path` 标题路径；默认搜正文 |
| `--limit` | 20 | 最多显示几块 |
| `--chars` | 500 | 每块摘要字数 |
| `--regex` | 关 | 把关键词当正则表达式 |

> 输出里同一个小节可能有 `#0`（空壳标题块）、`#1`（正文块）。空壳块不要进 GT，选含内容的那块。

### 2. `run` —— 跑检索 + 生成 + LLM Judge，导出结果 JSON

```bash
# 完整评测（计费：graph 生成 + 3 个 judge）
python -m test.eval_metrics run \
    --evalset test/eval_set_v2.json \
    --out test/result_baseline.json \
    --group baseline

# 实验组（重排模块落地后）
python -m test.eval_metrics run \
    --evalset test/eval_set_v2.json \
    --out test/result_experiment.json \
    --group experiment

# 只跑检索，不调 graph / judge（省钱，适合先验 GT 标注质量）
python -m test.eval_metrics run \
    --evalset test/eval_set_v2.json \
    --out test/result_retrieval_only.json \
    --group baseline --retrieval-only
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--evalset` | 必填 | 评测集路径（JSON 数组，兼容 jsonl） |
| `--out` | 必填 | 结果输出路径（JSON 数组） |
| `--group` | `baseline` | 组名：`baseline` / `experiment` |
| `--ks` | `1,3,4` | 要覆盖的 k，逗号分隔 |
| `--k` | 4 | 线上口径 k（与 retriever 一致） |
| `--retrieval-only` | 关 | 只跑检索，不调 graph / judge |

> 一次取 top-N，report 阶段再按 k 切片，避免每个 k 都重跑 rerank。

### 3. `report` —— 读结果 JSON 出分组指标报表

**零成本**，可反复跑；不 import 任何 langchain/faiss。

```bash
# 基本报表
python -m test.eval_metrics report \
    --result test/result_baseline.json --ks 1,3,4

# 基线 vs 实验组对比
python -m test.eval_metrics report \
    --result test/result_experiment.json \
    --compare test/result_baseline.json --ks 1,3,4

# 归因稳定性（可传多份权重扰动结果）
python -m test.eval_metrics report \
    --result test/result_experiment.json \
    --stability test/result_exp_w2.json \
    --stability test/result_exp_w3.json --ks 1,3,4

# 另存机器可读指标
python -m test.eval_metrics report \
    --result test/result_baseline.json --json-out test/stats.json
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--result` | 必填 | 结果 JSON 路径（兼容 jsonl） |
| `--compare` | 无 | 对照组结果 JSON（基线） |
| `--ks` | `1,3,4` | 报表覆盖的 k |
| `--k` | 4 | 线上口径 k |
| `--stability` | 空 | 可传多份，统计权重扰动下 Recall 波动（只衡量鲁棒性） |
| `--json-out` | 无 | 另存指标 JSON |

报表分组口径：

| 组 | 检索侧 | 生成侧 |
|---|---|---|
| 单源 | Hit@K | Correctness（逐 fact）+ Faithfulness |
| 多源 | 严格 Recall@K + 宽松 Hit@K + 自定义 Hit@K + Precision@K | 同上；`note` 含"冲突"的样本单列不打分 |
| 无答案 | — | 幻觉率 = 1 − 拒答率 |

---

## 二、inspect_chunks.py（切块原文抽查）

直接读 docstore，**不碰向量、不调 embedding**，零成本。注意：它写死 `DB_PATH = "faiss_index"`，扫的是**旧库**，不是 V2 库。

```bash
python -m test.inspect_chunks                       # 随机抽 5 块
python -m test.inspect_chunks -n 10 --seed 42       # 抽 10 块，固定种子可复现
python -m test.inspect_chunks --source CNbook_data  # 只看电子书块
python -m test.inspect_chunks --source docs         # 只看教程 md 块
python -m test.inspect_chunks --id "第十章#61"       # 按 id 片段查某块
python -m test.inspect_chunks --stats               # 只看字数分布
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-n` / `--num` | 5 | 随机抽几块 |
| `--seed` | 无 | 随机种子，固定后可复现 |
| `--source` | 无 | 只看 source 含此子串的块 |
| `--id` | 无 | 按 id 片段查块（子串匹配） |
| `--stats` | 关 | 打印字数分布（P10/P20/P40/P50/P90/P99） |

> 要查 V2 库，用 `eval_metrics.py find`；本脚本扫旧库，仅供历史对照。

---

## 三、t01.py（旧版评估，已被取代）

保留作历史参考。**两个问题**：① `.venv` 依赖残缺时 import 阶段就失败；② `--find` 扫的是旧库 `faiss_index`，用它的 id 标 V2 测试集会全部对不上。新工作请用 `eval_metrics.py`。

```bash
python -m test.t01 --bootstrap      # 逐题检索，导出候选供人工标 gold
python -m test.t01                  # 读标注，算多 gold Hit@4 与拒答率
python -m test.t01 --multi-k        # 打印 k=1/3/5/10 的 Hit/Recall 曲线
python -m test.t01 --faithfulness   # 生成回答后让 judge 打分（最贵）
python -m test.t01 --find "ReAct"   # 全库扫描关键词，定位 gold id
```

禁止拿 top-4 候选自评，否则 Hit Rate 恒为 100%。

---

## 四、t02.py（ReAct 图路由观察）

无命令行参数，直接跑。用 `stream_mode="updates"` 打印每步节点更新，确认 `agent(tool_calls) → tools(tool 结果) → agent(最终答案)` 的路由。需联网。

```bash
python -m test.t02
```

---

## 五、数据文件

### eval_set_v2.json（当前测试集）

JSON 数组，60 条，字段严格如下。**答案由人工标注，禁止用召回结果自动生成 GT。**

```json
{
  "query": "用户提问",
  "query_type": "single / cross / no_answer",
  "relevant_chunk_ids": ["最小必要 chunk id"],
  "all_relevant_chunk_ids": ["全部相关 chunk，含冗余切片"],
  "reference_answer": "人工基于 GT 写出的答案",
  "fact_list": ["可独立判分的事实点"],
  "note": "冲突/版本差异等备注"
}
```

| 字段 | 填写要点 |
|---|---|
| `query_type` | `single`（单源）/ `cross`（多源互补）/ `no_answer`（库里无答案） |
| `relevant_chunk_ids` | 最小必要集合；单源选 1 条最优块，多源选互补的若干条 |
| `all_relevant_chunk_ids` | **必填**，含冗余重复块；重排降噪率依赖此字段 |
| `reference_answer` | 只能从 GT 块提取信息，不引入外部常识；无答案组统一写"知识库无相关信息，无法回答" |
| `fact_list` | 逐 fact 判 0/1 求平均，比整体打分稳定；空数组会跳过 Correctness |
| `note` | **只有真有原文冲突时才写"冲突"二字**——脚本靠它把样本排除出常规打分 |

### eval_set.json / eval_set.json.bak / eval_set.json.bak2

旧测试集与备份，字段口径为旧版（`question` / `relevant_chunk_ids` / `is_answerable`）。脚本的 `normalize()` 兼容旧字段，可读但不再维护。

---

## 六、典型工作流

```bash
# 阶段 1：标注测试集（零成本）
python -m test.eval_metrics find "关键词" --limit 10     # 找 gold id
# 手工填入 eval_set_v2.json 的 GT / 答案 / fact_list

# 阶段 2：跑基线（计费）
python -m test.eval_metrics run \
    --evalset test/eval_set_v2.json --out test/result_baseline.json --group baseline

# 阶段 3：看指标（零成本，可反复调）
python -m test.eval_metrics report --result test/result_baseline.json --ks 1,3,4

# 阶段 4：重排模块落地后，跑实验组并对比
python -m test.eval_metrics run \
    --evalset test/eval_set_v2.json --out test/result_experiment.json --group experiment
python -m test.eval_metrics report \
    --result test/result_experiment.json \
    --compare test/result_baseline.json --ks 1,3,4
```

---

## 七、环境提醒与已知坑

1. **依赖不全**：当前 `.venv` 缺 `dotenv`、`langchain-openai`、`langchain-community`、`langchain-text-splitters`、`faiss-cpu`、`rank-bm25`、`jieba` 等（`requirements.txt` 里都有）。`run` / `t01` / `t02` / `inspect_chunks` 会在 import 阶段失败；**`eval_metrics.py find` 和 `report` 不受影响**。跑 `run` 前先补依赖。

2. **库路径不一致**：`eval_metrics.py find` 默认扫 V2 库（`faiss_index_v2`）；`inspect_chunks.py` 和 `t01.py --find` 扫旧库（`faiss_index`）。标 V2 测试集时**只能用前者**。

3. **切分已冻结**：V2 切分（7434 块）已验证并冻结。改动切分会让所有 GT chunk id 失效，测试集必须重标。

4. **代码截断**：约 7.1% 的块存在代码块被拦腰截断（如 GSSC 的 `_compress` 函数续在后续 3 块）。标这类题时把续块 id 一起放进 `all_relevant_chunk_ids`，或选代码完整的块作 gold。
