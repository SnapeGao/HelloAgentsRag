# test/ 目录使用说明

本目录存放 RAG 项目的评测脚本、测试集与消融实验结果。所有命令**在项目根目录**执行（不是 `test/` 内部）。

```
cd /Users/snape/workspace/vscode/HelloAgentsRag
```

> 当前 Python 环境为 conda `langgraph`（`/Library/miniconda3/envs/langgraph/bin/python`），依赖齐全。
> 项目内 `.venv` 依赖残缺，不要用它跑评测。

## 文件清单

| 文件 | 用途 | 有无命令 |
|---|---|---|
| `eval_metrics.py` | **主力评测脚本**：定位 gold、跑评测、出指标报表 | 有，3 个子命令 |
| `run_ablation.py` | **消融实验 runner**：批量跑 5~6 组配置，输出可被 `report` 直接读取的结果 | 有 |
| `inspect_chunks.py` | 随机抽查切块原文（**旧库**，见坑位说明） | 有 |
| `t01.py` | 旧版 RAG 评估脚本（已被 `eval_metrics.py` 取代） | 有，但已过时 |
| `t02.py` | 观察 ReAct 图的每步路由，确认 agent → tools → agent | 无参数，直接跑 |
| `eval_set_v2.json` | **当前测试集**：61 题（单源 22 / 多源 29 / 无答案 10） | 数据文件 |
| `eval_set.json` | 旧测试集（50 题，旧字段口径） | 数据文件 |
| `eval_set.json.bak` / `.bak2` | 旧测试集的历史备份 | 数据文件 |
| `result_ablation.json/` | **消融实验结果目录**：base + exp1~exp5 共 6 组，每组一个 JSON | 数据文件 |
| `__init__.py` | 使 `test` 成为 Python 包 | 无 |

消融实验的完整方案（实验矩阵、模块开关设计、代码注释）见项目根目录 `ABLATION-EXPERIMENT.md`；**本文第八章是实验结果与分析结论**。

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
| `--k` | 4 | 线上口径 k（与线上 graph 实际喂的条数对齐） |
| `--retrieval-only` | 关 | 只跑检索，不调 graph / judge |

> 一次取 top-N，report 阶段再按 k 切片，避免每个 k 都重跑 rerank。
> **消融实验不用这个脚本**，用下面的 `run_ablation.py`（后者独立加载检索器，不与线上 graph 耦合）。

### 3. `report` —— 读结果 JSON 出分组指标报表

**零成本**，可反复跑；不 import 任何 langchain/faiss。`run_ablation.py` 的输出可直接喂给它。

```bash
# 消融结果报表（与 runner 的 ks/k 保持同一口径）
python -m test.eval_metrics report \
    --result test/result_ablation.json/exp4_hyde.json --ks 3,5,7,10 --k 5

# 基线 vs 实验组对比
python -m test.eval_metrics report \
    --result test/result_experiment.json \
    --compare test/result_baseline.json --ks 3,5,7,10

# 归因稳定性（可传多份权重扰动结果）
python -m test.eval_metrics report \
    --result test/result_experiment.json \
    --stability test/result_exp_w2.json \
    --stability test/result_exp_w3.json --ks 3,5,7,10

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
| 无答案 | —（GT 为空，不定义检索指标） | 幻觉率 = 1 − 拒答率 |

> **已知显示瑕疵**：多源组第一行的 `Hit@K` 恒为 0.00（该计数器只在单源分支累加），是多源组的摆设列，忽略即可；多源组看下面四行。

---

## 二、run_ablation.py（消融实验 runner）

批量跑检索消融矩阵：每组一个模块开关组合，一次取 top-`max(ks ∪ {k})` 条，本地按 k 切片。结果 JSON 兼容 `eval_metrics.py report`。

```bash
# 跑全部组（对应 result_ablation.json/ 下 6 个文件）
python -m test.run_ablation

# 只跑指定组 + 指定口径
python -m test.run_ablation --groups base,exp1 --ks 3,5,7,10 --k 5
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--groups` | 全部 | 逗号分隔组名：`base` / `exp1_bm25` / `exp2_rerank` / `exp3_mqe` / `exp4_hyde` / `exp5_mqe_hyde` |
| `--ks` | `3,5,7,10` | 要覆盖的 k，逗号分隔（自动去重） |
| `--k` | 5 | 降噪率切片口径（模拟线上喂 5 条） |

硬约束：**`fuse_k ≥ max(ks ∪ {k})`**。当前 `fuse_k=10`、`max=10`，余量为零；要加 k=15 必须先把 `src/rag/ablation.py` 里的 `fuse_k` 提到 15。

---

## 三、inspect_chunks.py（切块原文抽查）

直接读 docstore，**不碰向量、不调 embedding**，零成本。注意：它写死 `DB_PATH = "faiss_index"`，扫的是**旧库**，不是 V2 库。

```bash
python -m test.inspect_chunks                       # 随机抽 5 块
python -m test.inspect_chunks -n 10 --seed 42       # 抽 10 块，固定种子可复现
python -m test.inspect_chunks --source CNbook_data  # 只看电子书块
python -m test.inspect_chunks --source docs         # 只看教程 md 块
python -m test.inspect_chunks --id "第十章#61"       # 按 id 片段查某块
python -m test.inspect_chunks --stats               # 只看字数分布
```

> 要查 V2 库，用 `eval_metrics.py find`；本脚本扫旧库，仅供历史对照。

---

## 四、t01.py / t02.py

`t01.py` 保留作历史参考，已被 `eval_metrics.py` 取代（且其 `--find` 扫旧库，id 对不上 V2 测试集）。

`t02.py` 无参数，用 `stream_mode="updates"` 打印 ReAct 图每步路由，需联网：

```bash
python -m test.t02
```

---

## 五、数据文件

### eval_set_v2.json（当前测试集）

JSON 数组，61 条，字段严格如下。**答案由人工标注，禁止用召回结果自动生成 GT。**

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

> 单源 22 题、多源 29 题的 `relevant_chunk_ids` 已全部填实；多源组 24/29 有 `fact_list`。多源题的典型问法是"概念对比 / 机制+应用 / 多环节综合"等跨块组合。

### result_ablation.json/（消融实验结果目录）

每组一个 JSON 文件，字段与 `eval_metrics.py run` 输出兼容（含 `top_ids` / `pre_rerank_ids`），可直接喂 `report`。

### eval_set.json 及备份

旧测试集与备份，字段口径为旧版。脚本的 `normalize()` 兼容旧字段，可读但不再维护。

---

## 六、典型工作流

```bash
# 阶段 1：标注测试集（零成本）
python -m test.eval_metrics find "关键词" --limit 10     # 找 gold id
# 手工填入 eval_set_v2.json 的 GT / 答案 / fact_list

# 阶段 2：消融实验（计费：embedding + rerank + MQE/HyDE 的 LLM 调用）
python -m test.run_ablation

# 阶段 3：出指标报表（零成本，可反复调）
python -m test.eval_metrics report \
    --result test/result_ablation.json/exp4_hyde.json --ks 3,5,7,10 --k 5
```

---

## 七、环境提醒与已知坑

1. **Python 环境**：当前依赖装在 conda `langgraph` 环境（`/Library/miniconda3/envs/langgraph/bin/python`）；项目内 `.venv` 依赖残缺（缺 `faiss-cpu`、`rank-bm25`、`jieba`、`langchain-openai` 等），不要用它。

2. **库路径**：`eval_metrics.py find` 默认扫 V2 库（`faiss_index_v2`，800/80 重建后 5032 块）；`inspect_chunks.py` 和 `t01.py --find` 扫旧库（`faiss_index`）。标 V2 测试集时**只能用前者**。

3. **切分已冻结**：改动切分会让所有 GT chunk id 失效，测试集必须重标。

4. **代码截断**：约 7.1% 的块存在代码块被拦腰截断。标这类题时把续块 id 一起放进 `all_relevant_chunk_ids`，或选代码完整的块作 gold。

5. **rerank 静默降级**：rerank API 异常会被 `try/except` 吃掉并打印 `[rerank 降级]`，实验组回退为无 rerank 排序——跑完实验要 grep 确认日志里没有这个标记，否则该组作废。

---

## 八、消融实验结果与分析（2026-12-21）

**口径**：61 题（单源 22 / 多源 29 / 无答案 10），`ks=3,5,7,10`、`k=5`，库 `faiss_index_v2`（800/80，5032 块），只测检索侧（生成侧待跑）。

**实验矩阵**：

| 组 | 配置 |
|---|---|
| base | 向量召回 → 直接返回 |
| exp1_bm25 | base + BM25（RRF 融合） |
| exp2_rerank | exp1 + rerank（qwen3-rerank，池 10 → 返 10） |
| exp3_mqe | exp2 + MQE（mqe_n=3，4 路召回） |
| exp4_hyde | exp2 + HyDE（假设文档路，**无 MQE**） |
| exp5_mqe_hyde | exp2 + MQE + HyDE（全开） |

公共参数：`vec_k=bm25_k=hyde_k=fuse_k=10`、`rrf_k=60`、`top_n=5`。

### 1. 全量数据

**单源组（n=22）Hit@k**

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.68 | 0.77 | 0.77 | 0.82 |
| exp1 | 0.73 | 0.77 | 0.77 | 0.77 |
| exp2 | 0.73 | 0.82 | 0.82 | 0.82 |
| exp3 | 0.68 | 0.77 | 0.77 | 0.77 |
| **exp4** | **0.73** | **0.82** | **0.86** | **0.86** |
| exp5 | 0.73 | 0.82 | 0.82 | 0.82 |

**多源组（n=29）严格 Recall@k**

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.28 | 0.32 | 0.38 | 0.43 |
| exp1 | 0.21 | 0.30 | 0.33 | 0.37 |
| exp2 | 0.31 | 0.39 | 0.43 | 0.45 |
| exp3 | 0.31 | 0.38 | 0.42 | 0.45 |
| **exp4** | **0.32** | 0.41 | 0.44 | **0.49** |
| exp5 | 0.32 | **0.42** | **0.46** | **0.50** |

**多源组（n=29）宽松 Hit@k**（top-k 摸到 ≥1 条相关块）

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.55 | 0.59 | 0.66 | 0.72 |
| exp1 | 0.48 | 0.59 | 0.62 | 0.66 |
| exp2 | 0.62 | 0.69 | 0.72 | 0.76 |
| exp3 | **0.69** | 0.72 | 0.76 | 0.79 |
| exp4 | 0.62 | 0.69 | 0.72 | 0.79 |
| exp5 | **0.69** | **0.76** | **0.79** | **0.83** |

**多源组（n=29）自定义 Hit@k**（召回 ≥⌈GT条数/2⌉）与 Precision@3

| 组 | 自定义@3 | 自定义@5 | 自定义@10 | Precision@3 |
|---|---|---|---|---|
| base | 0.31 | 0.38 | 0.48 | 0.23 |
| exp1 | 0.24 | 0.34 | 0.41 | 0.18 |
| exp2 | 0.31 | 0.38 | 0.48 | 0.29 |
| exp3 | 0.31 | 0.38 | 0.52 | 0.29 |
| **exp4** | **0.34** | **0.45** | **0.59** | **0.30** |
| exp5 | 0.28 | 0.41 | 0.59 | 0.30 |

**重排降噪**（top-5 无关占比，重排前 → 重排后）：exp2 0.84→0.80（−0.03）、exp3 0.84→0.81（−0.03）、exp4 0.82→0.80（−0.02）、exp5 0.82→0.79（−0.03）。

### 2. 逐模块结论

**① BM25 单加为负（exp1 vs base）**：多源全线下滑（宽松 Hit@3 −0.07、严格 Recall@10 −0.06），单源深位 Hit@10 −0.05。机制：RRF 融合把"字面像但语义不对"的块混进列表，稀释了语义命中的排名。唯一正增益是单源 Hit@3（+0.05，精确词命中头部）。

**② rerank 是混合检索的必要搭档（exp2 vs exp1）**：全面转正——宽松 Hit@3 +0.14、Precision@3 +0.11、严格 Recall@3 +0.10，单源 Hit@10 收复到 0.82。**结论链：BM25 的价值在扩候选（捞回向量漏掉的），代价是排序被稀释，稀释由 rerank 偿还。exp2 各项全面追平或超过 base。**

**③ MQE 收益有限且有副作用（exp3 vs exp2；exp5 vs exp4）**：只改善"摸到至少一条"（宽松 Hit@3 +0.07），严格 Recall 零增益（0.45 持平）；单源全线 −0.05（4 路召回稀释了 fuse_k=10 的候选池，rerank 只能在池内排序，救不回池外丢失）。exp5 vs exp4 复核：加 MQE 只换来多源宽松 Hit@3 +0.07、严格 Recall@10 +0.01，代价是单源 @7/@10 −0.04 和约 4 倍 embedding 调用。**MQE 证明多源丢分的瓶颈不在查询端（换问法捞不到），而在切块质量/向量表征。**

**④ HyDE 是性价比最高的模块（exp4 vs exp2，exp5 vs exp3）**：无论是否叠加 MQE，HyDE 都稳定提升严格 Recall@10（0.45→0.49 / 0.50）和自定义 Hit@10（0.48→0.59 / 0.59），且**不伤单源**（exp4 单源 @7/@10 反而 +0.04，为六组最佳）。机制：用"假设答案"匹配语料里的答案段落，跨过了 query→answer 语义鸿沟。

**⑤ 降噪率数字偏小是口径钝感，不是 rerank 无用**：rerank 改变的是顺序不是集合，top-5 成员基本不变；排序收益应看 Precision@3（0.23→0.30）与宽松 Hit@3，而非降噪 0.02~0.03。

### 3. 最终结论与推荐配置

```
多源宽松 Hit@10:  0.72 → 0.66 → 0.76 → 0.79 → 0.79 → 0.83
                  base  exp1  exp2  exp3  exp4  exp5
```

- **推荐线上配置 = exp4**：向量 + BM25(RRF) + rerank + HyDE，**MQE 关闭**。
- exp4 对 base 总收益：严格 Recall@10 +0.06、宽松 Hit@10 +0.07、自定义 Hit@10 +0.11、Precision@3 +0.07、单源 Hit@10 +0.04，**无任何指标回退**，且省掉 MQE 的 4 倍 embedding 成本。
- exp5 仅在"多源摸到率"（宽松 Hit@3 +0.07）上占优，若业务只要求"答案里出现相关信息"可考虑 exp5，否则不值得。

**待办**：① 生成侧未跑（Correctness / Faithfulness / 拒答率全为 N/A），最终配置的端到端评估是下一步；② 严格 Recall 天花板约 0.5，剩余缺口大概率在切块质量（代码块截断、语义孤立块），查询端已到收益边界。
