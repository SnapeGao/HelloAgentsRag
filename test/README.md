# test/ 目录使用说明

本目录存放 RAG 项目的评测脚本、测试集与消融实验结果。所有命令**在项目根目录**执行（不是 `test/` 内部）。


## 文件清单

| 文件 | 用途 | 有无命令 |
|---|---|---|
| `eval_generation.py` | **主力评测脚本**：定位 gold、跑评测、出指标报表 | 有，3 个子命令 |
| `run_ablation_retrieval.py` | **消融实验 runner**：批量跑 6 组配置，输出可被 `report` 直接读取的结果 | 有 |
| `inspect_chunks.py` | 随机抽查切块原文（读 docstore，零成本） | 有 |
| `eval_set_v2.json` | **当前测试集**：61 题（单源 22 / 多源 29 / 无答案 10） | 数据文件 |
| `result_ablation.json/` | **消融实验结果目录**：base + exp1~exp5 共 6 组，每组一个 JSON | 数据文件 |
| `result_gen_exp2.json` / `result_gen_exp4.json` | **生成侧端到端结果**：exp2 / exp4 配置，含回答、上下文与 judge 评分 | 数据文件 |
| `__init__.py` | 使 `test` 成为 Python 包 | 无 |

消融实验的完整方案（实验矩阵、模块开关设计、代码注释）见 `docs/05-ABLATION-EXPERIMENT.md`；**第八章是检索消融结果与分析结论，第九章是生成侧端到端对比（exp2 vs exp4）**。

---

## 一、eval_generation.py（主力脚本）


### 1. `find` —— 在 V2 库中按关键词定位 gold chunk id

扫描 `faiss_index_v2`（按 600/80 重建，4856 块），不调 LLM、不向量化，标注测试集时用它找 id。

```bash
# 基本用法：搜正文关键词，输出 id / source / heading_path / 摘要
python -m test.eval_generation find "提示词万能公式"

# 搜标题路径（章节标题已被剥进 metadata，正文里搜不到，用 --heading）
python -m test.eval_generation find "4.2文本切块" --heading --source RAG实战

# 书名简称过滤 + 正则 + 控制条数与摘要长度
python -m test.eval_generation find "提示词.*公式" --source CNbook_data --regex --limit 10 --chars 500

# 扫其他库（默认 faiss_index_v2）
python -m test.eval_generation find "ReAct" --db faiss_index_v2 --limit 5
```

> **正文搜不到章节名？** 切分器把 `4.2文本切块` 这类标题剥进了 `heading_path`，正文不含标题行。
> 按章节定位必须加 `--heading` 改搜标题路径；再配合 `--source RAG实战` 这类书名简称就能精确定位。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `keyword`（位置参数） | 必填 | 搜索关键词，默认子串匹配 |
| `--db` | `faiss_index_v2` | 要扫的库目录 |
| `--source` | 无 | 按来源过滤（子串），如 `CNbook_data` / `RAG实战` / `docs` |
| `--heading` | 关 | 关键词改搜 `heading_path` 标题路径；默认搜正文 |
| `--limit` | 40 | 最多显示几块 |
| `--chars` | 800 | 每块摘要字数 |
| `--regex` | 关 | 把关键词当正则表达式 |

> 输出里同一个小节可能有 `#0`（空壳标题块）、`#1`（正文块）。空壳块不要进 GT，选含内容的那块。

### 2. `run` —— 跑检索 + 生成 + LLM Judge，导出结果 JSON

```bash
# 完整评测（计费：graph 生成 + 3 个 judge）
python -m test.eval_generation run \
    --evalset test/eval_set_v2.json \
    --out test/result_baseline.json \
    --group baseline

# 只跑检索，不调 graph / judge（省钱，适合先验 GT 标注质量）
python -m test.eval_generation run \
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
| `--k` | 4 | 降噪率切片口径 k（线上实际喂 5 条，模拟线上请显式传 5） |
| `--retriever` | `exp2` | 评估哪套消融配置：`exp2`（基线）/ `exp4`（+HyDE） |
| `--retrieval-only` | 关 | 只跑检索，不调 graph / judge |

> 每题只检索一次：取满 `max(ks ∪ {k} ∪ {线上 5 条})` 后既写进 `top_ids` 供 report 切片，
> 也直接喂给 graph 的 retrieve 节点拼 context——指标与生成严格同源，且省掉一次 embedding + rerank。
> 副作用：评测里 rewrite 节点的改写不再影响检索结果（它仍会跑），检索指标衡量的是检索配置本身。
> **消融实验不用这个脚本**，用下面的 `run_ablation_retrieval.py`（只跑检索，不建 graph、不调 judge）。

### 3. `report` —— 读结果 JSON 出分组指标报表

**零成本**，可反复跑；不 import 任何 langchain/faiss。`run_ablation_retrieval.py` 的输出可直接喂给它。

```bash
# 消融结果报表（与 runner 的 ks/k 保持同一口径）
python -m test.eval_generation report \
    --result test/result_ablation.json/exp4_hyde.json --ks 3,5,7,10 --k 5

# 基线 vs 实验组对比
python -m test.eval_generation report \
    --result test/result_experiment.json \
    --compare test/result_baseline.json --ks 3,5,7,10

# 归因稳定性（可传多份权重扰动结果）
python -m test.eval_generation report \
    --result test/result_experiment.json \
    --stability test/result_exp_w2.json \
    --stability test/result_exp_w3.json --ks 3,5,7,10

# 另存机器可读指标
python -m test.eval_generation report \
    --result test/result_baseline.json --json-out test/stats.json
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--result` | 必填 | 结果 JSON 路径（兼容 jsonl） |
| `--compare` | 无 | 对照组结果 JSON（基线） |
| `--ks` | `1,3,4` | 报表覆盖的 k |
| `--k` | 4 | 降噪率切片口径 k |
| `--stability` | 空 | 可传多份，统计权重扰动下 Recall 波动（只衡量鲁棒性） |
| `--json-out` | 无 | 另存指标 JSON |

报表分组口径：

| 组 | 检索侧 | 生成侧 |
|---|---|---|
| 单源 | Hit@K | Correctness（逐 fact）+ Faithfulness |
| 多源 | 严格 Recall@K + 宽松 Hit@K + 自定义 Hit@K + Precision@K | 同上；`note` 含"冲突"的样本单列不打分 |
| 无答案 | —（GT 为空，不定义检索指标） | 幻觉率 = 1 − 拒答率 |

> 多源组不输出 Hit@K：命中任一 GT 的口径已被宽松 Hit 覆盖。旧版无条件输出这一列，
> 而多源分支从不累加该计数器，报表上恒为 0.000，会被误读成"多源全错"——已改为不输出。
> 宽松 Hit 若有题缺 `all_relevant` 标注，报表会打印降级题数。

---

## 二、run_ablation_retrieval.py（消融实验 runner）

批量跑检索消融矩阵：每组一个模块开关组合，一次取 top-`max(ks ∪ {k})` 条，本地按 k 切片。结果 JSON 兼容 `eval_generation.py report`。

```bash
# 跑全部组（对应 result_ablation.json/ 下 6 个文件）
python -m test.run_ablation_retrieval

# 只跑指定组 + 指定口径（组名空格分隔，不是逗号）
python -m test.run_ablation_retrieval --groups base exp1_bm25 --ks 3,5,7,10 --k 5
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--groups` | 全部 | **空格分隔**组名：`base` / `exp1_bm25` / `exp2_rerank` / `exp3_mqe` / `exp4_hyde` / `exp5_mqe_hyde` |
| `--outdir` | `test/result_ablation.json` | 结果目录，重跑会覆盖同名文件 |
| `--ks` | `3,5,7,10` | 要覆盖的 k，逗号分隔（自动去重） |
| `--k` | 5 | 降噪率切片口径（模拟线上喂 5 条） |

硬约束：**`fuse_k ≥ max(ks ∪ {k})`**。当前 `fuse_k=15`、`max=10`，余量 5，加 k=15 也不用改配置。

---

## 三、inspect_chunks.py（切块原文抽查）

直接读 docstore，**不碰向量、不调 embedding**，零成本。它写死 `DB_PATH = "faiss_index_v2"`，与线上检索同一库。

```bash
python -m test.inspect_chunks                       # 随机抽 5 块
python -m test.inspect_chunks -n 10 --seed 42       # 抽 10 块，固定种子可复现
python -m test.inspect_chunks --source CNbook_data  # 只看电子书块
python -m test.inspect_chunks --source docs         # 只看教程 md 块
python -m test.inspect_chunks --id "第十章#61"       # 按 id 片段查某块
python -m test.inspect_chunks --stats               # 只看字数分布
```

> 要按关键词定位 gold，用 `eval_generation.py find`（支持 `--heading` 搜标题路径）。

---

## 四、数据文件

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

#### 测试集结构与规模（v2 实际数据）

**总体规模**：JSON 数组，61 题，`relevant_chunk_ids` 共 114 条（最小必要集）、`all_relevant_chunk_ids` 共 117 条（含冗余切片），24 题带 `fact_list` 共 86 个事实点。

**题型分布与用途**：

| query_type | 题数 | 考察点 | 指标处理 |
|---|---|---|---|
| `single` | 22 | 单源定位：基础召回与排序质量 | 计入全部检索与生成指标 |
| `cross` | 29 | 多源互补：需要聚合多章信息才能答全 | 计入全部指标；多源 Hit 依赖 `relevant_chunk_ids` 的覆盖度 |
| `no_answer` | 10 | 拒答能力：库内确实无答案 | **不参与检索指标**（无 GT），只算拒答率/幻觉率 |

**字段实际用法**（以脚本真实读取为准）：

- chunk id 格式为 `docs/chapterN/<章节名>.md#<块序号>`，与 V2 切分的 `chunk_id` 一一对应；标注新题时用 `find` 命令查 id，不要手写。
- `relevant_chunk_ids`：最小必要集，长度 1–13 条不等，51 道有答案题平均 2.24 条（cross 组平均 3.14 条）；single 选 1 条最优块，cross 选互补的若干条。
- `all_relevant_chunk_ids`：必须是 `relevant_chunk_ids` 的**超集**（含冗余切片）；`relevant_chunk_ids` 为其前缀子集即可，降噪率按前者算。
- `reference_answer`：人工从 GT 块提炼，不允许引入库外常识；no_answer 组统一写"知识库无相关信息，无法回答"。
- `fact_list`：每条 fact 可独立判 0/1，Correctness 按"命中 fact 数 / 总 fact 数"逐题打分；空数组的题跳过 Correctness。
- `note`：当前 61 题全部为空（无冲突样本），保留字段是为将来多书内容冲突时排除打分。

**与脚本的字段映射**：评测集用 `single / cross / no_answer`，脚本内 `normalize()` 会映射为 `single_source / multi_source / no_answer` 后再进 `TYPE_CN` 报表层——**评测集字段不需要改成脚本内部名**，两边是设计好的两层，不是不一致。


### result_ablation.json/（消融实验结果目录）

每组一个 JSON 文件，字段与 `eval_generation.py run` 输出兼容（含 `top_ids` / `pre_rerank_ids`），可直接喂 `report`。

---

## 五、消融实验结果与分析（2026-12-21，mqe_n=3 / fuse_k=15 统一口径）

**口径**：61 题（单源 22 / 多源 29 / 无答案 10），`ks=3,5,7,10`、`k=5`，库 `faiss_index_v2`（600/80，4856 块），只测检索侧（生成侧端到端对比见第九章）。本节数字全部由结果文件重算核验，六组同口径。

**实验矩阵**：

| 组 | 配置 | 召回路数（多源组） | embedding 次/题 |
|---|---|---|---|
| base | 向量召回 → 直接返回 | 1 路向量 | 1 |
| exp1_bm25 | base + BM25（RRF 融合） | 1 vec + 1 bm25 | 1 |
| exp2_rerank | exp1 + rerank（qwen3-rerank） | 同上 | 1 |
| exp3_mqe | exp2 + MQE（mqe_n=3） | 4 vec + 4 bm25 | 4 |
| exp4_hyde | exp2 + HyDE（**无 MQE**） | 1 vec + 1 bm25 + 1 hyde | 2 |
| exp5_mqe_hyde | exp2 + MQE + HyDE（全开） | 4 vec + 4 bm25 + 1 hyde | 5 |

公共参数：`vec_k=bm25_k=hyde_k=10`、`fuse_k=15`、`rrf_k=60`、`mqe_n=3`、`top_n=10`。

### 1. 全量数据

**单源组（n=22）Hit@k**

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.682 | 0.773 | 0.773 | 0.818 |
| exp1 | 0.727 | 0.773 | 0.773 | 0.773 |
| exp2 | 0.727 | 0.818 | 0.818 | 0.818 |
| exp3 | 0.682 | 0.773 | 0.773 | 0.773 |
| **exp4** | 0.727 | 0.818 | 0.818 | **0.864** |
| exp5 | 0.727 | 0.773 | 0.773 | 0.773 |

**多源组（n=29）严格 Recall@k**

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.279 | 0.333 | 0.379 | 0.425 |
| exp1 | 0.227 | 0.304 | 0.333 | 0.368 |
| exp2 | 0.307 | 0.388 | 0.428 | 0.445 |
| exp3 | 0.319 | **0.422** | **0.451** | 0.480 |
| **exp4** | 0.319 | 0.393 | 0.439 | **0.488** |
| exp5 | 0.296 | 0.388 | 0.416 | 0.445 |

**多源组（n=29）宽松 Hit@k**（top-k 摸到 ≥1 条相关块）

| 组 | @3 | @5 | @7 | @10 |
|---|---|---|---|---|
| base | 0.552 | 0.621 | 0.655 | 0.724 |
| exp1 | 0.448 | 0.586 | 0.621 | 0.655 |
| exp2 | 0.621 | 0.690 | 0.724 | 0.759 |
| exp3 | **0.655** | **0.724** | **0.759** | **0.793** |
| exp4 | 0.621 | 0.655 | 0.724 | **0.793** |
| exp5 | 0.621 | 0.690 | 0.724 | 0.759 |

**多源组（n=29）自定义 Hit@k**（召回 ≥⌈GT条数/2⌉）与 Precision@3

| 组 | 自定义@3 | 自定义@5 | 自定义@10 | Precision@3 |
|---|---|---|---|---|
| base | 0.310 | 0.379 | 0.483 | 0.230 |
| exp1 | 0.241 | 0.345 | 0.414 | 0.184 |
| exp2 | 0.310 | 0.379 | 0.483 | 0.287 |
| exp3 | 0.310 | **0.448** | 0.552 | 0.299 |
| **exp4** | **0.345** | 0.414 | **0.586** | **0.299** |
| exp5 | 0.276 | 0.379 | 0.483 | 0.276 |

**重排降噪**（top-5 无关占比，重排前 → 重排后）：exp2 0.835→0.804（−0.031）、exp3 0.827→0.796（−0.031）、exp4 0.824→0.800（−0.024）、exp5 0.827→0.808（−0.020）。

### 2. 逐模块结论

**① BM25 单加为负（exp1 vs base）**：多源全线下滑（宽松 Hit@3 −0.103、严格 Recall@10 −0.057、Precision@3 −0.046），单源深位 Hit@10 −0.045。机制：RRF 融合把"字面像但语义不对"的块混进列表，稀释了语义命中的排名。唯一正增益是单源 Hit@3（+0.045，精确词命中头部）。

**② rerank 是混合检索的必要搭档（exp2 vs exp1）**：全面转正——宽松 Hit@3 +0.172、Precision@3 +0.103、严格 Recall@10 +0.078，单源 Hit@10 收复到 0.818。**结论链：BM25 的价值在扩候选（捞回向量漏掉的），代价是排序被稀释，稀释由 rerank 偿还。exp2 各项全面追平或超过 base。**

**③ MQE（mqe_n=3）有真实多源增益，但性价比不如 HyDE（exp3 vs exp2；exp4 vs exp3）**：
- 增益面：多路改写确实捞回了额外 GT——严格 Recall@10 +0.034（0.445→0.480）、自定义 Hit@10 +0.069（0.483→0.552）、宽松 Hit@3 +0.034。**修正此前 mqe_n=2 版"严格 Recall 零增益"的结论：改写条数加到 3 后，查询端优化对多源覆盖是有效的。**
- 代价面：单源全线 −0.045（4 路召回稀释了 fuse_k=15 的候选池，rerank 只能在池内排序，救不回池外丢失）；embedding 调用每题 1→4 次。
- 决定性对比：**exp4（HyDE、无 MQE，每题 2 次 embedding）严格 Recall@10 = 0.488 ≥ exp3 的 0.480，且单源 Hit@10 0.864 vs 0.773**。MQE 的多源增益被 HyDE 以一半成本覆盖并反超——砍 MQE 的理由从"零增益"修正为"性价比不如 HyDE"。

**④ HyDE：单源修复 + 多源兜底（exp4 vs exp3，exp4 vs exp2）**：
- 叠在 MQE 上（exp4 vs exp3）：单源 Hit@10 +0.091（0.773→0.864，六组最佳）、Hit@3 +0.045、自定义 Hit@10 +0.034，修复了 MQE 的稀释伤害；
- 叠在 exp2 上（exp4 vs exp2）：**全指标 ≥ exp2**——严格 Recall@10 +0.043、自定义 Hit@10 +0.103、宽松 Hit@10 +0.034、Precision@3 +0.011、单源 @10 +0.045，唯一持平的是宽松 Hit@3（0.621）。
- 机制：用"假设答案"匹配语料里的答案段落，跨过 query→answer 语义鸿沟；且假设文档与原 query 语义对齐，不稀释候选池。

**⑤ MQE + HyDE 叠加互害，全开 ≠ 最优（exp5）**：exp5 是六组中重排组里最差的——严格 Recall@10 回落到 0.445（= exp2 水平，比 exp3 −0.034、比 exp4 −0.043），自定义 Hit@10 −0.103 vs exp4，单源 Hit@10 0.773 vs exp4 的 0.864。机制：MQE 的 4 路 + HyDE 的 1 路共 9 路召回挤同一个 fuse_k=15 池子，HyDE 的强候选被改写路的杂票挤出池外，**两个各有增益的模块叠加后增益互相抵消**。这是本实验最重要的反面结论：模块不是越多越好，扩路类模块（MQE/HyDE）共用一个 RRF 池时存在稀释交互效应，每加一路都要重新验证全链路。

**⑥ 降噪率数字偏小是口径钝感，不是 rerank 无用**：rerank 改变的是顺序不是集合，top-5 成员基本不变；排序收益应看 Precision@3（base 0.230 → exp4 0.299）与宽松 Hit@3，而非降噪 0.02~0.03。

### 3. 最终结论与推荐配置

```
多源宽松 Hit@10:   0.724 → 0.655 → 0.759 → 0.793 → 0.793 → 0.759
                   base  exp1  exp2  exp3  exp4  exp5
多源严格 Recall@10: 0.425 → 0.368 → 0.445 → 0.480 → 0.488 → 0.445
```

- **推荐线上配置 = exp4**：向量 + BM25(RRF) + rerank + HyDE，**MQE 关闭**。
- exp4 对 base 总收益：严格 Recall@10 +0.063、宽松 Hit@10 +0.069、自定义 Hit@10 +0.103、Precision@3 +0.069、单源 Hit@10 +0.045，**无任何指标回退**，embedding 开销次低（每题 2 次，仅高于 base/exp1/exp2 的 1 次）。
- 六组里两个"全无增益"的陷阱已被排除：exp1（BM25 裸加）与 exp5（全模块叠加）都不如 exp4——消融实验的价值正在于把这两个看似合理的选择排除掉。
- 若后续想保留 MQE：需先解决稀释交互（如提高 fuse_k、或 MQE/HyDE 二选一路由启用），并在统一口径下重验 exp5。

**待办**：① ~~生成侧未跑~~ **已完成**，端到端对比见下章「九、生成侧端到端评估」；② 严格 Recall 天花板约 0.5，剩余缺口大概率在切块质量（代码块截断、语义孤立块），查询端优化（MQE 多条改写 + HyDE）已接近收益边界。

---

## 六、生成侧端到端评估（2026-12-22，exp2 vs exp4）

**为什么选 exp2 和 exp4 做生成侧对比（而不是六组全跑）**：

1. **成本约束**：生成侧每题 = 生成 1 次 + 3 个 judge 调用（exp4 另加每题 1 次 HyDE），六组全跑成本 ×6，而 judge 自身有波动，组间真实 delta 会被噪声淹没——第六章已验证检索侧分层足够，生成侧只需验证"最优配置是否端到端成立"。
2. **exp2 = 工程基线**：向量 + BM25 + RRF + 重排，零查询改写 LLM 成本，是业界常规的混合检索方案，代表"不加查询增强"的对照档。
3. **exp4 = 消融最优**：第八章六组中唯一全指标无回退、严格 Recall@10 与单源 Hit@10 双最佳的配置。**exp2 → exp4 的差值恰好隔离出 HyDE 单模块的端到端贡献**——若选 exp3（+MQE）则混入的是 MQE 的贡献，且 MQE 在第八章有单源回退，不具备上线资格。
4. **base / exp1 / exp5 无对比价值**：base 缺 rerank 且检索劣势明显；exp1 已证明负增益；exp5 全开退化，三者都不能代表可上线方案，端到端验证只会重复已知结论。

因此生成侧采用"基线 vs 最优"的 A/B 设计，核心问题只有一个：**HyDE 带来的检索增益能否传导为生成质量增益**。

**口径**：与第八章消融同一份 61 题评测集、同一 `--ks 3,5,7,10 --k 5`；检索器通过 `--retriever exp2/exp4` 注入 `build_graph()`，指标检索与生成检索同源。完整流程 = 检索 → graph 生成 → 3 个 LLM judge，结果文件 `result_gen_exp2.json` / `result_gen_exp4.json`。

**⚠️ 与第八章单源数字的对照说明**：本章单源 Hit@k 与第八章 exp2 行不一致（0.727→0.773、0.818→0.864，各 +1 题），原因是 Workflow 题 GT 标注修正（原 GT #39 是 ReAct 代码段，从不被召回；修正为 #49/#50 后可召回）。多源组数字与第八章完全一致。**单源列以本章为准。**

### 1. 检索侧对比

| 指标 | exp2 | exp4 | Δ |
|---|---|---|---|
| 单源 Hit@10 | 0.864 | **0.909** | +0.045 |
| 多源 严格 Recall@5 | 0.388 | 0.411 | +0.023 |
| 多源 自定义 Hit@5 | 0.379 | 0.414 | +0.034 |
| 多源 Precision@5 | 0.207 | 0.221 | +0.014 |

方向与第八章 exp4 vs exp2 一致（消融口径 R@10 +0.043，此处按 @5 切片），HyDE 的召回增益在端到端复现。

### 2. 生成侧对比

| 指标 | exp2 | exp4 | Δ |
|---|---|---|---|
| 多源 Faithfulness | 0.931 | **1.000** | +0.069 |
| 单源 Faithfulness | 1.000 | 1.000 | 0 |
| 多源 Correctness | 0.518 | 0.542 | +0.024 |
| 幻觉率（无答案组） | 0.100 | **0.000** | −0.100 |
| 拒答率 | 0.900 | 1.000 | +0.100 |

**Correctness +0.024 要谨慎解读**：分题看是 6 升 4 降，幅度刚过 2pt 噪声阈值（61 题口径下单题差异 ≈ 2pt），judge 波动不可忽略——这个量级**不宜单独作为提升证据**。exp4 的硬增益是 Faithfulness 满分与幻觉率归零。

### 3. 三个典型题的归因

| 题 | exp2 | exp4 | 归因 |
|---|---|---|---|
| 多模态 vs 语言模型 LoRA | faith=0（模型答"资料未提及多模态"） | faith=1，且 top-k 捞回多模态书 #129 | HyDE 假设文档把 #129 拉进候选池，检索增益直接改善生成；该题干对检索依赖高 |
| 自研框架 GitHub Star（陷阱题） | 引用语料中真实存在的"9W Star"，判幻觉 | 正确拒答，且回答澄清"HelloAgents 自身无确切数字" | 换召回后上下文更贴题，模型拒绝脑补——幻觉率归零的主要贡献 |
| 智算集群算力投入 | faith=0 & corr=0 | faith=1 & corr=0 | exp2 的 faith=0 属 judge 波动（长答案 + context 截断）；corr=0 是真问题：检索命中但多源事实未覆盖，综合能力短板 |

### 4. 结论

- **exp4 端到端全面 ≥ exp2、零回退**，第八章"推荐 exp4"的检索侧结论在生成侧完整复现——Faithfulness 1.000 + 幻觉率 0 + 单源 Hit@10 0.909 是可写入简历的硬数字；Correctness 提升幅度小，不单独引用。
- **线上默认配置切换 exp4 的依据已齐**：改 `src/rag/retriever.py` 尾部 `PRESETS[2]` → `PRESETS[4]`，代价为每题多 1 次 HyDE LLM 调用。
- Correctness 双瓶颈（检索上界 R@10≈0.49 + 多源综合）的突破方向在切块质量与答案组织，查询端优化已接近收益边界（同第八章待办 ②）。

---

## 七、指标定义与计算方式（速查手册）

> 实现位置全部在 `eval_generation.py`；本节公式与代码逐条核对过（2026-12-22），口径冲突时以代码为准。

### 1. 检索侧（`retrieval_metrics`，约 L237）

设某题必要 chunk 集合 `GT = relevant_chunk_ids`，相关簇 `pool = all_relevant_chunk_ids`（GT 的超集），检索返回有序列表 `topK`（取前 K 条）。分组统计后按组平均。

| 指标 | 公式 | 衡量什么 | 样本范围 | 注意 |
|---|---|---|---|---|
| **Hit@K**（单源） | `topK ∩ GT ≠ ∅` 记 1，否则 0 | 能否命中唯一的必要块 | 单源 22 题 | 单源不算 Recall：GT 只有 1 条时 Recall 非 0 即 1，无信息量 |
| **严格 Recall@K**（多源） | `\|topK ∩ GT\| / \|GT\|` | 必要信息覆盖比例（要求答全） | 多源 29 题 | 对 K 敏感；K 不够大时天花板受限（本库 GT 平均 2.2 条，最大 13 条） |
| **宽松 Hit@K**（多源） | `topK ∩ pool ≠ ∅` 记 1 | 是否摸到相关簇（哪怕只沾一条冗余块） | 多源 29 题 | 最宽松的口径，只验证"方向对"；`all_relevant` 缺失时退化为 GT 口径（报表会打印降级题数） |
| **自定义 Hit@K**（多源） | `\|topK ∩ GT\| ≥ ⌈\|GT\|/2⌉` 记 1 | 过半命中算成功——介于宽松与严格之间 | 多源 29 题 | 折中口径：不苛求答全，但至少覆盖主要事实来源 |
| **Precision@K**（多源） | `\|topK ∩ GT\| / K`，逐题平均 | 返回 K 条里"有效资料"的占比 | 多源 29 题 | K>1 时天花板天然 <1（GT 平均仅 2.2 条），**跨组比较有效、跨 K 比较无效** |
| **降噪率**（`denoise_metrics`，约 L367） | 无关块占比变化：`noise = 1 − \|topK ∩ pool\| / K`，delta = 重排前 − 重排后 | rerank 把 RRF 池里的噪音挤出去的能力 | 有 `pre_rerank_ids` 的题 | `pre_rerank_ids` 由重排模块写入结果；没有该字段就不算（避免假数） |

**分组的三个硬规则**：`no_answer` 组无 GT，不参与任何检索指标（强行算只会得到无意义的 0）；多源组不输出 Hit@K（命中任一的口径已被宽松 Hit 覆盖，旧版恒 0.000 的假列已删）；`note` 含"冲突"的样本在生成侧单列不打分。

### 2. 生成侧（`generation_metrics` 约 L307，judge prompt 定义在 cmd_run 内 L748-783）

三个指标都是 **LLM-as-Judge**：跑完生成后单独调 judge 模型判分，只输出 JSON `{"score": 0/1}`（`judge_score` L802 解析）。回答与资料各截断 6000/2000 字符再送判。

| 指标 | 判定方式 | 公式 | 样本范围 | 注意 |
|---|---|---|---|---|
| **Faithfulness（忠实度）** | judge 判「回答中每个事实论断是否都能在召回 context 里找到依据」 | 0/1 逐题，组平均 | 单源 + 多源全部（冲突样本除外） | 衡量"不编造"的下限；回答里引用资料但未直接回答的情况可能被误判（见第九章智算集群题） |
| **Correctness（正确性）** | 逐 fact_list 事实点判「回答是否包含该信息」，每点 0/1 | 题目口径 = 每题命中比例的平均；事实点口径 = 全部 fact 汇总 | 仅带 `fact_list` 的 24 题共 86 点 | 两个口径数字不同（第九章 0.542 vs 0.465）；37 题无 fact_list 自动跳过，**别拿它和 61 题口径的检索指标直接比** |
| **拒答率**（no_answer 组） | judge 判「是否明确表示资料中无相关信息」；缺失时退化为关键词启发式（`REFUSAL_WORDS` L72）；两者都在时输出一致率 `judge_kw_agreement` | 拒答判 1 的比例 | 无答案 10 题 | judge 优先于关键词；关键词法会把"资料提到但未直接回答"误判为拒答 |
| **幻觉率** | 派生指标 | `1 − 拒答率` | 同上 | 库内确实无答案却给出具体内容才算幻觉 |

**judge 噪声提醒**（第九章实测教训）：61 题口径下单题差异 ≈ 2pt，组间 delta 小于 2pt 时判为噪声；长答案 + context 截断会造成偶发误判（faith 波动），结论一律以"方向 + 多题分布"为准，不引用单题或小幅 delta 作硬证据。

### 3. 指标选型速查

- 看**排序质量**（ranker 是否把对的排前面）→ Precision@K / Hit@K
- 看**召回完整性**（信息答全了吗）→ 严格 Recall@K
- 看**生成是否编造** → Faithfulness（高 ≠ 答对，只保证不脱离 context）
- 看**答案覆盖度** → Correctness（低 ≠ 编造，可能是没答全）
- 看**幻觉** → 幻觉率（只对 no_answer 组有意义）
