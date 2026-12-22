# 提示词工程规划（HelloAgentsRAG）

> 一句话定位：本项目做提示词工程，不是"把 prompt 文案写漂亮"，而是把散落各处的硬编码 prompt
> 改造成**可版本化、可 A/B、由评估指标驱动**的实验变量。文案优化只是结果，工程闭环才是本体。

> 前提：本规划不新建并行实现。所有改动在现行文件（`src/graphs/rag.py` / `test/eval_generation.py` 等）
> 上增量进行，代码按本文给出的文本直接落盘，并附行内注释。
>
> **2026-12-22 对齐现状**：初版规划基于 V1（55 题 / t01.py / graph.py）。此后代码重构 + 评估集升到
> v2（61 题 / eval_generation.py / graphs/rag.py），规划中的部分欠账已随重构顺带还掉（见 1.3 与进度追踪），
> 各阶段的"怎么验"命令以 `test/README.md` 现行手册为准。

---

## 一、现状盘点

### 1.1 生产 prompt 清单

| 编号 | 位置 | 作用 | 影响指标 | 主路径? | 现状 |
|---|---|---|---|---|---|
| P1 | `graphs/rag.py` `rewrite()` | 多轮指代改写为独立问题 | Hit@k（上游） | ✅ | 硬编码字符串，无版本 |
| P2 | `graphs/rag.py` `generate()` | 生成三条约束（据资料/没有说没有/标出处） | faithfulness、拒答率 | ✅ | 硬编码，无 A/B |
| P3 | `src/tools/knowledge.py` `search_knowledge` docstring | 工具选择依据（何时检索） | ReAct 调用准确率 | ✅ (react 模式) | 靠 docstring，无评估 |
| P4 | `graphs/supervisor.py` researcher prompt | 检索员角色说明 | 子 agent 质量 | ❌ | 无评估 |
| P5 | `graphs/supervisor.py` writer prompt | 写作员角色说明 | 子 agent 质量 | ❌ | 无评估 |
| P6 | `graphs/supervisor.py` supervisor prompt | 派活规则 | 路由准确率 | ❌（`__main__` 走 `main_stream`，supervisor 不在线路上） | 无评估 |
| P7 | `test/eval_generation.py` judge prompt | 忠实度裁判 + 拒答裁判 | faithfulness / 拒答率可信度 | 评估器本身 | **已升级**：拒答走 `refusal_judge`（judge 优先、关键词兜底）；逐 fact Correctness 已实现 |

### 1.2 项目已有的稀缺资产

- 61 题 v2 评估集（single 22 / cross 29 / no_answer 10），GT 脱离 top-k 独立标注，`all_relevant_chunk_ids` 共 117 块、`relevant_chunk_ids` 共 114 块。
- 指标组：Hit@k（严格/宽松双口径）、Precision@k、降噪率、Correctness（逐 fact）、Faithfulness、拒答率（judge 优先）。
- 检索消融六组同口径数字（base → exp5），每模块边际收益有数据。
- rerank 前后的可对比数据。

> 大多数团队做提示词工程卡在"没有可信的自动评估，只能凭感觉改"。本项目已具备可信评估，不存在这一障碍。
> 所以本规划不建设评估体系，只把 prompt 接上去。

### 1.3 欠账清单（2026-12-22 核销）

| 欠账 | 原状 | 现状 |
|---|---|---|
| 拒答率换 judge LLM | 曾是关键词匹配（有水分） | ✅ **已还**：`refusal_judge` judge 优先 + 关键词兜底，随 eval_generation 重构落地 |
| 激活 `must_include_facts` | 字段进 schema 但脚本不读 | ✅ **已还**：v2 集改名 `fact_list`（24 题共 86 个事实点），Correctness 逐 fact 判分已实现 |
| top-1 阈值闸门（第二次 A/B） | 未做 | ⬜ 仍欠，归阶段 3 附带 |

---

## 二、三条铁律（贯穿所有阶段）

1. **单变量**：一次只改一处 prompt，其余全部冻结。否则无法归因是哪项改动的功劳。
2. **评估先行**：先有可信指标再改文案。禁止"改完读两句觉得更顺"这种验收方式。
3. **主路径优先**：P1/P2 决定线上答案质量；P4/P5/P6 不在线路上，优先级最低，别在上面耗时间。

---

## 三、分阶段路线（核心）

### 阶段 0 — 基线与盘点（零成本）

- **目标**：动手前先把当前数字钉死，作为所有 A/B 的对照基线。
- **动作**：跑 `python -m test.eval_generation run --retriever exp2 --ks 3,5,7,10 --k 5` 与 `exp4` 同口径各一次，
  再 `report --compare` 出分组报表；基线数字记进本文档进度追踪。
- **完成标志**：有一张写明日期和数字的基线表（检索侧基线已有：消融六组，见 `test/README.md` 第八章；
  生成侧 exp2 vs exp4 端到端 run 已完成，见 `test/README.md` 第九章）。
- **成本**：生成侧 run 计费（graph 生成 + judge）。

### 阶段 1 — 把 prompt 变成可实验变量（零成本）

- **目标**：让 A/B 不用每次改函数体、不用新建文件。
- **动作**：在 `graph.py` 顶部加一组 prompt 常量 —— 每个可实验 prompt 放两个版本（v1=当前线上，v2=候选），加一个 `PROMPT_VERSION = {"rewrite": "v1", "generate": "v1"}` 开关；`rewrite()` / `generate()` 改为引用常量。
- **最小骨架示意**（完整代码动手时再打印，带行内注释）：

```python
# prompt 版本开关：A/B 只改这里一个字母，不动函数体
PROMPT_VERSION = {"generate": "v1", "rewrite": "v1"}

# 同一 prompt 的两个版本并排放，便于单变量对照
GENERATE_PROMPT = {
    "v1": "你是 HelloAgents 教程的问答助手。\n规则：只根据资料回答；...",
    "v2": "...",  # 阶段 2 再填
}
# 函数里按开关取：system = GENERATE_PROMPT[PROMPT_VERSION["generate"]].format(...)
```

- **坑**：`generate` 的 system 里带 `{context}` 占位符，迁移到常量后要用 `.format(context=...)` 或 f-string 注入，别把花括号在字典里就提前算掉。
- **完成标志**：改开关不动函数体，跑评估能拿到完全一样的基线数字（证明迁移无损）。
- **成本**：0。

### 阶段 2 — P2 `generate`：忠实度 & 拒答（最高 ROI）⭐

- **目标**：直接改善用户看到的答案质量，且评估现成。
- **变量候选**（一次只试一个）：
  - 拒答指令强度："资料里没有就说没有" → 明确给出拒绝句式，减少模型硬编。
  - 出处格式约束：统一 `[出处：id]` 位置，降低 judge 判"超出资料"的误伤。
  - 角色/语气：影响小，最后试。
- **怎么验**：faithfulness（LLM judge）+ 拒答率。
- **顺带还账**：~~把 `abstention_rate()` 的关键词匹配换成 judge LLM 判定~~ ✅ 已还（`refusal_judge`，judge 优先、关键词兜底）。
- **完成标志**：faithfulness 或拒答率有 ≥2pt 的可信提升，且 Hit@k 不降。
- **成本**：中（judge LLM，50+5 题；注意 429 余额）。

### 阶段 3 — P1 `rewrite`：Hit@k（上游杠杆）

- **目标**：多轮场景下的指代消解，让"它/刚才那个"变成可检索的独立问题。
- **变量候选**：改写指令的明确度、是否要求保留原关键词、是否禁止扩写。
- **怎么验**：构造一组多轮问题（追问带指代），看改写后检索的 Hit@k。**注意**：现有 55 题是单轮独立问题，测不出 rewrite 的价值——这一步需要先补一小批多轮测试样本（约 10 题）。
- **顺带还账**：top-1 阈值闸门（retrieve 后判断最高分是否达标，不达标跳过生成直接拒答），作为第二次 A/B 单独验。
- **完成标志**：多轮样本 Hit@k 提升，单轮基线不退化。
- **成本**：中（要补样本 + 检索）。

### 阶段 4 — P7 `judge`：校准尺子

- **目标**：先确认评估器本身可信，否则阶段 2 的 faithfulness 数字不可信。
- **动作**：人工标 10 题忠实度（0/1），对比 LLM judge 输出，算一致率；不一致的样本回头改 judge prompt 的判据措辞。
- **完成标志**：judge 与人标一致率 ≥0.8。
- **成本**：中（要人工标 10 题 + judge LLM）。

### 阶段 5 — 细粒度忠实度（✅ 数据与脚本已就位，剩 A/B 实验）

- **目标**：faithfulness 是粗暴的 0/1，用"必含事实覆盖率"得到 0~1 连续分。
- **已完成**：v2 集每题带 `fact_list`（24 题共 86 个事实点）；`eval_generation.py` 已实现逐 fact 判 0/1 的 Correctness。
- **剩余动作**：用 Correctness 当主指标，跑 P2 `generate` 的 prompt A/B，验证新指标能区分 0/1 判不出的中间质量档。
- **价值**：比 0/1 更敏感，prompt 微调能看出 gradation；直接对接简历"细粒度忠实度评估"。
- **成本**：低（judge 复用 run 流程）。

### 阶段 6 — P3/P4/P5/P6：低优先级（可选）

- P3 工具描述：只在你实际用 react 模式时优化，用工具调用准确率验。
- P4/P5/P6 多 agent：入口已切回 `main_stream`，除非要把 supervisor 重新上线，否则冻结。
- **完成标志**：非必需，按需。

### 阶段 7 — 固化 SOP + 简历提炼

- 把"改 prompt 的标准流程"写进本文档第八节，形成习惯。
- 简历侧：提示词工程的亮点写法见第九节。

---

## 四、A/B 实验标准流程（SOP）

每次改 prompt，走这 5 步，不跳步：

1. **定基线**：抄当前指标到日志表（带日期）。
2. **只改一个变量**：`PROMPT_VERSION[xxx] = "v2"`，其它一律不动。
3. **跑固定评估**：同一套 61 题 v2、同一套指标，不看别的。
4. **判定**：主指标不降 + 目标指标升 ≥2pt → 保留；否则回退 v1。
5. **归档**：把版本、改动点、数字记入评估结果章节（`test/README.md` 或新开结果文档），形成可追溯的对照表。

---

## 五、判据：什么算"改好了"

- **统计粒度**：61 题 v2 错 1 题 ≈ 1.6pt。低于 2pt 的变化当噪声，不宣称提升。
- **不牺牲原则**：目标指标上升但 Hit@k 或 faithfulness 下降 → 判失败，回退。
- **反例警示**：不要为了单个数字好看去迁就评估集（这个项目已经在 gold 标注上吃过"自证"的亏，铁律是 gold 独立于系统）。

---

## 六、成本与风险

| 活动 | 成本 | 备注 |
|---|---|---|
| 阶段 0/1 盘点与迁移 | 0 | 纯本地 |
| Hit@k / Recall@k 评估 | 低 | 只调 embedding |
| faithfulness / 拒答 judge | 中 | 每题多次 LLM，50 题约 150 次调用 |
| 429 insufficient balance | 风险 | 已出现过，余额不足时先充值再跑，不是代码问题 |

---

## 七、简历提炼（提示词工程怎么写）

不要写"熟悉提示词工程"这种空话。按这个结构写：

> 为 RAG Agent 建立**提示词 A/B 评估闭环**：将 N 处生成/改写 prompt 版本化，
> 基于 55 题独立标注测试集做单变量对照，faithfulness 从 X → Y、拒答率从 X → Y；
> 并校准 LLM judge 与人工标注一致率达 Z%。

关键数字来自阶段 0/2/4 的真实结果，不要提前编。

---

## 八、进度追踪（2026-12-22 更新）

- [x] 阶段 0：检索侧基线已钉死（消融六组，`test/README.md` 第八章）；生成侧 exp2 vs exp4 已跑完（第九章）
- [ ] 阶段 1：prompt 常量化 + 开关，迁移无损验证
- [x] 阶段 2 的评估侧：拒答换 judge（还账 1）；P2 文案 A/B 待做
- [ ] 阶段 3：rewrite 优化 + 补多轮样本 + top-1 闸门（还账 3）
- [ ] 阶段 4：judge 校准（人工标 10 题对照）
- [x] 阶段 5：fact_list 数据 + Correctness 脚本（还账 2）；用新指标做 A/B 待做
- [ ] 阶段 6：低优先级 prompt（按需）
- [ ] 阶段 7：SOP 固化 + 简历数字回填
