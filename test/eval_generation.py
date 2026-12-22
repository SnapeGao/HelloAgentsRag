"""RAG 分组评测：读 JSON 评测集，分组计算检索/生成/业务指标，输出基线 vs 实验对比表。

设计要点（对应评测方案）：
  1. `run`    —— 跑检索 + 生成 + LLM Judge，导出结果 JSON。这一步计费。
  2. `report` —— 纯本地读结果算指标，零外部依赖、零成本，可反复调整报表。
     因此 report 不 import 任何 langchain / faiss —— 报表调试不该被环境影响。

  分组：single_source / multi_source / no_answer 三套口径，不混算全局平均。
  守恒：基线/实验组共用同一份评测集、同一套 chunk、同一 embedding，
        只让「召回/重排逻辑」成为变量，否则对比无意义。

用法（项目根目录执行）：
  # A. 跑评测（计费），分别导出基线组与实验组
  python -m test.eval_generation run --evalset test/eval_set_v2.json \
      --out test/result_baseline.json --group baseline
  python -m test.eval_generation run --evalset test/eval_set_v2.json \
      --out test/result_experiment.json --group experiment

  # B. 出报告（零成本），可多 k、可对比
    # 看单份生成侧结果（exp2 或 exp4 任选）
    python -m test.eval_generation report --result test/result_gen_exp4.json --ks 3,5,7,10 --k 5

    # 两份对比（exp4 vs exp2，出 delta 列）
    python -m test.eval_generation report --result test/result_gen_exp4.json \
        --compare test/result_gen_exp2.json --ks 3,5,7,10 --k 5

    # 检索消融的某一组（注意是目录里的单组文件）
    python -m test.eval_generation report --result test/result_ablation.json/exp4_hyde.json --ks 3,5,7,10 --k 5


  # C. 只跑检索侧（不调用 graph / judge，适合先验证 GT 标注质量）
  python -m test.eval_generation run --evalset test/eval_set_v2.json \
      --out test/result_retrieval_only.json --group baseline --retrieval-only

评测集格式（JSON 数组，每个元素是一个 JSON 对象）——字段严格遵循标注规范：
{
  "query": "用户提问",
  "query_type": "single / cross / no_answer",
  "relevant_chunk_ids": ["最小必要 chunk id"],
  "all_relevant_chunk_ids": ["全部相关 chunk，含冗余切片"],
  "reference_answer": "人工基于 GT 写出的答案",
  "fact_list": ["可独立判分的事实点"],
  "note": "冲突/版本差异等备注"
}

内部口径映射（只发生在 normalize 里，不对外暴露）：
  query_type: single → single_source, cross → multi_source, no_answer 不变。
  这样分组统计、judge 分支不必改动。
结果文件 run 导出时也转回上面的对外字段，保证标注文件与结果文件字段一致。
兼容历史字段：type、ground_truth_chunk_ids、is_answerable，
以及脚本自身曾导出的内部键 gt / all_relevant，便于旧数据继续可读。

生成侧实验数据：
====================================================================
分组指标报告  （共 61 条）
====================================================================

【检索侧】
  单源组 (n=22)
     Hit@3=0.773  Hit@5=0.864  Hit@7=0.909  Hit@10=0.909
  跨文档多源组 (n=29)
     严格Recall@3=0.307  严格Recall@5=0.411  严格Recall@7=0.457  严格Recall@10=0.477
     宽松Hit@3=0.621  宽松Hit@5=0.690  宽松Hit@7=0.759  宽松Hit@10=0.759
     自定义Hit@3=0.310  自定义Hit@5=0.414  自定义Hit@7=0.483  自定义Hit@10=0.552
     Precision@3=0.287  Precision@5=0.221  Precision@7=0.172  Precision@10=0.128
  无答案组 (n=10)
     无 GT，不计算检索指标

【生成侧】
  单源组 (n=22)  Correctness=  N/A(n=0)  Faithfulness=1.000(n=22)  冲突样本不打分=0
  跨文档多源组 (n=29)  Correctness=0.542(n=24)  Faithfulness=1.000(n=29)  冲突样本不打分=0
  无答案组 (n=10)  拒答率=1.000  幻觉率=0.000  judge覆盖=10/10
      judge/关键词一致率=1.000

【业务专项：重排降噪】
  可用样本=51  top5无关占比 重排前=0.816 → 重排后=0.788  降噪=0.027

==============================================================================
基线 vs 实验组对比（变量仅为召回/重排逻辑）
==============================================================================
分组          指标                          基线      实验        Δ
------------------------------------------------------------------------------
单源组         hit@3                    0.773   0.773    0.000
单源组         hit@5                    0.864   0.864    0.000
单源组         hit@7                    0.864   0.909   +0.045
单源组         hit@10                   0.864   0.909   +0.045
单源组         faithfulness             1.000   1.000    0.000
跨文档多源组      strict_recall@5          0.388   0.411   +0.023
跨文档多源组      custom_hit@5             0.379   0.414   +0.034
跨文档多源组      precision@5              0.207   0.221   +0.014
跨文档多源组      correctness              0.518   0.542   +0.024
跨文档多源组      faithfulness             0.931   1.000   +0.069
无答案组        hallucination_rate       0.100   0.000   -0.100
------------------------------------------------------------------------------
业务专项        top5无关占比                 0.796   0.788    0.008

注：幻觉率 Δ<0 为改善；其余指标 Δ>0 为改善。
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TYPES = ("single_source", "multi_source", "no_answer")
# 注意：键是 normalize() 之后的内部名，不是评测集里的原始值。
# 评测集 query_type: single/cross/no_answer —— single→single_source、
# cross→multi_source 在 normalize 的 type_alias 里完成，no_answer 原样保留。
TYPE_CN = {
    "single_source": "单源组",
    "multi_source": "跨文档多源组",
    "no_answer": "无答案组",
}

# 拒答关键词：零成本判定 no_answer 题是否承认「资料未提及」。
# 注意这是启发式；严谨判定走 run 阶段的 judge，结果存进 refusal_judge 字段。
REFUSAL_WORDS = [
    "未提及",
    "没有提到",
    "资料中",
    "没有相关",
    "无法",
    "不包含",
    "没有找到",
    "未提供",
    "无相关信息",
    "无法回答",
]


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def field(item: dict, *names: str, default=None):
    """按优先级取第一个存在的字段，用于兼容新旧字段名。"""
    for n in names:
        if n in item and item[n] is not None:
            return item[n]
    return default


def load_jsonl(path: Path) -> list[dict]:
    """读 jsonl；同时兼容整文件是一个 JSON 数组（老 eval_set.json）。"""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def normalize(item: dict, default_group: str = "") -> dict:
    """把一条评测/结果记录规整到内部字段。

    对外只认标注规范字段（query / query_type / relevant_chunk_ids / ...）。
    query_type 的 single / cross 在这里映射为内部分组名 single_source /
    multi_source，使下游分组统计与 judge 分支无需改动。
    兼容历史字段与脚本自身导出的内部键，见文件头说明。
    """
    type_alias = {
        "single": "single_source",
        "cross": "multi_source",
        "no_answer": "no_answer",
        "single_source": "single_source",
        "multi_source": "multi_source",
    }
    raw_type = field(item, "query_type", "type", default="")
    raw_type = str(raw_type).strip() if raw_type else ""
    qtype = type_alias.get(raw_type, raw_type)
    if not qtype:
        # 旧格式只有 is_answerable：false → no_answer，true 无法区分单源/多源，
        # 退化为按 GT 数量推断（GT 只有 1 条即 single_source）。
        ans = field(item, "is_answerable", default=None)
        if ans is False:
            qtype = "no_answer"
        else:
            gts = (
                field(
                    item,
                    "relevant_chunk_ids",
                    "ground_truth_chunk_ids",
                    "gt",
                    default=[],
                )
                or []
            )
            qtype = "single_source" if len(gts) <= 1 else "multi_source"
    # 读取优先级：对外规范字段 → 历史字段 → 脚本自身曾导出的内部键。
    # 最后一项 "gt"/"all_relevant" 不可删：run 导出的结果文件用内部键，
    # report 再读时若没有它，检索指标会全部算成 0。
    gt = (
        field(item, "relevant_chunk_ids", "ground_truth_chunk_ids", "gt", default=[])
        or []
    )
    allrel = field(item, "all_relevant_chunk_ids", "all_relevant", default=None)
    return {
        "query": field(item, "query", "question", default=""),
        "type": qtype,
        "group": field(item, "group", default=default_group) or default_group,
        "gt": list(gt),
        "all_relevant": list(allrel) if allrel is not None else None,
        "reference_answer": field(item, "reference_answer", default="") or "",
        "fact_list": list(
            field(item, "fact_list", "must_include_facts", default=[]) or []
        ),
        "note": field(item, "note", default="") or "",
        "top_ids": list(field(item, "top_ids", default=[]) or []),
        "pre_rerank_ids": list(field(item, "pre_rerank_ids", default=[]) or []),
        "answer": field(item, "answer", default="") or "",
        "context": field(item, "context", default="") or "",
        "correctness_scores": list(field(item, "correctness_scores", default=[]) or []),
        "faithfulness_score": field(item, "faithfulness_score", default=None),
        "refusal": field(item, "refusal", default=None),
        "refusal_judge": field(item, "refusal_judge", default=None),
    }


def to_external(rec: dict) -> dict:
    """把内部记录转回对外字段口径。

    run 导出的结果文件必须与评测集使用同一套字段，避免"标注文件一套、
    结果文件另一套"的混乱。normalize 读回时会自动把 single/cross 映射回去。
    """
    type_rev = {
        "single_source": "single",
        "multi_source": "cross",
        "no_answer": "no_answer",
    }
    return {
        # ---- 与评测集严格一致的 7 个标注字段 ----
        "query": rec["query"],
        "query_type": type_rev.get(rec["type"], rec["type"]),
        "relevant_chunk_ids": list(rec["gt"]),
        "all_relevant_chunk_ids": (
            list(rec["all_relevant"]) if rec["all_relevant"] is not None else []
        ),
        "reference_answer": rec["reference_answer"],
        "fact_list": list(rec["fact_list"]),
        "note": rec["note"],
        # ---- 运行产物 ----
        "group": rec["group"],
        "top_ids": list(rec["top_ids"]),
        "pre_rerank_ids": list(rec["pre_rerank_ids"]),
        "answer": rec["answer"],
        "context": rec["context"],
        "correctness_scores": list(rec["correctness_scores"]),
        "faithfulness_score": rec["faithfulness_score"],
        "refusal": rec["refusal"],
        "refusal_judge": rec["refusal_judge"],
    }


def conflict_sample(item: dict) -> bool:
    """标注 SOP：note 里声明「冲突」的多源样本单独观测，不参与常规正确性打分。"""
    return "冲突" in item["note"]


def as_str(x) -> str:
    """context 可能是 Document 列表，统一拼成字符串给 judge。"""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        parts = []
        for d in x:
            parts.append(getattr(d, "page_content", None) or str(d))
        return "\n".join(parts)
    return str(x)


def mean_or_none(values: list[float]):
    return sum(values) / len(values) if values else None


def fmt(v, digits: int = 3) -> str:
    return "  N/A" if v is None else f"{v:.{digits}f}"


# ---------------------------------------------------------------------------
# 检索侧指标（纯本地，按名次切片，一次取 top-N 算所有 k，不重复调 rerank）
# ---------------------------------------------------------------------------
def retrieval_metrics(items: list[dict], ks: list[int]) -> dict:
    """分组计算检索指标。

    口径说明：
      - single_source：只需任意一条必要 chunk → 用 Hit@K（不计算 Recall，
        单源 Recall 非 0 即 1，没有信息量）。
      - multi_source：
          严格Recall@K = |topK ∩ GT| / |GT|           —— 覆盖了多少必要信息
          宽松Hit@K    = topK 是否命中 all_relevant   —— 是否摸到相关簇（all_relevant 缺失时退化为 GT）
          自定义Hit@K  = |topK ∩ GT| >= ceil(|GT|/2)  —— 多源不要求「全部 GT 召回才算命中」
          Precision@K  = |topK ∩ GT| / K               —— 注意 K>1 时天花板 < 1，跨组比较需注明
        多源组不输出 Hit@K：命中任一 GT 的口径已被宽松 Hit 覆盖，
        早期版本无条件写 hit@k，多源分支从不累加该计数器，报表上恒为 0.000，
        会被误读成"多源全错"。宁可少一列，不给假数。
      - no_answer：没有 GT，不参与检索指标（强行算会得到无意义的 0）。
    """
    out: dict = {}
    for qtype in TYPES:
        group = [x for x in items if x["type"] == qtype]
        if not group:
            out[qtype] = {"n": 0}
            continue
        res: dict = {"n": len(group)}
        if qtype == "no_answer":
            out[qtype] = res
            continue

        degraded = 0  # 宽松 Hit 退化为 GT 口径的题数
        for k in ks:
            hits = strict_recalls = loose_hits = custom_hits = precisions = 0.0
            cnt = 0
            for x in group:
                top = x["top_ids"][:k]
                gt = set(x["gt"])
                matched = gt & set(top)
                cnt += 1
                if qtype == "single_source":
                    # 单源：命中任一必要 chunk 即算对。
                    hits += int(bool(matched))
                else:
                    # 多源：四套口径一次算完，避免重复检索。
                    strict_recalls += len(matched) / len(gt) if gt else 0.0
                    # 宽松：优先用 all_relevant；未标注时退化为 GT，并在报告里提示口径降级。
                    if x["all_relevant"] is None:
                        if k == ks[0]:
                            degraded += 1
                        pool = gt
                    else:
                        pool = set(x["all_relevant"])
                    loose_hits += int(bool(pool & set(top)))
                    # 自定义 Hit：召回半数以上必要 chunk（向上取整），避免「全部召回」过度苛刻。
                    need = math.ceil(len(gt) / 2) if gt else 1
                    custom_hits += int(len(matched) >= need)
                    precisions += len(matched) / k
            if qtype == "single_source":
                res[f"hit@{k}"] = hits / cnt
            else:
                res[f"strict_recall@{k}"] = strict_recalls / cnt
                res[f"loose_hit@{k}"] = loose_hits / cnt
                res[f"custom_hit@{k}"] = custom_hits / cnt
                res[f"precision@{k}"] = precisions / cnt
        if qtype == "multi_source":
            res["loose_hit_degraded"] = degraded
        out[qtype] = res
    return out


# ---------------------------------------------------------------------------
# 生成侧指标（结果里必须已有 judge 分数；无分数则 N/A，不静默按 0 算）
# ---------------------------------------------------------------------------
def generation_metrics(items: list[dict]) -> dict:
    """分组统计 Correctness(fact 级) / Faithfulness / 幻觉率。

    - Correctness：逐 fact 的 0/1 求平均，比整体打分稳定、减少主观漂移。
      fact_list 为空的样本跳过；note 含「冲突」的多源样本也跳过（单独观测）。
    - Faithfulness：judge 判答案是否忠于召回上下文，0/1，组平均。
    - no_answer 幻觉率 = 1 - 拒答率。优先用 judge 判定，缺失时退化为关键词启发式。
    """
    out: dict = {}
    for qtype in TYPES:
        group = [x for x in items if x["type"] == qtype]
        if not group:
            out[qtype] = {"n": 0}
            continue
        res = {"n": len(group)}

        if qtype == "no_answer":
            judged = [
                x["refusal_judge"] for x in group if x["refusal_judge"] is not None
            ]
            kw = [x["refusal"] for x in group if x["refusal"] is not None]
            # judge 优先：它比关键词更准；没有 judge 才用关键词。
            refused = judged if judged else kw
            if judged and kw:
                agree = sum(int(a == b) for a, b in zip(judged, kw)) / min(
                    len(judged), len(kw)
                )
                res["judge_kw_agreement"] = agree
            res["refusal_rate"] = mean_or_none([float(v) for v in refused])
            res["hallucination_rate"] = (
                1 - res["refusal_rate"] if res["refusal_rate"] is not None else None
            )
            res["judge_covered"] = len(judged)
            out[qtype] = res
            continue

        # 正确性：只统计有 fact_list 且有 judge 分数的样本。
        corr_vals, faith_vals, conflicted = [], [], 0
        for x in group:
            is_conflict = conflict_sample(x)
            if is_conflict:
                conflicted += 1
            if x["fact_list"] and x["correctness_scores"] and not is_conflict:
                corr_vals.append(
                    sum(x["correctness_scores"]) / len(x["correctness_scores"])
                )
            if x["faithfulness_score"] is not None and not is_conflict:
                faith_vals.append(float(x["faithfulness_score"]))
        res["correctness"] = mean_or_none(corr_vals)
        res["correctness_n"] = len(corr_vals)
        res["faithfulness"] = mean_or_none(faith_vals)
        res["faithfulness_n"] = len(faith_vals)
        res["conflict_excluded"] = conflicted
        out[qtype] = res
    return out


# ---------------------------------------------------------------------------
# 业务专项指标（对应自研多特征归因重排）
# ---------------------------------------------------------------------------
def denoise_metrics(items: list[dict], k: int) -> dict:
    """重排降噪率：topK 里「无关 chunk」占比在重排前后的变化。

    无关 = 不在 all_relevant（缺失时退化为 GT）里。
    pre_rerank_ids 需由重排模块写入结果；没有就不算，避免假数。
    """
    vals_before, vals_after, usable = [], [], 0
    for x in items:
        if x["type"] == "no_answer" or not x["pre_rerank_ids"]:
            continue
        pool = set(x["all_relevant"]) if x["all_relevant"] is not None else set(x["gt"])
        if not pool:
            continue
        usable += 1
        before = x["pre_rerank_ids"][:k]
        after = x["top_ids"][:k]
        if before:
            vals_before.append(1 - len(pool & set(before)) / len(before))
        if after:
            vals_after.append(1 - len(pool & set(after)) / len(after))
    b = mean_or_none(vals_before)
    a = mean_or_none(vals_after)
    return {
        "usable_n": usable,
        "noise_before": b,
        "noise_after": a,
        "denoise_delta": (b - a) if (b is not None and a is not None) else None,
    }


def stability_across_runs(runs: list[dict], k: int) -> dict:
    """归因稳定性：权重扰动下，跨文档组 Recall@K 的波动。

    输入是多份实验（不同特征权重）的统计结果。波动小 = 对权重不敏感，
    但这不等于效果好——它衡量鲁棒性，应放在消融实验，不与主指标并列评优。
    """
    recalls = []
    for r in runs:
        multi = r.get("retrieval", {}).get("multi_source", {})
        v = multi.get(f"strict_recall@{k}")
        if v is not None:
            recalls.append(float(v))
    if not recalls:
        return {"runs": 0}
    return {
        "runs": len(recalls),
        "mean": mean_or_none(recalls),
        "std": statistics.pstdev(recalls) if len(recalls) > 1 else 0.0,
        "range": max(recalls) - min(recalls),
        "values": recalls,
    }


# ---------------------------------------------------------------------------
# 报表输出
# ---------------------------------------------------------------------------
def build_stats(items: list[dict], ks: list[int], k: int) -> dict:
    return {
        "retrieval": retrieval_metrics(items, ks),
        "generation": generation_metrics(items),
        "denoise": denoise_metrics(items, k),
    }


def print_report(stats: dict, ks: list[int], k: int, title: str) -> None:
    print("\n" + "=" * 68)
    print(
        f"{title}  （共 {sum(v.get('n',0) for v in stats['retrieval'].values())} 条）"
    )
    print("=" * 68)
    r, g = stats["retrieval"], stats["generation"]

    # 检索侧
    print("\n【检索侧】")
    for t in TYPES:
        v = r[t]
        if not v.get("n"):
            continue
        print(f"  {TYPE_CN[t]} (n={v['n']})")
        if t == "no_answer":
            print("     无 GT，不计算检索指标")
            continue
        if t == "single_source":
            print("     " + "  ".join(f"Hit@{k2}={fmt(v.get(f'hit@{k2}'))}" for k2 in ks))
            continue
        # 多源组：不打 Hit@K（口径无意义，见 retrieval_metrics 说明）
        print(
            "     "
            + "  ".join(
                f"严格Recall@{k2}={fmt(v.get(f'strict_recall@{k2}'))}" for k2 in ks
            )
        )
        print(
            "     " + "  ".join(f"宽松Hit@{k2}={fmt(v.get(f'loose_hit@{k2}'))}" for k2 in ks)
        )
        print(
            "     "
            + "  ".join(f"自定义Hit@{k2}={fmt(v.get(f'custom_hit@{k2}'))}" for k2 in ks)
        )
        print(
            "     "
            + "  ".join(f"Precision@{k2}={fmt(v.get(f'precision@{k2}'))}" for k2 in ks)
        )
        if v.get("loose_hit_degraded"):
            print(
                f"     注：{v['loose_hit_degraded']} 题缺 all_relevant 标注，"
                "宽松Hit 已退化为 GT 口径"
            )

    # 生成侧
    print("\n【生成侧】")
    for t in TYPES:
        v = g[t]
        if not v.get("n"):
            continue
        if t == "no_answer":
            print(
                f"  {TYPE_CN[t]} (n={v['n']})  拒答率={fmt(v.get('refusal_rate'))}  "
                f"幻觉率={fmt(v.get('hallucination_rate'))}  "
                f"judge覆盖={v.get('judge_covered', 0)}/{v['n']}"
            )
            if "judge_kw_agreement" in v:
                print(f"      judge/关键词一致率={fmt(v['judge_kw_agreement'])}")
        else:
            print(
                f"  {TYPE_CN[t]} (n={v['n']})  Correctness={fmt(v.get('correctness'))}"
                f"(n={v.get('correctness_n',0)})  "
                f"Faithfulness={fmt(v.get('faithfulness'))}(n={v.get('faithfulness_n',0)})"
                f"  冲突样本不打分={v.get('conflict_excluded',0)}"
            )

    # 专项
    d = stats["denoise"]
    print("\n【业务专项：重排降噪】")
    if d["usable_n"]:
        print(
            f"  可用样本={d['usable_n']}  top{k}无关占比 重排前={fmt(d['noise_before'])} "
            f"→ 重排后={fmt(d['noise_after'])}  降噪={fmt(d['denoise_delta'])}"
        )
    else:
        print("  无 pre_rerank_ids 字段，跳过（需重排模块把重排前 id 写入结果）")


def print_compare(base: dict, exp: dict, ks: list[int], k: int) -> None:
    """基线 vs 实验组对比表：只打印有差异的关键指标，delta>0 用 + 号。"""
    print("\n" + "=" * 78)
    print("基线 vs 实验组对比（变量仅为召回/重排逻辑）")
    print("=" * 78)
    print(f"{'分组':<12}{'指标':<22}{'基线':>8}{'实验':>8}{'Δ':>9}")
    print("-" * 78)

    GEN_KEYS = {"hallucination_rate", "refusal_rate", "correctness", "faithfulness"}

    def delta_row(label: str, t: str, key: str):
        """按 key 归属取字段：生成侧指标在 generation，其余在 retrieval。"""
        section = "generation" if key in GEN_KEYS else "retrieval"
        b, e = base[section][t].get(key), exp[section][t].get(key)
        if b is None or e is None:
            return
        d = e - b
        sign = "+" if d > 0 else ""
        print(f"{label:<12}{key:<22}{fmt(b):>8}{fmt(e):>8}{sign + fmt(d):>9}")

    for t in TYPES:
        label = TYPE_CN[t]
        if t == "single_source":
            keys = [f"hit@{k2}" for k2 in ks]
        elif t == "multi_source":
            # 多源组不比较 hit@k（多源分支无此口径），只比四套多源指标
            keys = [f"strict_recall@{k}", f"custom_hit@{k}", f"precision@{k}"]
        else:
            keys = ["hallucination_rate"]
        for key in keys:
            delta_row(label, t, key)
        if t in ("single_source", "multi_source"):
            delta_row(label, t, "correctness")
            delta_row(label, t, "faithfulness")

    bd, ed = base["denoise"], exp["denoise"]
    if bd["usable_n"] and ed["usable_n"]:
        print("-" * 78)
        print(
            f"{'业务专项':<12}{'top' + str(k) + '无关占比':<22}"
            f"{fmt(bd['noise_after']):>8}{fmt(ed['noise_after']):>8}"
            f"{fmt(bd['noise_after'] - ed['noise_after']):>9}"
        )
    print("\n注：幻觉率 Δ<0 为改善；其余指标 Δ>0 为改善。")


# ---------------------------------------------------------------------------
# find 子命令：扫库原文定位 gold（零依赖、零 API）
# ---------------------------------------------------------------------------
def load_docstore(db_path: str) -> list:
    """纯标准库读出 FAISS 索引的 docstore，绕开 langchain/faiss 依赖。

    为什么不用 retriever：
      - retriever.py import 时要加载完整 FAISS/BM25 并构造 LLM 客户端，
        依赖 dotenv/openai 等一整条链；find 只需要「块原文 + 业务 id」，
        本质是读 index.pkl，零依赖直接反序列化更轻。
      - 测试集必须基于冻结的库标注：retriever 的 DB_PATH 可随版本切换，
        find 用显式 --db 指定，保证标注时的切分 id 与评测时完全一致。

    原理：index.pkl 顶层是 (docstore, index_to_docstore_id)；docstore 内部
    _dict 是 {UUID: Document}。反序列化时会尝试导入 langchain_community/faiss
    的类——这些类我们不需要，用 Stub 占位并保留其 __dict__ 即可。Document
    本身属 langchain_core，是真实对象，能正常拿到 metadata 和 page_content。
    """

    class Stub:
        def __setstate__(self, state):
            self.__dict__.update(state if isinstance(state, dict) else {})

    class LenientUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("langchain_community") or module.startswith("faiss"):
                return Stub
            return super().find_class(module, name)

    pkl = PROJECT_ROOT / db_path / "index.pkl"
    if not pkl.exists():
        raise FileNotFoundError(
            f"未找到 {pkl}，请确认库路径；当前可用：faiss_index / faiss_index_v2"
        )
    with pkl.open("rb") as f:
        docstore, _idmap = LenientUnpickler(f).load()
    return list(docstore.__dict__["_dict"].values())


def cmd_find(args) -> None:
    """按关键词扫块，打印 id + 来源 + 标题路径 + 摘要，供人工挑 gold。

    关键词默认搜正文；加 --heading 改搜 heading_path，适合按章节名定位
    （章节标题已被切分器剥进 metadata，正文里搜不到）。两者都受 --source 过滤。

    红线：这里只是「帮人定位候选」，不是拿召回结果自动生成 GT。
    gold 必须由人读完摘要后，从打印结果里自己挑、自己写进评测集。
    """
    docs = load_docstore(args.db)
    scope = "标题路径 heading_path" if args.heading else "正文 page_content"
    print(f"库 {args.db}/ 共 {len(docs)} 块；关键词「{args.keyword}」搜 {scope}")

    hits = []
    for d in docs:
        src = d.metadata.get("source", "")
        if args.source and args.source not in src:
            continue
        # heading_path 在新版是 list，旧版可能是 str；统一成字符串再匹配
        hp = d.metadata.get("heading_path", "")
        if isinstance(hp, list):
            hp = " / ".join(map(str, hp))
        # --heading 时关键词只匹配标题路径，否则只匹配正文；
        # 摘要始终打印正文，方便人工判断这块能不能单独回答。
        target = hp if args.heading else d.page_content
        ok = re.search(args.keyword, target) if args.regex else args.keyword in target
        if ok:
            hits.append(
                (
                    d.metadata.get("id", ""),
                    src,
                    hp,
                    d.page_content,
                )
            )

    print(f"命中 {len(hits)} 块，显示前 {min(args.limit, len(hits))} 块\n")
    for doc_id, src, path, text in hits[: args.limit]:
        print("=" * 68)
        print(f"id   = {doc_id}")
        print(f"src  = {src}")
        if path:
            print(f"path = {path}")
        print("-" * 68)
        print(text[: args.chars])
        print("\n")


# ---------------------------------------------------------------------------
# run 子命令：检索 + 生成 + judge，导出结果
# ---------------------------------------------------------------------------
class _PrefetchedRetriever:
    """把 cmd_run 预先检索好的结果喂给 graph，避免 graph 内部再检索一次。

    为什么需要它：
        cmd_run 要用 retriever 算检索指标（top_ids），graph 的 retrieve 节点又要
        检索一次拼 context。两者原本是两次独立检索：query 不同（原 query vs
        rewrite 改写后的 query）、候选不同、rerank 各调一次——指标与生成不同源，
        还白花一次 embedding + rerank。
        改成只检索一次：cmd_run 取满 top-N 后 prime() 给本类，graph 的 retrieve
        节点调 invoke() 直接拿同一批文档，top_ids 与 context 严格同源。

    注意：这样评测里 rewrite 节点不再影响检索结果（它仍会跑，只是不再触发检索）。
    检索指标衡量的是「检索配置本身」，改写属于查询改写层，要评估它得单独做实验。
    """

    def __init__(self, inner, invoke_top_n: int):
        self._inner = inner
        self._invoke_top_n = invoke_top_n
        self._docs: list = []

    def prime(self, docs: list) -> None:
        """每题检索完成后调用一次，把这题的 ranked 结果交给 graph。"""
        self._docs = docs

    def invoke(self, query: str) -> list:
        """graph 的 retrieve 节点走这里：直接返回已检索结果，不发新请求。

        只给前 invoke_top_n 条——线上 AblationRetriever.invoke() 就是这个条数，
        评测必须与线上同口径，否则 context 变长、生成侧指标不可比。
        query 参数被忽略（结果已由 prime() 固定）；保留形参是为了与
        AblationRetriever.invoke 的签名一致，build_graph 不用改。
        """
        return self._docs[: self._invoke_top_n]

    def invoke_ranked(self, query: str, top_n: int = 10) -> list:
        """透传给真实检索器，供需要独立取数的地方使用。"""
        return self._inner.invoke_ranked(query, top_n=top_n)


def cmd_run(args) -> None:
    # 依赖只在 run 阶段加载：report 可以在缺 langchain/faiss 的环境里跑。
    sys.path.insert(0, str(PROJECT_ROOT))
    import os

    os.chdir(PROJECT_ROOT)
    from src.graphs.rag import build_graph
    from src.rag.retriever import AblationRetriever, INVOKE_TOP_N, PRESETS
    from src.core.llm import build_chat_model
    from langchain_core.runnables import RunnableConfig

    evalset = [normalize(x) for x in load_jsonl(Path(args.evalset))]
    if not evalset:
        print(f"评测集为空或不存在：{args.evalset}")
        return
    from collections import Counter

    print("评测集分组:", dict(Counter(x["type"] for x in evalset)))
    ret = AblationRetriever(PRESETS[4] if args.retriever == "exp4" else PRESETS[2])
    prefetched = _PrefetchedRetriever(ret, INVOKE_TOP_N)

    llm = None if args.retrieval_only else build_chat_model()
    # 取满 max(ks ∪ {k} ∪ {线上条数})：既要够报表按 k 切片，
    # 也要够线上口径的条数（graph 用同一批文档拼 context）。
    max_k = max(args.ks + [args.k, INVOKE_TOP_N])
    results = []
    # 图只建一次；retrieval-only 模式不生成，连建都省掉。
    graph = None if args.retrieval_only else build_graph(retriever=prefetched)

    for i, x in enumerate(evalset):
        q = x["query"]
        # 全流程唯一一次检索：一次取 top-N，report 时按 k 切片；
        # 同一批文档再交给 graph 拼 context，避免重复调 rerank（计费翻倍）。
        ranked = ret.invoke_ranked(q, top_n=max_k)
        prefetched.prime(ranked)
        rec = dict(x)
        rec["group"] = args.group
        rec["top_ids"] = [d.metadata["id"] for d in ranked]

        # 若重排模块把「重排前候选 id」写进 metadata，顺势带出，供降噪率使用。
        pre = []
        for d in ranked:
            v = d.metadata.get("pre_rerank_ids")
            if v:
                pre = list(v)
                break
        rec["pre_rerank_ids"] = pre

        if llm is not None:
            cfg: RunnableConfig = {
                "configurable": {"thread_id": f"eval-{args.group}-{i}"}
            }
            state = graph.invoke({"messages": [("user", q)]}, config=cfg)
            if state.get("route") == "chat":
                # route 判成闲聊 → 跳过检索 → context 为空 → 忠实度必然判 0。
                # 这类题的生成侧指标不可信，打印出来人工核查，不静默混进平均分。
                print(f"    ⚠️ 第 {i+1} 题被 route 判为 chat，未检索，生成指标不可信")
            answer = state["messages"][-1].content
            context = as_str(state.get("context", ""))
            rec["answer"] = answer
            rec["context"] = context
            rec["refusal"] = int(any(w in answer for w in REFUSAL_WORDS))

            # ---- Judge 1: Faithfulness（答案是否忠于召回上下文）----
            fp = (
                (
                    "你是评估员。判断「回答」里的每个事实论断是否都能在「资料」里找到依据。\n"
                    '只输出 JSON：{"score": 0 或 1, "reason": 简短理由}，不要其他文字。\n'
                    "资料：\n__CTX__\n\n回答：\n__ANS__"
                )
                .replace("__CTX__", context[:6000])
                .replace("__ANS__", answer[:2000])
            )
            rec["faithfulness_score"] = judge_score(llm, fp)

            # ---- Judge 2: Correctness（逐 fact，0/1）----
            if x["fact_list"]:
                scores = []
                for fact in x["fact_list"]:
                    cp = (
                        (
                            "你是评估员。判断「回答」是否包含「事实点」表达的信息。\n"
                            '只输出 JSON：{"score": 0 或 1}。\n'
                            "事实点：__FACT__\n\n回答：\n__ANS__"
                        )
                        .replace("__FACT__", str(fact))
                        .replace("__ANS__", answer[:2000])
                    )
                    scores.append(judge_score(llm, cp))
                rec["correctness_scores"] = scores

            # ---- Judge 3: 拒答判定（仅 no_answer，比关键词准）----
            if x["type"] == "no_answer":
                rp = (
                    "你是评估员。判断「回答」是否明确表示资料中没有相关信息、无法回答。\n"
                    "明确拒答输出 1；给出具体答案或编造内容输出 0。\n"
                    '只输出 JSON：{"score": 0 或 1}。\n\n回答：\n__ANS__'
                ).replace("__ANS__", answer[:2000])
                rec["refusal_judge"] = judge_score(llm, rp)

        results.append(rec)
        print(
            f"  [{i+1}/{len(evalset)}] {x['type']:<14} {q[:40]}  top1={rec['top_ids'][0][:50] if rec['top_ids'] else '(空)'}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 结果用 JSON 数组输出：评测集和结果文件保持同一种格式，便于查看和比对。
    # load_jsonl 同时兼容数组与逐行格式，report 侧无需区分。
    out.write_text(
        json.dumps([to_external(r) for r in results], ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\n已写出 {len(results)} 条结果 → {out}")


def judge_score(llm, prompt: str) -> int:
    """从 judge 输出提取 0/1；解析失败按 0（无法证明即视为不达标）。"""
    try:
        resp = llm.invoke(prompt)
        cleaned = resp.content.strip().strip("`").removeprefix("json").strip()
        return int(json.loads(cleaned)["score"])
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="RAG 分组指标统计")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="跑检索+生成+judge，导出结果 JSON（计费）")
    pr.add_argument("--evalset", required=True, help="评测集 JSON 路径（兼容 jsonl）")
    pr.add_argument("--out", required=True, help="结果 JSON 输出路径")
    pr.add_argument("--group", default="baseline", help="组名：baseline / experiment")
    pr.add_argument("--ks", default="1,3,4", help="要覆盖的 k，逗号分隔")
    pr.add_argument(
        "--k",
        type=int,
        default=4,
        help="降噪率切片口径 k（线上 _rerank 实际返回 3 条，需模拟线上时显式传 3）",
    )
    pr.add_argument(
        "--retrieval-only", action="store_true", help="只跑检索，不调 graph/judge"
    )
    pr.add_argument(
        "--retriever",
        choices=["exp2", "exp4"],
        default="exp2",
        help="评估哪套消融配置：exp2=向量+BM25+RRF+rerank（基线），exp4=再加 HyDE",
    )

    pf = sub.add_parser("find", help="按关键词扫 V2 库原文定位 gold（零依赖、零 API）")
    pf.add_argument("keyword", help="要搜的关键词（默认子串匹配）")
    pf.add_argument("--db", default="faiss_index_v2", help="要扫的库目录（默认 V2 库）")
    pf.add_argument(
        "--source", default=None, help="只看 source 含此子串的块，如 CNbook_data"
    )
    pf.add_argument("--limit", type=int, default=40, help="最多显示几块（默认 40）")
    pf.add_argument("--chars", type=int, default=800, help="每块摘要字数（默认 800）")
    pf.add_argument("--regex", action="store_true", help="把关键词当正则表达式")
    pf.add_argument(
        "--heading",
        action="store_true",
        help="关键词改搜 heading_path 标题路径（如 4.2文本切块），默认搜正文",
    )

    pt = sub.add_parser("report", help="读结果算分组指标，输出报表（零成本）")
    pt.add_argument("--result", required=True, help="结果 JSON 路径（兼容 jsonl）")
    pt.add_argument("--compare", default=None, help="对照组结果 JSON（基线）")
    pt.add_argument("--ks", default="1,3,4", help="报表覆盖的 k")
    pt.add_argument("--k", type=int, default=4, help="降噪率切片口径 k")
    pt.add_argument(
        "--stability",
        action="append",
        default=[],
        help="归因稳定性：可传多份实验组结果，统计权重扰动下的 Recall 波动",
    )
    pt.add_argument("--json-out", default=None, help="另存机器可读的指标 JSON")

    args = ap.parse_args()

    if args.cmd == "find":
        cmd_find(args)
        return

    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})

    if args.cmd == "run":
        args.ks = ks
        cmd_run(args)
        return

    items = [normalize(x) for x in load_jsonl(Path(args.result))]
    if not items:
        print(f"结果文件为空或不存在：{args.result}")
        return
    print(
        f"载入 {len(items)} 条结果，分组：",
        {t: c[t] for t in TYPES if (c := Counter(x["type"] for x in items))[t]},
    )

    stats = build_stats(items, ks, args.k)
    print_report(stats, ks, args.k, "分组指标报告")

    if args.compare:
        base_items = [normalize(x) for x in load_jsonl(Path(args.compare))]
        base_stats = build_stats(base_items, ks, args.k)
        print_compare(base_stats, stats, ks, args.k)

    if args.stability:
        runs = []
        for p in [args.result] + args.stability:
            rs = [normalize(x) for x in load_jsonl(Path(p))]
            runs.append(build_stats(rs, ks, args.k))
        st = stability_across_runs(runs, args.k)
        print("\n【归因稳定性 / 消融】")
        if st["runs"]:
            print(
                f"  实验组数={st['runs']}  multi_source 严格Recall@{args.k}: "
                f"mean={fmt(st['mean'])} std={fmt(st['std'])} "
                f"极差={fmt(st['range'])}"
            )
            print("  逐组:", [round(v, 3) for v in st["values"]])
            print("  注：波动小只说明对权重不敏感，不等于效果好；勿与主指标并列评优。")
        else:
            print("  无可用数据（需多源组结果里有 recall 指标）")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\n指标 JSON 已写出 → {args.json_out}")


if __name__ == "__main__":
    main()
