"""批量跑检索消融（6 组）→ 每组一个结果 JSON → 逐组报告 + 与 base 对比。

设计：不调用 eval_generation.cmd_run（它要建 graph、要 judge，检索消融用不上），
只复用其中的 normalize / to_external / build_stats / print_report / print_compare，
从而做到"评测逻辑不改、retriever 可换"。

用法（项目根目录执行）：
    python -m test.run_ablation_retrieval
    python -m test.run_ablation_retrieval --ks 3,5,7,10 --k 5
    python -m test.run_ablation_retrieval --groups base exp2_rerank   # 只跑指定组
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test.eval_generation import (
    build_stats,
    load_jsonl,
    normalize,
    print_compare,
    print_report,
    to_external,
)
from src.rag.retriever import PRESETS, AblationRetriever


def parse_args():
    ap = argparse.ArgumentParser(description="检索模块消融实验")
    ap.add_argument("--evalset", default="test/eval_set_v2.json")
    ap.add_argument(
        "--outdir",
        default="test/result_ablation.json",
        help="结果目录（默认与已归档的六组结果同目录，重跑会覆盖同名文件）",
    )
    ap.add_argument("--ks", default="3,5,7,10", help="要覆盖的 k，逗号分隔")
    ap.add_argument("--k", type=int, default=5, help="线上口径 k")
    ap.add_argument(
        "--groups",
        nargs="*",
        default=None,
        help="只跑指定组名，空格分隔（如 --groups base exp2_rerank），默认全跑",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    ks = sorted({int(x) for x in args.ks.split(",") if x.strip()})
    max_k = max(ks + [args.k])

    evalset = [normalize(x) for x in load_jsonl(ROOT / args.evalset)]
    if not evalset:
        print(f"评测集为空或不存在：{args.evalset}")
        return
    print(f"评测集 {len(evalset)} 条；每组一次取 top-{max_k}，本地按 k 切片。\n")
    presets = [c for c in PRESETS if not args.groups or c.name in args.groups]
    outdir = ROOT / args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    stats_by_group: dict[str, dict] = {}
    results_by_groups: dict[str, list] = {}
    for cfg in presets:
        ret = AblationRetriever(cfg=cfg)
        results: list[dict] = []
        for i, x in enumerate(evalset):
            ranked = ret.invoke_ranked(x["query"], top_n=max_k)
            rec = dict(x)
            rec["group"] = cfg.name
            rec["top_ids"] = [d.metadata["id"] for d in ranked]
            # 把重排前名次带出来，report 的降噪率要用；无 rerank 组该项为空，自动不算。
            pre: list[str] = []
            for d in ranked:
                if d.metadata.get("pre_rerank_ids"):
                    pre = list(d.metadata["pre_rerank_ids"])
                    break
            rec["pre_rerank_ids"] = pre
            results.append(rec)
            print(f"  [{cfg.name}] {i+1}/{len(evalset)} {x['query'][:36]}")

        results_by_groups[cfg.name] = results
        out = outdir / f"{cfg.name}.json"
        out.write_text(
            json.dumps([to_external(r) for r in results], ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        stats = build_stats(results, ks, args.k)
        stats_by_group[cfg.name] = stats
        print(f"  → 结果已写出 {out}\n")

    # ---- 逐组报告 ----
    if not presets:
        print("无匹配组")
        return
    base_name = presets[0].name
    for name, stats in stats_by_group.items():
        print_report(stats, ks, args.k, f"消融组：{name}")

    # ---- 与 base 逐组对比（只列有 base 时）----
    if base_name in stats_by_group:
        for name, stats in stats_by_group.items():
            if name == base_name:
                continue
            print_compare(stats_by_group[base_name], stats, ks, args.k)


if __name__ == "__main__":
    main()
