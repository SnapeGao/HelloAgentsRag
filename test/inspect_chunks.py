"""随机抽查 FAISS 向量库里的切块原文，检查切分效果。

用途：看 chunk_size=500 / overlap=50 切出来的块长什么样，
     有没有半句话、标题空壳、拆字空格等问题。

零成本原理：FAISS 的 docstore 里直接存着原始 Document 文本，
     只读 index.pkl 不碰向量、不调 embedding。加载时 embedding 传 None
     （我们不检索，只读文本）。

跑法（项目根目录执行）：
    python -m test.inspect_chunks                       # 随机抽 5 块
    python -m test.inspect_chunks -n 10 --seed 42       # 抽 10 块，固定种子可复现
    python -m test.inspect_chunks --source CNbook_data  # 只看电子书块
    python -m test.inspect_chunks --source docs         # 只看教程 md 块
    python -m test.inspect_chunks --id "第十章#61"       # 按 id 片段精确查某块
    python -m test.inspect_chunks --stats               # 只看字数分布统计
"""

import argparse
import random
import statistics

from langchain_community.vectorstores import FAISS

DB_PATH = "faiss_index"  # 与 retriever.py:18 一致


def load_chunks():
    """加载全部切块。传 None 作 embedding——只读 docstore，不做检索。"""
    db = FAISS.load_local(DB_PATH, None, allow_dangerous_deserialization=True)
    # docstore 的 key 是 UUID，业务 id 在 metadata['id']。
    # 这行取法和 retriever.py:44 完全一致，换这里等于看检索时同一批块。
    return list(db.docstore._dict.values())


def show(chunk, idx: int) -> None:
    """打印一块：抬头显示 id / source / 字数，正文原样输出。"""
    meta = chunk.metadata
    text = chunk.page_content
    print(f"\n{'=' * 70}")
    print(f"[{idx}] id={meta.get('id')}  source={meta.get('source')}  字数={len(text)}")
    print("-" * 70)
    print(text)


def main():
    ap = argparse.ArgumentParser(description="随机抽查切块原文")
    ap.add_argument("-n", "--num", type=int, default=5, help="随机抽几块（默认 5）")
    ap.add_argument("--seed", type=int, default=None, help="随机种子，固定后可复现")
    ap.add_argument("--source", default=None, help="只看 source 含此子串的块")
    ap.add_argument("--id", default=None, help="按 id 片段精确查块（含子串匹配）")
    ap.add_argument("--stats", action="store_true", help="打印字数分布统计")
    args = ap.parse_args()

    docs = load_chunks()

    # 模式 1：字数分布——判断 chunk_size 设置是否合理
    if args.stats:
        lens = sorted(len(d.page_content) for d in docs)
        print(f"总块数: {len(lens)}")
        print(f"min/中位/max: {lens[0]} / {statistics.median(lens):.0f} / {lens[-1]}")
        for p in (10, 20, 40, 50, 90, 99):
            print(f"  P{p}: {lens[int(len(lens) * p / 100)]}")
        return

    # 模式 2：按 id 精确查——评估时想看某条 gold answer 来自哪块，用这个
    if args.id:
        hit = [d for d in docs if args.id in d.metadata.get("id", "")]
        print(f"命中 {len(hit)} 块")
        for i, d in enumerate(hit[:20]):  # 最多 20 块，防刷屏
            show(d, i)
        return

    # 模式 3：随机抽样（默认）——source 过滤后可只看书块或教程块
    pool = docs
    if args.source:
        pool = [d for d in docs if args.source in d.metadata.get("source", "")]
    n = min(args.num, len(pool))
    print(f"库中共 {len(docs)} 块，候选 {len(pool)} 块，抽 {n} 块")
    sample = random.Random(args.seed).sample(pool, n)
    for i, d in enumerate(sample):
        show(d, i)


if __name__ == "__main__":
    main()
