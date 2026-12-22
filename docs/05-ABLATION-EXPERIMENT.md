# 检索模块消融实验方案（Base → HyDE）

> 用途：验证向量召回 / BM25 / RRF / rerank / MQE / HyDE 每个模块的边际收益。  
> 本文档只给方案与代码文本，**不改动任何现有 `.py` 源码**；代码需按文本新建"文件X / 文件Y"两处文件。
>
> **2026-12-22 状态：实验已完成。** 六组已按统一口径（`ks=3,5,7,10` / `k=5` / `mqe_n=3` /
> `fuse_k=15`）跑完，结果在 `test/result_ablation.json/`，数据表与逐模块结论见 `test/README.md` 第八章。
> 相对初版方案的变化：新增 exp5（全开对照组）；GT 已全部填实（第七节的坑 1 已解除）；
> 运行口径从 `ks=1,3,4` 升级为 `ks=3,5,7,10`。本文保留作设计依据。
> **文件落位变化**：文中的"文件X" `src/rag/ablation.py` 已改名为 `src/rag/retriever.py`
> 并与旧 HybridRetriever 合并（旧实现删除），成为唯一检索实现；"文件Y" `test/run_ablation_retrieval.py` 路径不变。

---

## 一、实验矩阵

| 组别   | 向量召回 | BM25 | RRF 融合 | rerank | MQE | HyDE |
| ---- | :--: | :--: | :----: | :----: | :-: | :--: |
| base |   ✓  |   —  |    —   |    —   |  —  |   —  |
| exp1 |   ✓  |   ✓  |    ✓   |    —   |  —  |   —  |
| exp2 |   ✓  |   ✓  |    ✓   |    ✓   |  —  |   —  |
| exp3 |   ✓  |   ✓  |    ✓   |    ✓   |  ✓  |   —  |
| exp4 |   ✓  |   ✓  |    ✓   |    ✓   |  —  |   ✓  |
| exp5 |   ✓  |   ✓  |    ✓   |    ✓   |  ✓  |   ✓  |

> **exp4 不含 MQE**（`AblationConfig("exp4_hyde", use_hyde=True)` 只在 exp2 基础上加 HyDE）。
> 早期方案里 exp4 是「MQE + HyDE」，实测后改成「exp2 + HyDE」——因为 MQE 的多源增益
> 被 HyDE 以一半成本覆盖并反超，MQE 应当关掉。exp5 才是真正的全开对照组。
>
> 补充（2026-12-21）：后补 exp5 全开对照（`exp5_mqe_hyde`），用于验证"模块叠满是增益还是互害"。
> 实测 exp5 最差（R@10 0.445，掉回 exp2 水平），多路召回互相稀释——这条反直觉结论是整个实验
> 最有说服力的发现之一。最终推荐 exp4 配置。

说明：RRF 只有多路召回时才需要（base 单路直接取 top-k），它随 BM25 一起打开，但仍保留独立开关 `use_rrf`，方便日后做"BM25 但不用 RRF"的对照。

> ⚠️ **第四节的代码文本是初版方案的历史快照**（`fuse_k=10` / `mqe_n=2` / `top_n=4` / 只有 5 组 PRESETS），
> 与现行 `src/rag/retriever.py` 不一致。现行实现以源码为准；本文保留只为说明设计思路。

---

## 二、现有模块可拆卸性检查

| 模块       | 现状                                                          | 可拆卸？ | 处理                                 |
| -------- | ----------------------------------------------------------- | :--: | ---------------------------------- |
| 向量召回     | `vector_retriever = db.as_retriever(k=10)`（retriever.py:29） |   ✓  | 复用，改成带 `k` 参数的函数                   |
| BM25     | `_bm25_topk(query, k)`（:56）独立函数                             |   ✓  | 复用逻辑                               |
| RRF      | `_rrf_fuse(lists, k=60)`（:69）纯函数                            |   ✓  | 直接复用逻辑                             |
| rerank   | `_rerank(query, docs, top_n)`（:86）独立函数                      |   ✓  | 复用，补 `pre_rerank_ids` 元数据          |
| **MQE**  | `_retrieve_multi`（:146）把向量+BM25+RRF+rerank **写死**在函数里       |   ✗  | **必须重写**：只抽出"查询改写"，召回交给统一编排        |
| **HyDE** | 不存在                                                         |   ✗  | **新建**：LLM 生成假想文档 → 向量化 → 作为额外一路召回 |
| 评测入口     | `cmd_run` 写死 `from src.rag.retriever import retriever`      |   ✗  | **新建独立 runner**，不碰 eval_generation.py |

结论：需要新建 2 个文件；其余 4 个模块把现有逻辑搬成"独立函数 + 独立参数"即可。

---

## 三、核心设计

**一个开关配置 + 一个编排函数 + 六个可拆卸模块**。每个开关只控制自己那一段，参数（每路 k、RRF 常数、MQE 改写数、HyDE 的 k）全部独立可调。

调用链：

```
query
 ├─[use_mqe]→ mqe_queries() 展开成多条改写      （只产出 query 列表，不碰召回）
 ├─ 每个 query 分别 → vec_recall(k)             （必选）
 │               └─[use_bm25]→ bm25_recall(k)
 ├─[use_hyde]→ hyde_document() → embed → 额外一路向量召回
 ├─[use_rrf]→ rrf_fuse(所有路)  → 取 fuse_k 条     （单路时跳过融合）
 └─[use_rerank]→ rerank(query, fused) → top_n      （不重排时直接截断）
```

---

## 四、代码文本（新建文件）


### 文件X：`src/rag/ablation.py`（核心模块）

```python
"""消融实验核心：六个可拆卸模块 + 开关配置 + 统一编排。

用法（在另一文件里）：
    from src.rag.ablation import PRESETS, AblationRetriever
    ret = AblationRetriever(PRESETS["exp2"])
    ranked = ret.invoke_ranked("ReAct的核心循环？", top_n=10)   # list[Document]

坑：
    1. 本模块用 faiss_index_v2（600/80 切分库），线上 retriever.py 也已切到本库，两者同源。
       评测必须固定同一个库，否则跨组对比无意义。
    2. import 时会加载 FAISS 全库并构建 BM25 索引，耗时几秒，但只发生一次。
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections import defaultdict
from dataclasses import dataclass

import jieba
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr
from rank_bm25 import BM25Okapi

load_dotenv()

# 固定用 V2 库；所有实验组共用，保证可比性。
DB_PATH = "faiss_index_v2"

# ---- 全局资源：加载一次，逐组复用 ----
# check_embedding_ctx_length=False 必须与 ingest.build_embeddings 完全一致，否则向量对不上。
embeddings = OpenAIEmbeddings(
    model=os.environ["EMBED_MODEL_ID"],
    api_key=SecretStr(os.environ["EMBED_API_KEY"]),
    base_url=os.environ["EMBED_BASE_URL"],
    check_embedding_ctx_length=False,
)
db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)


def _tokenize(text: str) -> list[str]:
    """BM25 分词：jieba 精确模式 + 小写，过滤空白 token。
    jieba.cut 返回生成器，BM25Okapi 只接受 list[str]，必须转 list。
    """
    return [t for t in jieba.cut(text.lower(), cut_all=False) if t.strip()]


# 从 docstore 取全部文档，构建 BM25 索引（key 是 UUID，业务 id 在 metadata['id']）。
_all_docs = list(db.docstore._dict.values())
_corpus: list[list[str]] = []
_doc_pos: list[int] = []
for _i, _d in enumerate(_all_docs):
    _tokens = _tokenize(_d.page_content)
    if _tokens:                      # 空文档会让 BM25Okapi 崩，必须过滤
        _corpus.append(_tokens)
        _doc_pos.append(_i)
bm25 = BM25Okapi(_corpus)

# LLM 只给 MQE / HyDE 用；base/exp1/exp2 全程不调用它，零 LLM 成本。
llm = ChatOpenAI(
    model=os.environ["LLM_MODEL_ID"],
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)


# ==================== 六个可拆卸模块 ====================

def vec_recall(query: str, k: int = 10) -> list[Document]:
    """模块1 向量召回：查询串 → top-k 文档。base 组只跑这一段。
    k 独立参数；改它只影响这一路，不影响 BM25 / HyDE。
    """
    return db.similarity_search(query, k=k)


def bm25_recall(query: str, k: int = 10) -> list[Document]:
    """模块2 BM25 召回：纯本地关键词匹配，不调 API。
    分数为 0 表示词项完全没命中，过滤掉，避免拿无关块凑数。
    """
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [_all_docs[_doc_pos[i]] for i in top if scores[i] > 0]


def rrf_fuse(lists: list[list[Document]], rrf_k: int = 60) -> list[Document]:
    """模块3 RRF 融合：只看排名不看分数，量纲无关，按 1/(k+名次) 累加。
    用 metadata['id'] 去重，同一块被多路召回只算一次。
    rrf_k=60 是经验值，可独立调（常见 40~60）。
    """
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Document] = {}
    for docs in lists:
        for rank, d in enumerate(docs, 1):
            did = d.metadata["id"]
            by_id[did] = d
            scores[did] += 1.0 / (rrf_k + rank)
    return [by_id[did] for did in sorted(scores, key=lambda x: -scores[x])]


def rerank(query: str, docs: list[Document], top_n: int = 4) -> list[Document]:
    """模块4 rerank 精排：query+doc 逐层 attention 交互，比向量相似度准。
    用原 query 精排（不用改写句），否则会把结果带偏。
    调用失败时降级为 fused[:top_n]，保证实验不中断。
    """
    if not docs:
        return []
    url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    body = {
        "model": os.environ.get("RERANK_MODEL_ID", "qwen3-rerank"),
        "input": {"query": query, "documents": [d.page_content for d in docs]},
        "parameters": {"top_n": min(top_n, len(docs)), "return_documents": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {os.environ['EMBED_API_KEY']}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    results = result["output"]["results"]                 # 已按相关性降序
    pre_ids = [d.metadata["id"] for d in docs]            # 重排前的名次，供降噪率计算
    ranked: list[Document] = []
    for r in results:
        idx = r["index"]
        if 0 <= idx < len(docs):
            d = docs[idx]
            # 关键：metadata 是 docstore 里的共享字典，直接写会污染全局文档、串组。
            # 必须复制一份新 Document 再挂 pre_rerank_ids。
            ranked.append(
                Document(
                    page_content=d.page_content,
                    metadata={**d.metadata, "pre_rerank_ids": pre_ids},
                )
            )
    return ranked


def mqe_queries(query: str, n: int = 2) -> list[str]:
    """模块5 MQE 查询扩展：只产出 query 列表，不碰召回（这是与原 _retrieve_multi 的关键区别）。
    第 0 个永远是原查询——改写全废时也不劣于基线。
    失败降级为只用原查询。
    """
    prompt = (
        "你是检索查询扩展助手。把用户问题改写成语义等价的多种问法，"
        "用于检索同一个知识点。要求：中文、简短、每行一个、只输出改写后的问题、"
        f"不要编号不要解释。原始问题：{query}\n请给出{n}个改写："
    )
    try:
        resp = llm.invoke(prompt)
        extra = [l.strip("- \t。.") for l in str(resp.content).splitlines() if l.strip()][:n]
    except Exception as e:
        print(f"[MQE 降级] {type(e).__name__}: {e}")
        extra = []
    return [query] + extra


def hyde_recall(query: str, k: int = 10) -> list[Document]:
    """模块6 HyDE：让 LLM 先写一段"假想答案文档"，把它向量化后去检索。
    直觉：答案与答案在向量空间里比"问题与答案"更近，能召回问题措辞命不中的块。
    注意：假想文档本身不进 context，只用它当检索向量；失败时返回空列表（自动跳过这一路）。
    """
    prompt = (
        "请针对下面的问题，写一段假设性的答案文档，模拟技术博客里的表述，"
        "包含可能出现的关键术语。只输出这段文档，不要解释、不要说'我不知道'。\n"
        f"问题：{query}"
    )
    try:
        hypo = str(llm.invoke(prompt).content).strip()
        vec = embeddings.embed_query(hypo)                # 假想文档 → 向量
        return db.similarity_search_by_vector(vec, k=k)
    except Exception as e:
        print(f"[HyDE 降级] {type(e).__name__}: {e}")
        return []


# ==================== 开关配置 ====================

@dataclass
class AblationConfig:
    """一个实验组的全部开关与参数。字段互相独立，改一个不影响其他组。"""
    name: str
    use_bm25: bool = False
    use_rrf: bool = False
    use_rerank: bool = False
    use_mqe: bool = False
    use_hyde: bool = False
    # 参数独立：每路召回数、融合常数、改写数、最终条数
    vec_k: int = 10
    bm25_k: int = 10
    hyde_k: int = 10
    fuse_k: int = 10
    rrf_k: int = 60
    mqe_n: int = 2
    top_n: int = 4


# 严格对应实验矩阵：每组只比上一组多开一个开关。
PRESETS: list[AblationConfig] = [
    AblationConfig("base"),
    AblationConfig("exp1_bm25",   use_bm25=True, use_rrf=True),
    AblationConfig("exp2_rerank", use_bm25=True, use_rrf=True, use_rerank=True),
    AblationConfig("exp3_mqe",    use_bm25=True, use_rrf=True, use_rerank=True, use_mqe=True),
    AblationConfig("exp4_hyde",   use_bm25=True, use_rrf=True, use_rerank=True,
                   use_mqe=True, use_hyde=True),
]


# ==================== 统一编排 ====================

def retrieve(query: str, cfg: AblationConfig, top_n: int | None = None) -> list[Document]:
    """按 cfg 的开关组装流水线。top_n 可运行时覆盖（评测要一次取满 k 再本地切片）。
    最小示例：
        cfg = AblationConfig("demo", use_bm25=True, use_rerank=True)
        docs = retrieve("校准策略有哪些？", cfg, top_n=10)
        print([d.metadata["id"] for d in docs])
    """
    final_n = cfg.top_n if top_n is None else top_n

    # 1) MQE：只展开查询，不召回。关闭时就是 [原查询]。
    queries = mqe_queries(query, cfg.mqe_n) if cfg.use_mqe else [query]

    # 2) 逐查询召回：向量必选，BM25 可选。
    lists: list[list[Document]] = []
    for q in queries:
        lists.append(vec_recall(q, cfg.vec_k))
        if cfg.use_bm25:
            lists.append(bm25_recall(q, cfg.bm25_k))

    # 3) HyDE：假想文档作为额外一路。
    if cfg.use_hyde:
        lists.append(hyde_recall(query, cfg.hyde_k))

    # 4) 融合。单路直接取，不浪费一次 RRF；多路按开关决定融合方式。
    if len(lists) == 1:
        fused = lists[0]
    elif cfg.use_rrf:
        fused = rrf_fuse(lists, cfg.rrf_k)
    else:
        seen: dict[str, Document] = {}
        for docs in lists:
            for d in docs:
                seen.setdefault(d.metadata["id"], d)
        fused = list(seen.values())
    fused = fused[:cfg.fuse_k]

    # 5) rerank 可选；关闭时直接截断，零额外成本。
    if cfg.use_rerank:
        try:
            return rerank(query, fused, top_n=final_n)
        except Exception as e:
            print(f"[rerank 降级] {type(e).__name__}: {e} → 回退融合 top-{final_n}")
    return fused[:final_n]


class AblationRetriever:
    """与现有 HybridRetriever 同接口，便于日后直接替换进 graph。
    invoke_ranked 一次取满 top_n，评测侧按 k 切片，避免每组重复调 rerank。
    """
    vectorstore = db                      # 兼容 t01 --find 的 .vectorstore.docstore 用法

    def __init__(self, cfg: AblationConfig):
        self.cfg = cfg

    def invoke(self, query: str) -> list[Document]:
        return retrieve(query, self.cfg)

    def invoke_ranked(self, query: str, top_n: int = 10) -> list[Document]:
        return retrieve(query, self.cfg, top_n=top_n)


if __name__ == "__main__":
    # 冒烟测试：只打印 id，不调 LLM（base 组零成本）。
    ret = AblationRetriever(PRESETS[0])
    print([d.metadata["id"] for d in ret.invoke("校准策略")][:4])
```

### 文件Y：`test/run_ablation_retrieval.py`（独立 runner）

```python
"""批量跑 5 组消融 → 每组一个结果 JSON → 逐组报告 + 与 base 对比。

设计：不调用 eval_generation.cmd_run（它把 retriever 和 graph 写死了），
只复用其中的 normalize / to_external / build_stats / print_report / print_compare，
从而做到"评测逻辑不改、retriever 可换"。

用法（项目根目录执行）：
    python -m test.run_ablation_retrieval
    python -m test.run_ablation_retrieval --ks 1,3,4 --k 4
    python -m test.run_ablation_retrieval --groups base exp2_rerank      # 只跑指定组
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 只导入纯函数；eval_generation 的 import 阶段不加载 langchain/faiss，安全。
from test.eval_generation import (
    build_stats,
    load_jsonl,
    normalize,
    print_compare,
    print_report,
    to_external,
)
from src.rag.ablation import PRESETS, AblationRetriever


def parse_args():
    ap = argparse.ArgumentParser(description="检索模块消融实验")
    ap.add_argument("--evalset", default="test/eval_set_v2.json")
    ap.add_argument("--outdir", default="test/ablation")
    ap.add_argument("--ks", default="1,3,4", help="要覆盖的 k，逗号分隔")
    ap.add_argument("--k", type=int, default=4, help="线上口径 k")
    ap.add_argument("--groups", nargs="*", default=None, help="只跑指定组名，默认全跑")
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
    results_by_group: dict[str, list] = {}

    for cfg in presets:
        ret = AblationRetriever(cfg)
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

        results_by_group[cfg.name] = results
        out = outdir / f"{cfg.name}.json"
        # 用 to_external 写出，字段与评测集一致，report 能直接读。
        out.write_text(
            json.dumps([to_external(r) for r in results], ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        stats = build_stats(results, ks, args.k)
        stats_by_group[cfg.name] = stats
        print(f"  → 结果已写出 {out}\n")

    # ---- 逐组报告 ----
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
```



---

## 五、运行命令（项目根目录执行）

```bash
# 1) 确认 V2 库与依赖就绪
pip install -r requirements.txt

# 2) 冒烟：base 组零 LLM 成本，先确认库能加载
python -c "from src.rag.retriever import PRESETS, AblationRetriever; print(AblationRetriever(PRESETS[0]).invoke('校准')[:1])"

# 3) 跑全量 6 组（结果写入 test/result_ablation.json/base.json ... exp5_mqe_hyde.json）
python -m test.run_ablation_retrieval --ks 3,5,7,10 --k 5

# 4) 也可单跑 / 补跑某组（组名空格分隔）
python -m test.run_ablation_retrieval --groups base exp2_rerank

# 5) 用既有 report 单独看某组、或做 A/B 对比（复用同一套口径，零成本）
python -m test.eval_generation report --result test/result_ablation.json/exp2_rerank.json --ks 3,5,7,10 --k 5
python -m test.eval_generation report --result test/result_ablation.json/exp2_rerank.json \
    --compare test/result_ablation.json/base.json --ks 3,5,7,10 --k 5
```

---

## 六、指标口径与判读

- **主指标**：`single_source` 看 Hit@K；`cross` 看 strict_recall@K（覆盖多少必要块）、loose_hit@K、custom_hit@K、precision@K（多源组不输出 Hit@K）；`no_answer` 不参与检索指标。
- **降噪率**：`denoise_delta = 重排前无关块占比 − 重排后无关块占比`，只有带 rerank 且写出 `pre_rerank_ids` 的组才有值 → 正好验证 exp2 相对 exp1 的"精排有没有用"。
- **判读顺序**：exp1−base = BM25 收益；exp2−exp1 = rerank 收益；exp3−exp2 = MQE 收益；exp4−exp2 = HyDE 收益（exp4 不含 MQE，不能与 exp3 相减）；exp5−exp4 = 全开的代价。**若某步 delta ≤ 0，该模块在本数据集上无正收益，不要硬写进简历。**
- **成本**：base/exp1 零 LLM；exp2 只调 rerank；exp3/exp4/exp5 逐条多调 LLM（MQE 1 次 + HyDE 1 次），61 题约百余次调用，注意额度。

---

## 七、5 个必须注意的坑

1. **~~GT 未填会毁掉指标~~（✅ 已解除）**：61 题 GT（含 15 条新增 cross 题）已全部填实并逐一验证 id 在库。此坑保留作提醒：以后新增题目必须先填 GT 再跑实验。
2. **库必须统一**：本方案固定 `faiss_index_v2`，线上 `retriever.py` 与 `inspect_chunks.py` 也都指向它。不要一组用 `faiss_index`、一组用 v2。
3. **metadata 共享污染**：`rerank()` 里必须 `Document(...)` 复制后再挂 `pre_rerank_ids`。直接改 `d.metadata[...]` 会污染 docstore，导致后一组结果串味。
4. **HyDE 是双刃剑**：假想文档可能引入噪声，且逐条多一次 LLM。它是否正收益必须看 exp4−exp3 的实际 delta，不要预设它一定更好。
5. **rerank 降级要记录**：网络/余额失败时代码会回退融合 top-k 并打印 `[rerank 降级]`。跑完检查日志，若有降级，该组结果不可信，需重跑。
