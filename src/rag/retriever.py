"""
检索模块（前身 src/rag/ablation.py，2026-12-22 合并后成为唯一检索实现）：
六个可拆卸模块（向量召回 / BM25 / RRF / rerank / MQE / HyDE）+ 开关配置 + 统一编排。

线上出口：模块级 `retriever = AblationRetriever(PRESETS["exp2"] 序位)`，见文件尾部。
graphs/rag.py 与 tools/knowledge.py 从这里 import `retriever`；
评估侧（eval_generation / run_ablation_retrieval）用 AblationRetriever(PRESETS[...]) 按组取配置。
"""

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

DB_path = "faiss_index_v2"
embeddings = OpenAIEmbeddings(
    model=os.environ["EMBED_MODEL_ID"],
    api_key=SecretStr(os.environ["EMBED_API_KEY"]),
    base_url=os.environ["EMBED_BASE_URL"],
    check_embedding_ctx_length=False,
)
db = FAISS.load_local(
    DB_path, embeddings=embeddings, allow_dangerous_deserialization=True
)


def _tokenize(text: str) -> list[str]:
    """
    BM25 分词：jieba 精确模式 + 小写，过滤空白 token。
    jieba.cut 返回生成器，BM25Okapi 只接受 list[str]，必须转 list。
    """
    return [t for t in jieba.cut(text.lower(), cut_all=False) if t.strip()]


_all_docs = list(db.docstore._dict.values())
_corpus: list[list[str]] = []
_doc_pos: list[int] = []
for _i, _d in enumerate(_all_docs):
    _token = _tokenize(_d.page_content)
    if _token:  # 空文档会让 BM25Okapi 崩，必须过滤
        _corpus.append(_token)
        _doc_pos.append(_i)
bm25 = BM25Okapi(_corpus)

llm = ChatOpenAI(
    model=os.environ["LLM_MODEL_ID"],
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)


# ==================== 六个可拆卸模块 ====================


def vec_recall(query: str, k: int = 10) -> list[Document]:
    """
    模块1 向量召回：查询串 → top-k 文档
    base 组只跑这一段
    k 独立参数；改它只影响这一路，不影响 BM25 / HyDE。
    """
    return db.similarity_search(query=query, k=k)


def bm25_recall(query: str, k: int = 10) -> list[Document]:
    """
    模块2 BM25 召回：纯本地关键词匹配
    分数为 0 表示词项完全没命中，过滤掉，避免拿无关块凑数
    """
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [_all_docs[_doc_pos[i]] for i in top if scores[i] > 0]


def rrf_fuse(lists: list[list[Document]], rrf_k: int = 60) -> list[Document]:
    """
    模块3 RRF 融合：只看排名不看分数，量纲无关，按 1/(k+名次) 累加
    用 metadata['id'] 去重，同一块被多路召回只算一次
    rrf_k=60 是经验值，可独立调（常见 40~60）
    """
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Document] = {}
    for docs in lists:
        for rank, d in enumerate(docs, 1):
            did = d.metadata["id"]
            by_id[did] = d
            scores[did] += 1.0 / (rrf_k + rank)
    return [by_id[did] for did in sorted(scores, key=lambda x: -scores[x])]


def rerank(query: str, docs: list[Document], top_n: int = 5) -> list[Document]:
    """
    模块4 rerank 精排：query+doc 逐层 attention 交互，比向量相似度准。
    用原 query 精排（不用改写句），否则会把结果带偏。
    调用失败时降级为 fused[:top_n]，保证实验不中断。
    """
    if not docs:
        return []
    url = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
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
    results = result["output"]["results"]  # 已按相关性降序

    pre_ids = [d.metadata["id"] for d in docs]  # 重排前的名次，供降噪率计算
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
    """
    模块5 MQE 查询扩展：只产出 query 列表，不碰召回（这是与原 _retrieve_multi 的关键区别）。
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
        extra = [
            l.strip("- \t。.") for l in str(resp.content).splitlines() if l.strip()
        ][:n]
    except Exception as e:
        print(f"[MQE 降级] {type(e).__name__}: {e}")
        extra = []
    return [query] + extra


def hyde_recall(query: str, k: int = 10) -> list[Document]:
    """
    模块6 HyDE：让 LLM 先写一段"假想答案文档"，把它向量化后去检索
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
        # 假想文档 → 向量
        vec = embeddings.embed_query(hypo)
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

    # 向量召回条数：每一路向量检索（FAISS）取回的 top-k 数量
    # MQE 开启时，每一改写后的 query 都各取 vec_k 条
    vec_k: int = 10

    # 关键词召回条数：BM25 这一路取回的 top-k 数量
    # 与 vec_k 独立可调，通常设成一样
    bm25_k: int = 10

    # HyDE 召回条数：用 LLM 生成假设文档后，拿它做向量检索的取回数量
    # 只在 exp4 开启；和 vec_k 分开，是因为"假设文档检索"噪声大，可单独控制
    hyde_k: int = 10

    # RRF 融合常数：每路的贡献 = 1 / (rrf_k + 该路内的名次)
    # 名次越小贡献越大；60 是论文原值，越大则各名次差距越平缓
    rrf_k: int = 60

    # MQE 改写条数：LLM 把原 query 改写成 n 个不同角度的子查询
    # 实际召回路数 = 1（原 query）+ mqe_n；每多 1 就多一次 embedding 调用
    mqe_n: int = 3

    # 融合后保留条数：多路 RRF 融合出的大列表，只截前 fuse_k 条
    # 送进 rerank 的就是这 fuse_k 条 —— 必须 ≥ max(ks ∪ {k})
    fuse_k: int = 15

    # 重排后最终返回条数：rerank 对融合列表精排后，只返回 top_n 条
    # 这就是"系统最终给出的资料数"；base 组无 rerank 时它不生效
    top_n: int = 10


# 严格对应实验矩阵：每组只比上一组多开一个开关。
PRESETS: list[AblationConfig] = [
    AblationConfig("base"),
    AblationConfig("exp1_bm25", use_bm25=True, use_rrf=True),
    AblationConfig("exp2_rerank", use_bm25=True, use_rrf=True, use_rerank=True),
    AblationConfig(
        "exp3_mqe", use_bm25=True, use_rrf=True, use_rerank=True, use_mqe=True
    ),
    AblationConfig(
        "exp4_hyde",
        use_bm25=True,
        use_rrf=True,
        use_rerank=True,
        use_hyde=True,
    ),
    AblationConfig(
        "exp5_mqe_hyde",
        use_bm25=True,
        use_rrf=True,
        use_rerank=True,
        use_mqe=True,
        use_hyde=True,
    ),
]


# 线上 graph 的 retrieve 节点拿到的条数：AblationRetriever.invoke() 不传 top_n，
# 走 retrieve 的这个默认值。注意它与 AblationConfig.top_n（=10）是两回事——
# 后者只在 top_n 显式传 None 时才生效，线上与评测都不走那条路。
# 单独提出来做成常量，评测脚本要按同一口径切片，避免两处各写一个 5 慢慢漂移。
INVOKE_TOP_N = 5


def retrieve(
    query: str, cfg: AblationConfig, top_n: int | None = INVOKE_TOP_N
) -> list[Document]:
    """
    按 cfg 的开关组装流水线。top_n 可运行时覆盖（评测要一次取满 k 再本地切片）。
    最小示例：
        cfg = AblationConfig("demo", use_bm25=True, use_rerank=True)
        docs = retrieve("校准策略有哪些？", cfg, top_n=10)
        print([d.metadata["id"] for d in docs])
    """
    final_n = cfg.top_n if top_n is None else top_n
    # 1) MQE：只展开查询，不召回。关闭时就是 [原查询]
    queries = mqe_queries(query, cfg.mqe_n) if cfg.use_mqe else [query]
    # 2) 逐查询召回：向量必选，BM25 可选
    lists: list[list[Document]] = []
    for q in queries:
        lists.append(vec_recall(q, cfg.vec_k))
        if cfg.use_bm25:
            lists.append(bm25_recall(q, cfg.bm25_k))
    # 3) HyDE：假想文档作为额外一路
    if cfg.use_hyde:
        lists.append(hyde_recall(query, cfg.hyde_k))
    # 4) 融合。单路直接取，不浪费一次 RRF；多路按开关决定融合方式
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
    fused = fused[: cfg.fuse_k]

    # 5) rerank 可选；关闭时直接截断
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

    vectorstore = db  # 兼容 t01 --find 的 .vectorstore.docstore 用法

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


# ==================== 线上默认出口 ====================
# exp2 = 向量 + BM25 + RRF + rerank（PRESETS 序位 2，零 MQE/HyDE 的 LLM 改写成本）。
# 与消融实验 exp2 组完全同源：线上行为即评估口径，指标可直接迁移。
# 后续若实测 exp4 更优，把 PRESETS[2] 换成 PRESETS[4] 即可（代价：每题多一次 HyDE 的 LLM 调用）。
retriever = AblationRetriever(PRESETS[2])
