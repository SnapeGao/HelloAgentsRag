"""
混合检索模块：向量召回 + BM25 召回 → RRF 融合 → rerank 精排
"""

import os
import json
import urllib.request
from collections import defaultdict
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
import jieba

load_dotenv()
# V1 库 faiss_index 已删除；线上检索与评估（ablation.py / eval_generation）统一用 V2 库，
# 保证指标口径与线上行为同源。
DB_PATH = "faiss_index_v2"
embeddings = OpenAIEmbeddings(
    model=os.environ["EMBED_MODEL_ID"],
    api_key=SecretStr(os.environ["EMBED_API_KEY"]),
    base_url=os.environ["EMBED_BASE_URL"],
    check_embedding_ctx_length=False,  # 与 ingest.build_embeddings 保持一致
)

db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)

# ========== 第一路：向量召回 ==========
vector_retriever = db.as_retriever(search_kwargs={"k": 10})


# ========== 第二路：BM25 召回（rank_bm25 包 + jieba 分词）==========
def _tokenize(text: str) -> list[str]:
    """用 jieba 切词，供 BM25Okapi 建索引和打分。
    参数 text: 原始字符串（文档正文或用户问题）
    返回 list[str]: 分词结果
    坑：jieba.cut 返回生成器，必须转成 list，BM25Okapi 只认 list[str]。
    text.lower() 让英文词（ReAct/LangChain）统一小写，利于匹配。
    """
    return [t for t in jieba.cut(text.lower(), cut_all=False) if t.strip()]


# 从 FAISS docstore 取全部文档（key 是 UUID，业务 id 在 metadata['id']）
_all_docs = list(db.docstore._dict.values())  # type: ignore
# 逐篇分词，过滤空 token 的文档——BM25Okapi 遇到空文档会崩
_corpus: list[list[str]] = []
_doc_index: list[int] = []  # 平行数组：_corpus[i] 对应 _all_docs[_doc_index[i]]
for _i, _d in enumerate(_all_docs):
    _t = _tokenize(_d.page_content)
    if _t:
        _corpus.append(_t)
        _doc_index.append(_i)
bm25 = BM25Okapi(_corpus)  # 建索引：内部算好 df / idf / 平均文档长度


def _bm25_topk(query: str, k: int) -> list[Document]:
    """BM25 召回：返回与 query 最相关的 top-k 文档。纯本地、不调 API。
    参数 query: 用户问题原文（内部会分词）；k: 返回条数（这里传 10）
    返回 list[Document]，按相关性降序
    坑：get_scores 返回每个文档一个分数；分数为 0 表示词项完全没命中，过滤掉。
    """
    scores = bm25.get_scores(_tokenize(query))
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
    return [_all_docs[_doc_index[i]] for i in top if scores[i] > 0]


# ========== RRF 融合 ==========
# RRF是什么？
def _rrf_fuse(lists: list[list[Document]], k: int = 60) -> list[Document]:
    """RRF（Reciprocal Rank Fusion）融合多路召回并去重。
    向量分和 BM25 分量纲不同（余弦 vs 词频），不能直接相加；
    RRF 只看排名，用 1/(k+排名) 累加，量纲无关、稳定。k=60 是经验值。
    """
    scores: dict[str, float] = defaultdict(float)
    by_id: dict[str, Document] = {}
    for docs in lists:
        for rank, d in enumerate(docs, 1):
            did = d.metadata["id"]  # 用业务 id 去重，同一块两路都召回只算一次
            by_id[did] = d
            scores[did] += 1.0 / (k + rank)
    ordered = sorted(scores, key=lambda x: -scores[x])
    return [by_id[did] for did in ordered]


# ========== rerank 精排 ==========
def _rerank(query: str, docs: list[Document], top_n: int = 3) -> list[Document]:
    """调阿里云百炼 qwen3-rerank 精排候选，返回 top_n 文档。
    用原生 HTTP + 标准库 urllib，不装 dashscope 包；复用 EMBED_API_KEY。
    原理：query 和 doc 拼一起送模型，逐层 attention 交互，比向量相似度更准，
          但不能预计算，所以只对召回的 top-10 做。
    返回 output.results[{index, relevance_score}]，按分数降序，index 指回 docs 位置。
    """
    if not docs:
        return []
    url = (
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
    )
    body = {
        "model": os.environ.get("RERANK_MODEL_ID", "qwen3-rerank"),
        "input": {"query": query, "documents": [d.page_content for d in docs]},
        "parameters": {"top_n": top_n, "return_documents": False},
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
    return [docs[r["index"]] for r in results if 0 <= r["index"] < len(docs)]


# ========== MQE 多查询扩展 ==========
# 用途：把 1 个问题扩成多个等价问法，各自检索后合并，缓解"问法与文档用词不一致"的漏检。
_mqe_llm = ChatOpenAI(
    model=os.environ["LLM_MODEL_ID"],
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)


def _expand_query(query: str, n: int = 2) -> list[str]:
    """生成 n 个等价改写；第 0 个永远是原查询——改写全废时也不劣于基线。"""
    prompt = (
        "你是检索查询扩展助手。把用户问题改写成语义等价的多种问法，"
        "用于检索同一个知识点。要求：中文、简短、每行一个、只输出改写后的问题、"
        f"不要编号不要解释。原始问题：{query}\n请给出{n}个改写："
    )
    try:
        resp = _mqe_llm.invoke(prompt)
        extra = [
            l.strip("- \t。.") for l in str(resp.content).splitlines() if l.strip()
        ][:n]
    except Exception as e:
        # LLM 失败不能拖垮检索，降级成只用原查询
        print(f"[MQE 降级] {type(e).__name__}: {e}")
        extra = []
    return [query] + extra


def _retrieve_multi(query: str, top_n: int = 3, n: int = 2) -> list[Document]:
    """MQE 检索：每个改写各跑一遍双路召回 → 二次 RRF 融合 → rerank。"""
    fused_lists = []
    for q in _expand_query(query, n):
        vec = vector_retriever.invoke(q)
        bm = _bm25_topk(q, 10)
        fused_lists.append(_rrf_fuse([vec, bm]))
    # 二次 RRF：把多个查询各自的候选池再融合一次，天然跨查询去重
    fused = _rrf_fuse(fused_lists)[:10]
    k = min(top_n, len(fused))
    try:
        # 关键：用「原 query」精排，别用改写句，否则会把检索带偏
        return _rerank(query, fused, top_n=k)
    except Exception as e:
        print(f"[rerank 降级] {type(e).__name__}: {e}")
        return fused[:k]


# ========== 对外包装 ==========
class HybridRetriever:
    """向量 + BM25 双路召回 → RRF 融合 → rerank 精排 → top-3。
    对外只暴露 .invoke(query)，返回 list[Document]，与原生 retriever 接口一致。
    降级：rerank 调用失败（余额/网络/模型不可用时）退回 RRF 的 top-3，系统不挂。
    """

    # 保留 vectorstore 属性：inspect_chunks.py 等全库扫描要用 retriever.vectorstore.docstore
    vectorstore = db

    def invoke(self, query: str) -> list[Document]:
        if os.environ.get("USE_MQE", "0") == "1":
            return _retrieve_multi(query, top_n=3)
        vec = vector_retriever.invoke(query)  # 第一路：向量 top-10
        bm25_docs = _bm25_topk(query, 10)  # 第二路：BM25 top-10
        fused = _rrf_fuse([vec, bm25_docs])[:10]  # 融合去重，取 top-10 送重排
        try:
            return _rerank(query, fused, top_n=3)
        except Exception as e:
            # 重排不可用时降级，打印原因便于诊断
            print(f"[rerank 降级] {type(e).__name__}: {e} → 回退 RRF top-3")
            return fused[:3]

    def invoke_ranked(self, query: str, top_n: int = 10) -> list[Document]:
        """返回 rerank 后的 top_n 有序列表，供多 k 评估按名次切片。

        用途：
            评估 k=1/3/5/10 时，只调一次检索拿满 top-10，
            再在本地切 [:1]/[:3]/[:5]/[:10]，避免每个 k 各检索一遍（rerank 计费翻倍）。

        参数：
            query:  用户问题原文
            top_n:  要返回几条，默认 10（候选池上限就是 10）

        返回：
            list[Document]，按 rerank 相关性降序；长度 = min(top_n, 候选池实际大小)

        最小示例：
            ranked = retriever.invoke_ranked("ReAct的核心循环是怎样的？", top_n=10)
            top1_ids = [d.metadata["id"] for d in ranked[:1]]
        """
        if os.environ.get("USE_MQE", "0") == "1":
            return _retrieve_multi(query, top_n=top_n)
        vec = vector_retriever.invoke(query)
        bm25_docs = _bm25_topk(query, 10)
        fused = _rrf_fuse([vec, bm25_docs])[:10]
        n = min(top_n, len(fused))
        try:
            return _rerank(query, fused, top_n=n)
        except Exception as e:
            print(f"[rerank 降级] {type(e).__name__}: {e} → 回退 RRF top-{n}")
            return fused[:n]


retriever = HybridRetriever()
