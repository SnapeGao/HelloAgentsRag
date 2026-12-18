"""评估 RAG：检索层看 Hit Rate，生成层看 faithfulness。

用法（均需联网）：
    python -m test.t01 --bootstrap     逐题检索，导出候选供人工标 gold
    python -m test.t01                 读取标注，计算多 gold Hit@4 与拒答率
    python -m test.t01 --multi-k       打印 k=1/3/5/10 的 Hit/Recall 曲线
    python -m test.t01 --faithfulness  生成回答后让 judge 打分（最贵，最后运行）
    python -m test.t01 --find 关键词   全库扫描关键词，独立定位 gold id

禁止拿 top-4 候选自评，否则 Hit Rate 恒为 100%。
块 id 的 # 序号由 ingest.py 按切块顺序编排，须检索后确认。
"""

import os
import sys
import json
import argparse
from pathlib import Path

# 将项目根加入 sys.path 以解析 import src；切换到项目根以定位 .env 与向量库。
# 两套机制相互独立，缺一不可。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

# 复用主图现有组件，避免重复建库与加载模型：
# retriever 检索 top-4；graph 生成回答；llm 充当 judge。
from langchain_core.runnables import RunnableConfig
from src.rag.retriever import retriever
from src.graphs import graph
from src.core.llm import build_chat_model

llm = build_chat_model()

# 共 50 题、8 个来源等权：教程 8 题，7 本书各 6 题（50 不能被 8 整除）。
# 每题对应真实章节；换题后须重跑 --bootstrap 重新标注 gold。
EVAL_QUESTIONS = [
    # ===== 教程 hello-agents-main（8 题）=====
    "ReAct的核心循环是怎样的？",  # ch4 经典范式
    "什么是 Plan-and-Solve 范式？",  # ch4 经典范式
    "Reflection 反思机制是怎么工作的？",  # ch4 经典范式
    "Agent 的记忆分哪几类？",  # ch8 记忆与检索
    "MCP 协议解决了什么问题？",  # ch10 通信协议
    "如何评估智能体的性能？",  # ch12 性能评估
    "上下文工程为什么重要？",  # ch9 上下文工程
    "Agentic RL 是什么？",  # ch11 Agentic RL
    # ===== AI Agent开发与应用：基于大模型的智能体构建（6 题）=====
    "大模型驱动的 Agent 技术框架包含哪些核心模块？",  # 第2章
    "LlamaIndex 在智能体应用中起什么作用？",  # 第4章
    "出行订票智能体是如何设计的？",  # 贴身管家：出行订票智能体
    "智能翻译系统的开发与部署包含哪些环节？",  # 智能翻译系统
    "智能邮件助理如何实现秒回邮件？",  # 智能邮件助理
    "个性化推送的智能体如何工作？",  # 个性化推送
    # ===== AI提示工程必知必会（6 题）=====
    "提示词万能公式是什么？",  # 1.4
    "提示工程的定义与构成要素有哪些？",  # 1.2
    "提示词可以分为哪几种类型？",  # 1.3
    "文本摘要提示词有哪些主要算法？",  # 文本摘要生成提示词
    "机器翻译提示词如何设计？",  # 机器翻译提示词
    "AI 绘画提示词包含哪些风格类型？",  # AI绘画提示词
    # ===== 一本书读懂大模型（6 题）=====
    "AI 的 4 个发展阶段分别是什么？",  # 1.2
    "决策式 AI 和生成式 AI 有什么区别？",  # 1.4
    "大模型的三大应用模式是什么？",  # 4.2
    "向量数据库如何拓宽大模型的知识边界？",  # 3.2.4
    "大模型面临哪些安全与隐私保护技术挑战？",  # 2.1.5
    "多模态和跨模态技术如何帮助理解现实世界？",  # 2.2.2
    # ===== 多模态大模型从理论到实践（6 题）=====
    "跨模态对齐有哪些主要技术？",  # 3.2
    "模态融合分为哪几个层次？",  # 3.3
    "基于 LoRA 的轻量化微调原理是什么？",  # 5.1
    "CLIP 模型的原理是什么？",  # 6.1
    "RLHF 在多模态微调中如何发挥作用？",  # 5.3
    "视觉问答与视觉常识推理如何工作？",  # 7.1
    # ===== 大模型RAG实战（6 题）=====
    "基于 LangChain 实现 RAG 需要哪些基础模块？",  # 7.1
    "RAG 系统中的向量模型构建包括哪些内容？",  # 8.1
    "RAG 为什么会成为大模型应用的重要方向？",  # 1.2
    "稠密向量检索和稀疏向量检索有什么区别？",  # 3.2/3.3
    "RAG 系统有哪些训练方法？",  # 6.2-6.5
    "文本切块在 RAG 中为什么重要？",  # 4.2
    # ===== 大模型应用开发极简入门（6 题）=====
    "Transformer 架构在大语言模型中起什么作用？",  # 1.1.2
    "ChatCompletion 端点有哪些输入选项？",  # 2.5.1
    "GPT 模型的标记化是怎么回事？",  # 1.1.3
    "如何警惕和应对 AI 幻觉？",  # 1.4
    "GPT 模型从 GPT-1 到 GPT-4 经历了怎样的演进？",  # 1.2
    "使用 OpenAI API 需要考虑哪些定价与安全因素？",  # 2.7
    # ===== 大模型应用开发：动手做AI Agent（6 题）=====
    "Agent 的感知力和行动力分别指什么？",  # 1.4/1.5
    "什么是 Agent 即服务？",  # 1.7.2
    "Agent 的四大要素是什么？",  # 2.1
    "LangChain 中的六大模块是什么？",  # 3.2.2
    "函数调用、计划与执行等认知框架有什么区别？",  # 2.6
    "多 Agent 协作带来哪些可能？",  # 1.7.3
]


# 评估集置于 test/（数据产物），路径基于 PROJECT_ROOT，不受 cwd 影响。
EVAL_SET_PATH = PROJECT_ROOT / "test" / "eval_set.json"


def find_gold(keyword: str, limit: int = 20):
    """
    全库扫描关键词，打印命中块 id 与摘要，供独立挑选 gold。
    keyword 为中文关键词；limit 控制打印条数。纯内存扫描，零 API 调用。
    docstore._dict 属 LangChain 内部 API，升级后可能变化；字典 key 为 UUID，
    仅打印 metadata['id'] 业务 id，业务 id 方可填入 answer_id。
    """
    # 遍历全库 Document 做字符串匹配，不走向量检索。
    store = retriever.vectorstore.docstore._dict  # type: ignore[attr-defined]
    hits = [
        (doc.metadata["id"], doc.page_content)
        for doc in store.values()
        if keyword in doc.page_content
    ]
    print("=" * 48)
    for doc_id, text in hits[:limit]:
        # 换行替换为空格，便于单行显示。
        print("-" * 48)
        # print(f"[{doc_id}]\n {text[:200].replace(chr(10), ' ')}")
        print(f"[{doc_id}]\n {text[:500]}")
    print(f"关键词「{keyword}」命中 {len(hits)} 块，显示前 {min(limit, len(hits))} 块")


def bootstrap():
    """逐题检索，将 top-k 候选写入 eval_set.json，供人工标注 gold。

    top-1 仅作起点，禁止直接作为答案，否则等于以检索结果自证。
    """
    eval_set = []
    for q in EVAL_QUESTIONS:
        docs = retriever.invoke(q)  # 混合检索取 top-4，不调 LLM
        # 仅保留 id 与摘要，够人工判断且避免 json 过大。
        candidates = [
            {
                "id": d.metadata["id"],
                "snippet": d.page_content[:200].replace("\n", " "),
            }
            for d in docs
        ]
        eval_set.append(
            {
                "question": q,
                "answer_id": docs[0].metadata["id"] if docs else "",
                "candidates": candidates,
                "reference_answer": docs[0].page_content if docs else "",
            }
        )
    EVAL_SET_PATH.write_text(
        json.dumps(eval_set, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"已写出候选评估集：{EVAL_SET_PATH}")
    print("请人工核对每题 answer_id（从 candidates 里挑正确的块 id），再跑指标。")


def load_eval_set():
    """读取评估集；文件缺失时提示运行 --bootstrap 并返回 None。"""
    if not EVAL_SET_PATH.exists():
        print("未找到 eval_set.json，请先运行：python -m test.t01 --bootstrap")
        return None
    return json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))


def hit_rate(eval_set):
    """用 Hit Rate 检查标准答案块是否进入 top-4（旧口径，主口径见 multi_gold_metrics）。

    只比 id 不比正文：正文标点或切块边界变化会导致误判。
    不比排名位置（位置敏感指标用 MRR）；每题仅调一次 embedding，不调生成 LLM。
    未命中时打印「标注 vs 实际 top-4」，便于区分标错与漏检。
    """
    hits = 0  # 命中题数累加器
    for item in eval_set:
        # 检索该题，取 top-4。
        docs = retriever.invoke(item["question"])
        ids = [d.metadata["id"] for d in docs]  # 仅取业务 id
        ok = item["answer_id"] in ids  # 检查标注答案是否进入 top-4
        hits += int(ok)  # 命中记 1，未中记 0
        print(f"  [{'命中' if ok else '未中'}] {item['question']}")
        if not ok:
            # 打印两侧 id，便于区分标错与漏检。
            print(f"       标注={item['answer_id']}  实际={ids}")
    rate = hits / len(eval_set) if eval_set else 0.0  # 空集兜底，避免除零
    print(f"Hit Rate = {hits}/{len(eval_set)} = {rate:.2f}")
    return rate


def parse_score(text):
    """从 judge 输出提取 0/1 分，兼容 markdown 代码块包裹。

    LLM 常在 JSON 外包裹 ```json，直接 json.loads 会失败，须先剥离。
    """
    cleaned = text.strip().strip("`").removeprefix("json").strip()
    try:
        return int(json.loads(cleaned)["score"])
    except Exception:
        # 提取失败按 0 判：无法证明忠实即视为不忠实。
        return 0


def faithfulness(eval_set):
    """用固定 RAG 图生成回答，再让 judge 判断是否忠于资料，返回平均分。

    每题设独立 thread_id，避免 checkpointer 串入上一题历史。
    """
    # prompt 中禁止写 JSON 花括号示例，避免与 .format 冲突；改用文字描述字段。
    judge_prompt = """你是评估员。判断「回答」里每个事实论断是否都能在「资料」里找到依据。
只输出一个 JSON 对象，字段 score(取值 0 或 1) 和 reason(简短理由)，不要输出其它文字。
score=1 表示完全忠于资料；score=0 表示有编造或超出资料的内容。

资料：
{context}

回答：
{answer}"""
    scores = []
    for i, item in enumerate(eval_set):
        # 走 rewrite→retrieve→generate，从 state 取 context 与回答。
        config: RunnableConfig = {"configurable": {"thread_id": f"eval-faith-{i}"}}
        state = graph.invoke({"messages": [("user", item["question"])]}, config=config)
        context = state["context"]
        answer = state["messages"][-1].content
        verdict = llm.invoke(judge_prompt.format(context=context, answer=answer))
        score = parse_score(verdict.content)
        scores.append(score)
        print(f"  [{score}] {item['question']}  | {verdict.content[:80]}")
    avg = sum(scores) / len(scores) if scores else 0.0
    print(f"faithfulness = {avg:.2f}")
    return avg


def multi_gold_metrics(eval_set):
    """计算多 gold 的 Hit@4 与 Recall@4：top-4 命中任一 gold 算对，Recall 计覆盖比例。

    一次检索同时计算两个指标，省掉一次计费 rerank。
    跳过无答案题，避免 gold=[] 导致 Recall 除零、Hit 恒为 0。
    单 gold 题 Recall 非 0 即 1，属固有性质而非 bug。
    """
    answerable = [x for x in eval_set if x.get("is_answerable", True)]
    hits = 0
    recalls = []
    for item in answerable:
        docs = retriever.invoke(item["question"])  # 检索该题，取 top-4
        top_ids = [d.metadata["id"] for d in docs]  # 取实际召回 id
        golds = item["relevant_chunk_ids"]  # 该题全部 gold
        matched = [g for g in golds if g in top_ids]  # 取交集：命中哪些 gold
        hit = len(matched) > 0  # 命中一个即算对
        hits += int(hit)
        recall = len(matched) / len(golds) if golds else 0.0  # 计算 gold 覆盖比例
        recalls.append(recall)
        print(
            f"  [{'命中' if hit else '未中'}] recall={recall:.2f} "
            f"({len(matched)}/{len(golds)}) {item['question']}"
        )
        if not hit:
            print(f"       标注gold={golds}  实际top-4={top_ids}")
    n = len(answerable)
    hit_rate = hits / n if n else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
    print(f"多gold Hit@4 = {hits}/{n} = {hit_rate:.2f}")
    print(f"Recall@4 = {avg_recall:.2f}")
    return hit_rate, avg_recall


def abstention_rate(eval_set):
    """计算无答案题拒答率：库内无答案时须明确回答「资料未提及」。

    关键词启发式判定，零成本但不精确；严谨判定应换 judge LLM。
    每题设独立 thread_id 避免历史串味；走 graph 会调 LLM，成本高于 Hit Rate。
    """
    no_answer = [x for x in eval_set if not x.get("is_answerable", True)]
    if not no_answer:
        print("无答案题 0 道，跳过")
        return 0.0
    # 命中任一拒答词，即视为承认「资料里没有」。
    refusal_words = [
        "未提及",
        "没有提到",
        "资料中",
        "没有相关",
        "无法",
        "不包含",
        "没有找到",
        "未提供",
    ]
    refused = 0
    for i, item in enumerate(no_answer):
        config: RunnableConfig = {"configurable": {"thread_id": f"eval-abstain-{i}"}}
        state = graph.invoke({"messages": [("user", item["question"])]}, config=config)
        answer = state["messages"][-1].content
        ok = any(w in answer for w in refusal_words)
        refused += int(ok)
        print(f"  [{'拒答' if ok else '硬编'}] {item['question']}")
        print(f"       {answer[:100]}")
    rate = refused / len(no_answer)
    print(f"拒答率 = {refused}/{len(no_answer)} = {rate:.2f}")
    return rate


def multi_k_metrics(eval_set, ks=(1, 3, 5, 10)):
    """一次取 top-10，本地按 k 切片，打印 k=1/3/5/10 的 Hit@k 与 Recall@k。

    仅调用一次 invoke_ranked；按 k 逐次检索会让 rerank 费用翻 4 倍。
    k=4 口径与线上一致，应等于现有 Hit@4；跳过无答案题。
    """
    answerable = [x for x in eval_set if x.get("is_answerable", True)]
    hits = {k: 0 for k in ks}
    recalls = {k: [] for k in ks}

    for item in answerable:
        ranked = retriever.invoke_ranked(item["question"], top_n=max(ks))
        rank_ids = [d.metadata["id"] for d in ranked]
        golds = item["relevant_chunk_ids"]

        for k in ks:
            top_k = rank_ids[:k]
            matched = [g for g in golds if g in top_k]
            hits[k] += int(len(matched) > 0)
            recall = len(matched) / len(golds) if golds else 0.0
            recalls[k].append(recall)
    n = len(answerable)
    print(f"评估 {n} 道有答案题（k=4 口径应等于现有 Hit Rate）")
    print(f"{'k':>4} | {'Hit@k':>6} | {'Recall@k':>9}")
    print("-" * 24)
    for k in ks:
        hr = hits[k] / n if n else 0.0
        rc = sum(recalls[k]) / len(recalls[k]) if recalls[k] else 0.0
        print(f"{k:>4} | {hr:>6.2f} | {rc:>9.2f}")


if __name__ == "__main__":
    # 用命令行开关切换用法，避免手改代码。
    parser = argparse.ArgumentParser(description="第6步 RAG 评估")
    parser.add_argument("--bootstrap", action="store_true", help="生成候选评估集")
    parser.add_argument("--faithfulness", action="store_true", help="额外算忠实度")
    parser.add_argument(
        "--find", metavar="关键词", help="全库扫描关键词，定位标准答案块 id（零成本）"
    )
    parser.add_argument(
        "--multi-k", action="store_true", help="多 k 评估 Hit@k / Recall@k"
    )

    args = parser.parse_args()

    if args.find:
        # 关键词扫描优先：不读评估集，不调 LLM。
        find_gold(args.find)
    elif args.bootstrap:
        bootstrap()
    elif args.multi_k:
        # 只读评估集、不跑生成层，成本约 50 次 rerank。
        eval_set = load_eval_set()
        if eval_set:
            multi_k_metrics(eval_set)

    else:
        eval_set = load_eval_set()
        if eval_set:
            # hit_rate(eval_set)
            multi_gold_metrics(eval_set)
            abstention_rate(eval_set)
            if args.faithfulness:
                faithfulness(eval_set)
