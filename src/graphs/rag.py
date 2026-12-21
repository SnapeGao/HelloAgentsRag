# src/graphs/rag.py
# 用途：固定 RAG 链 route → rewrite → retrieve → generate，
#       不中断、不调工具，与评估同口径。
import sqlite3
from pathlib import Path
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import START, END, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver

from ..core.llm import build_chat_model  # 原来在 graph.py 里直接建，现走工厂
from ..state import RagState  # 从 state.py 导入，不再本地重复定义
from ..rag.retriever import retriever as rag_retriever

llm = build_chat_model()


def route(state: RagState) -> dict:
    """判断是否需要查知识库；闲聊直接走 generate，省掉检索开销。"""
    recent = state["messages"][-3:]
    history = "\n".join(
        f"{'用户' if isinstance(m, HumanMessage) else '助手'}:{m.content}"
        for m in recent
    )
    prompt = (
        "判断用户最后一句话是否需要查知识库才能回答。\n"
        "需要查资料→只输出 rag；闲聊问候→只输出 chat。\n"
        "指代上文的问题（它怎么样/再详细点）也输出 rag。\n"
        "只输出 rag 或 chat 一个词。\n\n" + history
    )
    resp = llm.invoke(prompt)
    decision = "chat" if "chat" in str(resp.content).lower() else "rag"
    return {"route": decision, "context": ""}


def rewrite(state: RagState) -> dict:
    """把最后一句改写成独立检索问题，补全「它」等指代。"""
    lines = []
    for m in state["messages"]:
        if isinstance(m, HumanMessage):
            lines.append(f"用户:{m.content}")
        elif isinstance(m, AIMessage):
            lines.append(f"助手: {m.content}")
    prompt = (
        "把用户最后一句话改写成独立、完整的检索问题，补全指代，"
        "保持原意。只输出改写后的问题，不要解释。\n\n" + "\n".join(lines)
    )
    return {"query": str(llm.invoke(prompt).content).strip()}


def generate(state: RagState) -> dict:
    """有资料就按资料答并标出处；闲聊则自由回应。"""
    if state.get("route") == "chat":
        system = "你是 HelloAgents 教程的问答助手。用户在闲聊，友好简洁地回应即可。"
    else:
        system = (
            "你是 HelloAgents 教程的问答助手。\n"
            "规则：只根据资料回答；资料里没有的，说'资料中没有提到'；"
            "每条结论后用 [出处：xxx] 标注来源。\n\n"
            f"资料：\n{state['context']}"
        )
    resp = llm.invoke([SystemMessage(content=system)] + list(state["messages"]))
    return {"messages": [resp]}


def build_graph(retriever=None):
    """组装 RAG 图。retriever=None 用线上默认；评测时注入消融配置的检索器。"""
    _ret = retriever if retriever is not None else rag_retriever

    def retrieve(state: RagState) -> dict:
        """用改写后的问题检索，把命中片段拼成带出处的 context。"""
        docs = _ret.invoke(state["query"])
        context = "\n\n".join(
            f"【出处：{d.metadata['id']}】 \n{d.page_content}" for d in docs
        )
        return {"context": context}

    # 组装图
    builder = StateGraph(RagState)
    builder.add_node("route", route)
    builder.add_node("rewrite", rewrite)
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_edge(START, "route")
    builder.add_conditional_edges(
        "route", lambda s: s["route"], {"rag": "rewrite", "chat": "generate"}
    )
    builder.add_edge("rewrite", "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    # db 文件名保持 checkpoints.db 不变，已有对话历史才不会丢。
    # 路径用 Path(__file__) 反推项目根，再拼 checkpoints/ —— 无论从哪个目录启动都能找到库，
    # 也不依赖 cwd（原来写相对文件名，换目录跑就会新建空库、历史丢失）。
    CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    checkpointer = SqliteSaver(
        sqlite3.connect(
            str(CHECKPOINTS_DIR / "checkpoints.db"), check_same_thread=False
        )
    )
    return builder.compile(checkpointer=checkpointer)


graph = build_graph()
