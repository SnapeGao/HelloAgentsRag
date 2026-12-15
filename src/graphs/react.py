# src/graphs/react.py
# 用途：ReAct 循环——模型自己决定是否检索，调工具前用 interrupt 暂停等人批准。
import sqlite3
from pathlib import Path
from langchain_core.messages import ToolMessage
from langgraph.graph import START, StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import interrupt
from ..core.llm import build_chat_model
from ..state import ReActState
from ..tools.knowledge import search_knowledge  # 从共享工具文件导入，不再是本地定义
from ..memory import memory_tool

llm = build_chat_model()
react_llm = llm.bind_tools(
    [search_knowledge, memory_tool]
)  # 绑定工具，模型才会输出 tool_calls


def approved_tools(state: ReActState) -> dict:
    """带人工审批的工具节点：暂停等人确认，批准才真执行。"""
    last = state["messages"][-1]
    calls = last.tool_calls
    approved = interrupt(
        {
            "question": "模型请求执行以下工具调用，是否批准？",
            "tool_calls": [{"name": c["name"], "args": c["args"]} for c in calls],
        }
    )
    if approved:
        # ToolNode 自动把执行结果包成 ToolMessage 追加进 messages
        return ToolNode([search_knowledge, memory_tool]).invoke(state)
    # 拒绝时也要为每条 tool_call 返回 ToolMessage，否则模型下一轮会缺上下文
    return {
        "messages": [
            ToolMessage(content="用户拒绝执行该工具调用。", tool_call_id=c["id"])
            for c in calls
        ]
    }


def react_agent(state: ReActState) -> dict:
    """模型节点：带 tool_calls → 去 tools；只有 content → 去 END。"""
    return {"messages": [react_llm.invoke(state["messages"])]}


react_builder = StateGraph(ReActState)
react_builder.add_node("agent", react_agent)
react_builder.add_node("tools", approved_tools)
react_builder.add_edge(START, "agent")
react_builder.add_conditional_edges(
    "agent", tools_condition
)  # 框架按 tool_calls 自动路由
react_builder.add_edge("tools", "agent")  # 执行完回到模型继续判断

# 检查点统一放项目根 checkpoints/，用 __file__ 定位避免依赖 cwd
CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
react_checkpointer = SqliteSaver(
    sqlite3.connect(
        str(CHECKPOINTS_DIR / "checkpoints_react.db"), check_same_thread=False
    )
)
react_graph = react_builder.compile(checkpointer=react_checkpointer)
