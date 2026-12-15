"""状态结构定义的独立版本。
要点：
    - TypedDict：声明状态是一个字典，以及每个键期望的类型；
    - Annotated[list, add_messages]：给 messages 绑定 add_messages 归约器。
      节点返回 {"messages": [新消息]} 时，LangGraph 会把新消息「追加」到
      已有列表，而不是替换整个列表 —— 这是多轮对话能记住历史的关键。
      若写普通 `list`，每次返回都会覆盖历史。
"""

from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages


class ReActState(TypedDict):
    """
    ReAct图的状态，只有对话历史
    """

    messages: Annotated[list, add_messages]


class RagState(TypedDict):
    messages: Annotated[list, add_messages]  # 对话消息列表；add_messages 是归约器：
    # 新节点返回的消息会追加而不是覆盖历史，
    # 这是实现多轮对话的关键。
    query: str  # rewrite 节点产出：改写后的独立检索问题
    context: str  # retrieve 节点产出：拼接好的资料文本
    route: str
