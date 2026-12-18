"""观察 ReAct 图每步输出，确认 agent → tools → agent 路由。"""

import os
import sys
from pathlib import Path

# 将项目根加入 sys.path 以解析 import src；切换到项目根以定位 .env 与向量库。
# 两套机制相互独立。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))  # 传 str：sys.path 不接受 Path 对象
os.chdir(PROJECT_ROOT)                 # import 前切换，导入时加载 .env 与向量库

from langchain_core.runnables import RunnableConfig
from src.graphs import react_graph

config: RunnableConfig = {
    "configurable": {"thread_id": "react-001"},
    "recursion_limit": 10,  # 设上限，防死循环
}
# 用 updates 模式查看每步返回字段，确认路由走向。
for chunk in react_graph.stream(
    {"messages": [("user", "ReAct 是什么？它的核心循环是怎样的？")]},
    config,
    stream_mode="updates",
):
    print("节点更新:", chunk)
    # 预期顺序：agent(tool_calls) → tools(tool 结果) → agent(最终答案)
