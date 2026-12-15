"""我用它看 ReAct 图每步吐出什么，确认 agent → tools → agent 的路由。"""

import os
import sys
from pathlib import Path

# 我把项目根塞进 sys.path 再 chdir：前者修 import src，后者让 .env 和向量库找得到。
# 两套机制不同，得分别处理。
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))  # 我传 str：sys.path 不吃 Path 对象
os.chdir(PROJECT_ROOT)                 # 我在 import 前切，导入时会加载 .env 和向量库

from langchain_core.runnables import RunnableConfig
from src.graphs import react_graph

config: RunnableConfig = {
    "configurable": {"thread_id": "react-001"},
    "recursion_limit": 10,  # 我设上限，防死循环
}
# 我用 updates 模式看每步返回字段，直接看出路由走了哪条边。
for chunk in react_graph.stream(
    {"messages": [("user", "ReAct 是什么？它的核心循环是怎样的？")]},
    config,
    stream_mode="updates",
):
    print("节点更新:", chunk)
    # 我期望：agent(tool_calls) → tools(tool 结果) → agent(最终答案)
