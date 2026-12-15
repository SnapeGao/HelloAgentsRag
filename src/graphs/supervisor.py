# src/graphs/supervisor.py
# 用途：主管把任务派给 researcher / writer 两个子图，学习对照用，最慢。
import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from ..core.llm import build_chat_model
from ..tools.knowledge import search_knowledge
from ..memory import memory_tool

llm = build_chat_model()

# researcher 唯一带工具；必须用原始 llm，不能用已 bind_tools 的版本，
# 否则工具清单叠加会污染 create_react_agent 自动注入的 handoff 工具。
researcher = create_react_agent(
    model=llm,
    tools=[search_knowledge, memory_tool],
    name="researcher",
    prompt="你是资料检索员，负责在教程知识库中查找概念定义、机制原理和章节内容。"
    "如实返回带【出处：id】的原文片段，不要编造。",
)
# writer 无工具，只把已有资料组织成回答
writer = create_react_agent(
    model=llm,
    tools=[],
    name="writer",
    prompt="你是写作员，把对话中已有的检索资料组织成条理清晰、带出处的回答。",
)

supervisor_builder = create_supervisor(
    [researcher, writer],
    model=llm,
    prompt=(
        "你是主管，把用户请求派给合适的员工。\n"
        "- 需要查教程知识 → 派给 researcher\n"
        "- 需要组织已有资料成回答 → 派给 writer\n"
        "一次只派一个员工；完成后给出最终答案。"
    ),
    # ModelScope 等兼容接口只有 OpenAI 原生接口才有 name 字段，
    # 必须 inline 把 agent 名字写进消息正文，主管才分得清谁回复的。
    include_agent_name="inline",
)
# 检查点统一放项目根 checkpoints/，用 __file__ 定位避免依赖 cwd
CHECKPOINTS_DIR = Path(__file__).resolve().parents[2] / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
supervisor_checkpointer = SqliteSaver(
    sqlite3.connect(
        str(CHECKPOINTS_DIR / "checkpoints_supervisor.db"), check_same_thread=False
    )
)
supervisor_graph = supervisor_builder.compile(checkpointer=supervisor_checkpointer)
