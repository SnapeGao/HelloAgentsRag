"""命令行交互入口：在终端里和 ReAct+RAG 助手多轮对话。

图结构（ReAct）：
    START → agent ⇄ tools → (模型不再调工具时) → END
    模型自己决定是否检索知识库：要检索就走 tools，查完回到 agent 再判断。

入口（文件末尾 __main__ 决定）：
    main_stream()     —— 默认，流式逐字输出 + 人工审批
    main()            —— 非流式，一次性打印整段答案
    main_supervisor() —— 多 Agent 派活（走 HelloAgentsRAG 门面）

被谁使用：
    本文件是唯一入口，python -m src.cli 启动。
"""

# RunnableConfig：传给 LangGraph 图对象的运行时配置（一个 TypedDict）。
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessageChunk, AIMessage, ToolMessage
from langgraph.types import Command

# 相对导入要求以 -m src.cli 方式启动（有包上下文），不能用绝对路径直跑。
# supervisor_graph 由门面 HelloAgentsRAG 内部封装，这里不再直接导入。
from .graphs import react_graph
from .agent import HelloAgentsRAG
from typing import Any


def main() -> None:
    """启动终端对话循环。"""
    print("=" * 40)
    print("  HelloAgents-RAG · ReAct 模式")
    print("  输入问题开始，输入 q 退出")
    print("=" * 40)

    # config 两个字段都是 ReAct 图必需的：
    #   thread_id —— SqliteSaver 用它区分会话，同 ID 跨轮记住历史；
    #   recursion_limit —— ReAct 是循环图，模型若反复调工具会无限跑，
    #                      限 10 步强制停止（防止失控，简历上是「兜底设计」的实证）。
    config: RunnableConfig = {
        "configurable": {"thread_id": "user-react-hitl-001"},
        "recursion_limit": 10,
    }

    while True:
        # 读一行输入并去掉首尾空白；空串跳过，避免空问题触发无意义的图执行。
        q = input("\n你: ").strip()

        if q.lower() in ("q", "quit", "退出"):
            print("再见")
            break
        if not q:
            continue

        # ReAct 的 State 只有 messages 一个字段（ReActState），
        # 不像固定 RAG 图还要传 query / context——那两个是 rewrite/retrieve 的中间产物，
        # ReAct 里检索结果由 ToolNode 以 role="tool" 消息自动追加，无需手动占位。
        result = react_graph.invoke({"messages": [("user", q)]}, config=config)

        while "__interrupt__" in result:
            for item in result["__interrupt__"]:
                print("\n[人工审批]", item.value["question"])
                for c in item.value["tool_calls"]:
                    print(f"工具: {c['name']}({c['args']})")
            answer = input("批准执行？(y/n): ").strip().lower()
            approved = answer in ("y", "yes", "是")
            result = react_graph.invoke(Command(resume=approved), config=config)

        # messages[-1] 是最后一条消息：
        # 循环退出时模型产出的是不带 tool_calls 的文本 AIMessage，
        # 中间的工具消息排在它前面，所以 [-1] 就是本轮最终答案。
        print(f"\n助手: {result['messages'][-1].content}")


def run_stream(stream_input: Any, config: RunnableConfig):
    """流式跑一轮：中间步骤用符号包裹，最终回答逐字输出。

    双模式分工（基于 LangGraph v1 实测，缺一就会重复打印）：
        updates 模式——每个节点跑完发 {节点名: {"messages": [...]}}，
            捕获结构化中间步骤：
              agent 节点 + 有 tool_calls → [思考]/[决策]
              tools 节点               → [观察]
              agent 节点 + 无 tool_calls → 跳过（那是最终回答，交给 messages 逐字打）
        messages 模式——发 (消息, metadata)，只逐字打印 agent 的最终回答。

    参数：
        stream_input: 首次 {"messages": [("user", q)]}；审批后 Command(resume=bool)。
        config: 含 thread_id 与 recursion_limit。

    注意：
        - interrupt 时 tools 节点还没执行，[观察] 要等 resume 后的下一轮才出现。
        - 工具结果超过 500 字截断，防止刷屏。
    """

    while True:
        interrupted = False
        pending = None
        for mode, payload in react_graph.stream(
            stream_input, config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                msg, metadata = payload

                if (
                    metadata.get("langgraph_node") == "agent"
                    and isinstance(msg, AIMessageChunk)
                    and msg.content
                ):
                    print(msg.content, end="", flush=True)
            elif mode == "updates" and "__interrupt__" in payload:
                interrupted = True
                pending = payload["__interrupt__"]
                break
        if not interrupted:
            break

        for item in pending:
            print("\n[人工审批]", item.value["question"])
            for c in item.value["tool_calls"]:
                print(f" 工具:{c['name']}({c['args']})")
        answer = input("批准执行？(y/n): ").strip().lower()
        approved = answer in ("y", "yes", "是")

        stream_input = Command(resume=approved)
    print()


def main_stream():
    """流式版终端循环：结构与 main() 相同，只把调用换成 run_stream。"""
    print("=" * 40)
    print("  HelloAgents-RAG · ReAct 模式（流式）")
    print("  输入问题开始，输入 q 退出")
    print("=" * 40)
    config: RunnableConfig = {
        "configurable": {"thread_id": "user-react-hitl-001"},
        "recursion_limit": 10,
    }
    while True:
        q = input("\n你: ").strip()
        if q.lower() in ("q", "quit", "退出"):
            print("再见")
            break
        if not q:
            continue
        run_stream({"messages": [("user", q)]}, config)


# ============ 新增：Supervisor 多 Agent 版入口 ============
def main_supervisor():
    print("=" * 40)
    print("  HelloAgents-RAG · Supervisor 多 Agent 模式")
    print("  输入问题开始，输入 q 退出")
    print("=" * 40)

    # 用门面类统一入口：mode 选图、thread_id 定会话、recursion_limit 防跑飞。
    # 原 config 的 recursion_limit=20 必须保留——门面默认只有 10，太少会让
    # supervisor 多 Agent 派活时 GraphRecursionError。
    agent = HelloAgentsRAG(
        mode="supervisor",
        thread_id="user-supervisor-001",
        recursion_limit=20,
    )
    while True:
        q = input("\n你：").strip()
        if q.lower() in ("q", "quit", "退出"):
            print("再见。")
            break
        if not q:
            continue

        try:
            print(f"\n助手:{agent.ask(q)}")
        except RuntimeError as e:
            # 门面在遇到 __interrupt__ 时抛 RuntimeError（不替用户批准），
            # 这里转成友好提示，而不是让异常冒出去崩掉对话循环。
            print(f"\n[需要人工审批] {e}")


if __name__ == "__main__":
    # 默认走流式入口：run_stream 已实现「逐字输出 + 人工审批恢复」，
    # 文档与简历都按流式宣传，入口必须与宣传一致。
    # 需要非流式（一次性打印整段答案）时换成 main()；多 Agent 换成 main_supervisor()。
    main_stream()
    # main()
    # main_supervisor()
