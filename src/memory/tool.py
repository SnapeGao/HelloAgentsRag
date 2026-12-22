"""memory_tool：把记忆系统做成 LangGraph 的 @tool，注册给 agent"""

from langchain_core.tools import tool

from .manager import get_manager


@tool
def memory_tool(
    action: str,
    content: str = "",
    query: str = "",
    memory_type: str = "all",
    importance: float = 0.5,
) -> str:
    """
    存储或检索记忆。当你需要记住用户偏好、或回忆用户之前说过什么时使用。

    参数：
        action: 四选一。
            add          — 写入一条记忆，content 必填；
            search       — 检索记忆，query 必填；
            consolidate  — 把重要的工作记忆提升为情景记忆；
            forget       — 清理低重要度记忆。
        content: action=add 时要存的正文。
        query: action=search 时的检索问题，要带主题词，别用「它」这类指代。
        memory_type: 存储层或检索范围，working / episodic / semantic。
            action=add 时：可省略，默认写入 semantic（长期事实层）；
            action=search 时：可省略，默认搜全部三层。
        importance: 0-1，重要度。影响检索排序、整合阈值、遗忘判断；
            action=forget 时复用它作为删除阈值（低于它的会被删）。

    返回：
        操作结果的简短文本，供模型继续推理。
    """

    # 单例
    mgr = get_manager()
    if action == "add":
        # content 空校验：模型有时会传空字符串，存进去就是一条脏记忆。
        if not content:
            return "action=add 需要 content 参数，请提供要记住的内容"
        # "all" 对写入没有意义（那是 search 的语义），回退到默认存储层。
        # 默认选 semantic：本工具定位是「记住用户偏好/事实」，属于长期知识；
        # working 是会话缓存层，只能靠 consolidate 手动提升，模型不会主动调它。
        # 顺带兜住模型拼错类型名的情况（如 "sematic"），不再让 manager 抛异常。
        if memory_type == "all" or memory_type not in mgr.memories:
            memory_type = "semantic"
        mid = mgr.add(content, memory_type, importance)
        return f"已存入{memory_type}记忆，id={mid}"
    if action == "search":
        types = [memory_type] if memory_type in mgr.memories else None
        items = mgr.retrieve(query, memory_types=types)
        if not items:
            return "没有找到相关记忆"
        return "\n".join(
            f"[相关度 {it.metadata.get('score',it.importance):.2f}] {it.content}"
            for it in items
        )
    if action == "consolidate":
        return f"已将 {mgr.consolidate()}条重要记忆提升为情景记忆。"
    if action == "forget":
        return f"已遗忘 {mgr.forget(threshold=importance)} 条低重要度记忆。"
    return f"未知 action: {action},只支持 add / search / consolidate / forget"


if __name__ == "__main__":
    # @tool 包装后要用 .invoke() 调用，直接 memory_tool(...) 会报 TypeError
    print(
        memory_tool.invoke(
            {
                "action": "add",
                "content": "用户喜欢科幻小说",
                "memory_type": "semantic",
                "importance": 0.9,
            }
        )
    )
    print(memory_tool.invoke({"action": "search", "query": "用户喜欢什么"}))
    print(memory_tool.invoke({"action": "forget", "importance": 0.1}))
    print("工具名:", memory_tool.name)  # memory_tool，注册到 bind_tools 用得上
