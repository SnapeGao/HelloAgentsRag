from typing import Literal
from langchain_core.runnables import RunnableConfig
from .graphs import graph,react_graph,supervisor_graph

class HelloAgentsRAG:
    """
    参数:
    mode: rag=固定 RAG 链（不中断，与评估同口径，默认）；
            react=自主决定是否检索（可能触发人工审批）；
            supervisor=多 Agent 分工（慢，学习对照用）。
    thread_id: 会话 ID。同 ID 跨轮共享历史（SqliteSaver 持久化），
                不同 ID 互相隔离，可用来区分用户或实验。
    recursion_limit: 最大执行步数。react 是循环图，防模型反复调工具跑飞；
                        固定图用不到但传了无害。
    
    """
    MODES=("rag","react","supervisor")
    def __init__(
            self,
            mode:Literal["rag","react","supervisor"]="rag",
            thread_id:str="helloagents-default",
            recursion_limit:int =10,
        ) -> None:
        if mode not in self.MODES:
            raise ValueError(f"mode 必须是 {self.MODES} 之一，收到 {mode!r}")
        self.mode=mode
        self._graph={
            "rag":graph,
            "react":react_graph,
            "supervisor": supervisor_graph,
        }
        self.graph=self._graph[mode]
        self.config:RunnableConfig={
            "configurable":{"thread_id":thread_id},
            "recursion_limit":recursion_limit,
        }
    def ask(self,question:str)->str:
        if not question or not question.strip():
            raise ValueError("question 不能为空")
        result=self.graph.invoke(
            {"messages":[("user",question)]},config=self.config
        )
        if "__interrupt__" in result:
            raise RuntimeError(
                "图在等人工审批（__interrupt__）。请用 self.graph 与 self.config "
                "按 Command(resume=True/False) 续跑，或改用 mode='rag' 避开审批。"
            )
        return str(result["messages"][-1].content)
    def new_session(self, thread_id: str) -> None:
        """开新会话：换 thread_id、历史隔离。旧 checkpoints 仍留在库里，不删。"""
        if not thread_id:
            raise ValueError("thread_id 不能为空")
        self.config["configurable"] = {"thread_id": thread_id}

    def __repr__(self) -> str:
        # ① __repr__ 是特殊方法：print(对象)、交互式敲变量名、放进 list/dict 打印时自动调用。
        #    -> str 只是类型注解（提示返回值是字符串），不影响运行。
        tid = self.config["configurable"]["thread_id"] # type: ignore
        # ② 从嵌套字典里取会话 id。config 是 LangGraph 的 RunnableConfig 结构：
        #    {"configurable": {"thread_id": "xxx", ...}, "recursion_limit": 10}
        #    所以要连取两层。
        return f"HelloAgentsRAG(mode={self.mode!r}, thread_id={tid!r})"
        # ③ {变量!r} = 对该变量调用 repr()：字符串会带引号 → 'rag' 而不是 rag。
        #    返回形如 HelloAgentsRAG(mode='rag', thread_id='sess-1')，
        #    像构造函数调用，一眼看清对象当前状态——这正是 __repr__ 的惯例。
