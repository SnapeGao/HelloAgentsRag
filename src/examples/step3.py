"""RAG 的最小对照实验：同一问题，分别「不带资料」和「带资料」问模型，对比回答差异。

运行方式（项目根目录）：
    python -m src.step3

这是理解 RAG 原理的入门示例，不依赖向量库、不依赖 LangGraph，
用硬编码的 3 条文档模拟检索结果，专注展示「把资料塞进 system prompt」这一步。
生产版见 graph.py / ingest.py。
"""

from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_core.messages import SystemMessage,HumanMessage

# 读取 .env，让下面的 os.environ[...] 能取到模型配置。
load_dotenv()

# 聊天模型：走 OpenAI 兼容接口，用 .env 里的 LLM_* 变量。
llm = ChatOpenAI(
    model=os.environ["LLM_MODEL_ID"],
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)

# 模拟「检索到的资料」：真实 RAG 里这些内容来自向量库召回，
# 这里先写死，便于专注观察提示词差异。id 字段用于给答案标出处。
DOCS: list[dict[str, str]] = [
    {
        "id": "第4章-agent-basic.md",
        "text": "ReAct 是 Reasoning + Acting 的组合：模型先输出思考，再决定调用哪个工具，"
                "观察工具返回后继续思考，循环直到给出最终答案。"
                "关键点：工具执行结果要以 role='tool' 追加回 messages。",
    },
    {
        "id": "第3章-function-calling.md",
        "text": "Function Calling 让模型输出结构化的'调用意图'（函数名 + 参数），"
                "本身不执行函数；真正执行的是我们的程序。"
                "它是 ReAct 中'Acting'这一步的底层机制。",
    },
    {
        "id": "第2章-prompt.md",
        "text": "在 Agent 中，Prompt 承担'编程'的角色：system 消息定义角色和规则，"
                "约束模型输出格式（如 JSON），比直接改代码更灵活。",
    },
]

# 固定的测试问题，保证两次调用只有「有无资料」这一个变量。
QUESTION = "ReAct 是什么？它和 Function Calling 是什么关系？请标注出处。"

def build_context() -> str:
    """把 DOCS 拼成带出处的资料文本。

    返回：
        形如「【出处：id】\\n正文」的段落，段落间用空行分隔。
        每条都带 id，是为了让模型能在答案里引用来源，实现可溯源。
        真实 RAG 中这一步对应 retrieve 节点拼接 context。
    """
    return "\n\n".join(f"【出处：{doc['id']}】\n{doc['text']}" for doc in DOCS)

def ask(use_docs: bool) -> None:
    """按是否带资料提问，并打印结果。

    参数：
        use_docs: True → 把资料放进 system 消息，并附加「只依据资料、标出处」的规则；
                  False → 只给普通的角色设定，模型凭自身知识回答。
                  两次调用的问题完全相同，差异只来自 system 提示词。

    注意：
        SystemMessage 定义角色与规则，HumanMessage 是用户实际问题；
        两者组成消息列表一起传给 llm.invoke。
    """
    if use_docs:
        system = (
            "你是 Agent 入门课程的问答助手。\n"
            "规则：只根据下面的资料回答，资料里没有的就说'资料中没有提到'；"
            "每条结论后面用 [出处：xxx] 标注来源。\n\n"
            f"资料：\n{build_context()}"
        )
    else:
        system = "你是 Agent 入门课程的问答助手。请尽量准确地回答问题。"

    response = llm.invoke([
        SystemMessage(content=system),
        HumanMessage(content=QUESTION),
    ])

    # 打印分节标题，方便肉眼对比两次回答在「出处标注」「是否胡编」上的差别。
    print("=" * 40)
    print("带资料" if use_docs else "不带资料")
    print("=" * 40)
    print(response.content)
    print()

def demo() -> None:
    """依次跑两次提问：先无资料，再有资料。"""
    ask(use_docs=False)
    ask(use_docs=True)

if __name__ == "__main__":
    # 直接运行才执行；被 import 时只定义函数，不发起网络请求。
    demo()
