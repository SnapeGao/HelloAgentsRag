# src/tools/knowledge.py
# 用途：search_knowledge 被 ReAct 图和 supervisor 图共用，
#       放在独立文件避免两处重复定义或图文件互相 import。
from langchain_core.tools import tool
from ..rag.retriever import retriever          # 若你把 retriever 移进 rag/，改成 ..rag.retriever

@tool
def search_knowledge(query: str) -> str:
    """在 HelloAgents 教程知识库中检索相关片段。

    参数：
        query: 检索问题或关键词，要带主题词，别用「它」这类指代。
    返回：
        带【出处：id】前缀的片段，供模型标注来源。
    """
    docs = retriever.invoke(query)
    # 每条片段带 id，让模型能在答案里引用，便于人工核对
    return "\n\n".join(
        f"【出处：{d.metadata['id']}】 \n{d.page_content}" for d in docs
    )
