import os
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def build_chat_model(streaming=False) -> ChatOpenAI:
    """用途：统一构造聊天模型，换厂商/换模型只改这里。"""
    return ChatOpenAI(
        api_key=SecretStr(os.environ["LLM_API_KEY"]),
        base_url=os.environ["LLM_BASE_URL"],
        model=os.environ["LLM_MODEL_ID"],
        streaming=streaming,
    )


def build_embeddings() -> OpenAIEmbeddings:
    """用途：统一构造嵌入模型，ingest 与 retriever 必须同源，否则向量对不上。"""
    return OpenAIEmbeddings(
        api_key=SecretStr(os.environ["EMBED_API_KEY"]),
        base_url=os.environ["EMBED_BASE_URL"],
        model=os.environ["EMBED_MODEL_ID"],
    )
