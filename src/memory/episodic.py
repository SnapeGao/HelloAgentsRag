"""EpisodicMemory：情景记忆，长期记录 发生过什么 chromadb 向量库 + SQLite 事件表。"""

import json
import math
import os
import sqlite3
from datetime import datetime

import chromadb
from .base import BaseMemory
from .item import MemoryItem


class EpisodicMemory(BaseMemory):
    """用 chromadb.PersistentClient 做向量检索，SQLite 只记事件流水。

    参数：
        chroma_path: chromadb 落盘目录，删掉这个目录等于清空记忆库。
        db_path: SQLite 事件表路径。

    PS：
        1. chromadb 默认 embedding 是本地 ONNX 模型（all-MiniLM-L6-v2），
           首次调用会下载约 90MB，国内网络可能卡；而且它是英文模型，
           中文检索质量差。跑通后建议换成项目已有的 OpenAIEmbeddings：
               from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
               ef = OpenAIEmbeddingFunction(
                   api_key=os.environ["LLM_API_KEY"],
                   api_base=os.environ["LLM_BASE_URL"],
                   model_name=os.environ["EMBEDDING_MODEL"],
               )
               # 然后在 get_or_create_collection 里传 embedding_function=ef
        2. metadatas 只接受 str/int/float/bool，dict 必须 json.dumps 成字符串，
           否则 add 直接报错。
    """

    def __init__(
        self,
        chroma_path: str = "./memory_data/chroma",
        db_path: str = ".memory_data/memory.db",
    ):
        os.makedirs(os.path.dirname(chroma_path), exist_ok=True)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_path)
        # 用余弦相似度
        self.collection = self.client.get_or_create_collection(
            name="episodic", metadata={"hnsw:space": "cosine"}
        )
        self.db_path = db_path
        self._init_db()

    def _init_db(self) -> None:
        """建事件表，存放写入流水，供时间线查询用。"""
        conn = sqlite3.connect(self.db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS events (
                id TEXT PRIMARY KEY,
                memory_type TEXT,
                importance REAL,
                user_id TEXT,
                timestamp TEXT
            )""")
        conn.commit()
        conn.close()

    def add(self, item: MemoryItem) -> str:

        flat_meta = {
            "user_id": str(item.metadata.get("user_id", "default_user")),
            "session_id": str(item.metadata.get("session_id", "")),
            "memory_type": item.memory_type,
            "importance": float(item.importance),
            "timestamp": str(item.timestamp),
            #
            "extra": json.dumps(item.metadata, ensure_ascii=False),
        }
        self.collection.upsert(
            ids=[item.id], documents=[item.content], metadatas=[flat_meta]
        )
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO events VALUES (?,?,?,?,?)",
            (
                item.id,
                item.memory_type,
                item.importance,
                flat_meta["user_id"],
                item.timestamp,
            ),
        )
        conn.commit()
        conn.close()
        return item.id

    def retrieve(self, query: str, limit: int = 5, **kwarg) -> list[MemoryItem]:
        #
        """
        语义检索 + metadata 过滤 + 评分公式。
        评分 = (向量相似度 * 0.8 + 时间近因性 * 0.2) * (0.8 + importance * 0.4)
        时间近因性 = max(0.1, exp(-0.1 * age_hours / 24))，越久越低但不归零。
        """
        user_id = kwarg.get("user_id")
        # where 的字段必须在 add 的 metadatas 里出现过，否则 chromadb 报错；
        # 没有 user_id 时干脆不传 where。
        where = {"user_id": user_id} if user_id else None
        res = self.collection.query(query_texts=[query], n_results=limit, where=where)

        items: list[MemoryItem] = []
        now = datetime.now()
        for mid, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            vec_sim = max(0.0, 1.0 - dist)  # chromadb 返回余弦距离，转成相似度
            item = MemoryItem(
                id=mid,
                content=doc,
                memory_type="episodic",
                importance=float(meta["importance"]),
                timestamp=meta["timestamp"],
                metadata=json.loads(meta.get("extra", "{}")),
            )
            #
            age_hours = (
                now - datetime.fromisoformat(item.timestamp)
            ).total_seconds() / 3600
            recency = max(0.1, math.exp(-0.1 * age_hours / 24))
            score = (vec_sim * 0.8 + recency * 0.2) * (0.8 + item.importance * 0.4)
            item.metadata = {**item.metadata, "score": score}
            items.append(item)
        return items

    def forget(
        self, strategy: str = "low_importance", threshold: float = 0.1, **kwargs
    ) -> int:
        """删除 importance < threshold 的记忆，返回删除条数。"""
        if strategy != "low_importance":
            return 0
        user_id = kwargs.get("user_id")
        res = self.collection.get(where={"user_id": user_id} if user_id else None)
        # chroma 查不到任何行时 metadatas 可能是 None，必须兜住再 zip。
        metadatas = res.get("metadatas") or []
        to_delete = [
            mid
            for mid, meta in zip(res.get("ids") or [], metadatas)
            if float(meta["importance"]) < threshold
        ]
        if to_delete:
            self.collection.delete(ids=to_delete)
            conn = sqlite3.connect(self.db_path)
            conn.executemany("DELETE FROM events WHERE id=?", [(m,) for m in to_delete])
            conn.commit()
            conn.close()
        return len(to_delete)

    def list_events(self, limit: int = 20) -> list[tuple]:
        """查最近写入的事件流水，验证持久化"""
        conn = sqlite3.connect(self.db_path)
        rows = conn.execute(
            "SELECT id, memory_type, importance, user_id, timestamp "
            "FROM events ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        ).fetchall()
        conn.close()
        return rows


if __name__ == "__main__":
    # 注意：首次运行会触发默认 embedding 下载，耐心等
    mem = EpisodicMemory(
        chroma_path="/tmp/mem_demo/chroma", db_path="/tmp/mem_demo/m.db"
    )

    a = MemoryItem(
        content="用户完成了 RAG 项目的 S0 阶段",
        memory_type="episodic",
        importance=0.8,
        metadata={"user_id": "user-1", "session_id": "s001"},
    )
    b = MemoryItem(
        content="用户喜欢宫崎骏的电影",
        memory_type="episodic",
        importance=0.6,
        metadata={"user_id": "user-2", "session_id": "s002"},
    )
    mem.add(a)
    mem.add(b)

    # 验收点：按 user_id 过滤，只返回 user-1 的记忆
    hits = mem.retrieve("用户做过什么", limit=5, user_id="user-1")
    print("user-1 命中条数:", len(hits), "| 内容:", [h.content for h in hits])

    # 验收点：forget 删除低重要度记忆
    mem.add(MemoryItem(content="无意义的闲聊", memory_type="episodic", importance=0.05))
    print("遗忘条数:", mem.forget(threshold=0.1, user_id="user-1"))
