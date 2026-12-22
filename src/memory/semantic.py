"""SemanticMemory：语义记忆，长期保存事实与偏好。chromadb 向量库 + networkx 关系图。"""

import json
import os
import sqlite3

import chromadb
import networkx as nx

from .base import BaseMemory
from .item import MemoryItem


class SemanticMemory(BaseMemory):
    """事实文本进 chromadb，实体关系进 networkx，两者用同一个 id 关联。
    参数：
        chroma_path: 向量库落盘目录。
        db_path: 关系图的边表，networkx 自己不落盘，必须手动存 SQLite
                 并在启动时重建。
    PS：
        1. nx.shortest_path 找不到路径会抛 NetworkXNoPath（节点不存在抛
           NodeNotFound），必须捕获，否则用户问一个没记录的事实就崩。
        2. 图相似度这里用简单实现：查询里命中的图节点数 / 3，上限 1.0。
           进阶可以换成 LLM 抽取三元组再入库，见 add_relation 注释。
    """

    def __init__(
        self,
        chroma_path: str = "./memory_data/chroma",
        db_path: str = ".memory_data/graph.db",
    ):
        #
        os.makedirs(os.path.dirname(chroma_path), exist_ok=True)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.cllection = self.client.get_or_create_collection(
            name="semantic", metadata={"hnsw:space": "cosine"}
        )
        self.db_path = db_path
        self.graph = nx.DiGraph()
        self._init_db()
        self._load_graph()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "CREATE TABLE IF NOT EXISTS edges ("
            "src TEXT, dst TEXT, relation TEXT, "
            "PRIMARY KEY (src, dst, relation))"
        )
        conn.commit()
        conn.close()

    def _load_graph(self):
        """启动时从 SQLite 重建内存图，否则进程一退关系就丢。"""
        conn = sqlite3.connect(self.db_path)
        for src, dst, relation in conn.execute("SELECT src, dst, relation FROM edges"):
            self.graph.add_edge(src, dst, relation=relation)
        conn.close()

    def add_relation(self, src: str, relation: str, dst: str):
        """显式写入一条三元组：src -relation-> dst。

        用途：目前由调用方从文本里抽取实体关系后手动调用。
        进阶做法是在 add() 里让 ChatOpenAI 从 content 抽三元组自动调用，
        但那会引入额外 LLM 开销，先跑通再优化。
        """
        self.graph.add_edge(src, dst, relation=relation)
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            "INSERT OR REPLACE INTO edges VALUES (?,?,?)", (src, dst, relation)
        )
        conn.commit()
        conn.close()

    def _graph_simolarity(self, query: str) -> float:
        """查询命中的图节点越多，图相似度越高，最高 1.0。"""
        if self.graph.number_of_nodes() == 0:
            return 0.0
        import jieba

        #
        words = set(jieba.lcut(query))
        hits = sum(1 for w in words if w in self.graph)
        #
        return min(1.0, hits / 3.0)

    def add(self, item: MemoryItem) -> str:
        float_meta = {
            "user_id": str(item.metadata.get("user_id", "default_user")),
            "memory_id": item.memory_type,
            "importance": float(item.importance),
            "timestamp": str(item.timestamp),
            "extra": json.dumps(item.metadata, ensure_ascii=False),
        }
        self.cllection.upsert(
            ids=[item.id], documents=[item.content], metadatas=[float_meta]
        )
        return item.id

    def retrieve(self, query: str, limit: int = 5, **kwarg) -> list[MemoryItem]:
        """评分 = (向量相似度 * 0.7 + 图相似度 * 0.3) * (0.8 + importance * 0.4)。"""
        user_id = kwarg.get("user_id")
        where = {"user_id": user_id} if user_id else None
        res = self.cllection.query(query_texts=[query], n_results=limit, where=where)
        graph_sim = self._graph_simolarity(query)
        items: list[MemoryItem] = []
        for mid, doc, meta, dst in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            vec_sim = max(0.0, 1.0 - dst)
            item = MemoryItem(
                id=mid,
                content=doc,
                memory_type="semantic",
                importance=float(meta["importance"]),
                timestamp=meta["timestamp"],
                metadata=json.loads(meta.get("extra", "{}")),
            )
            score = (vec_sim * 0.7 + graph_sim * 0.3) * (0.8 + item.importance * 0.4)
            item.metadata = {**item.metadata, "score": score}
            items.append(item)
        return items

    def find_path(self, src: str, dst: str) -> list[str]:
        """
        两跳/多跳推理：返回实体路径，查不到返回空列表而不是抛异常
        NetworkXNoPath = 两节点间无路；NodeNotFound = 节点没记录
        """
        try:
            return nx.shortest_path(self.graph, src, dst)
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def forget(
        self, strategy: str = "low_importance", threshold: float = 0.1, **kwargs
    ) -> int:
        """删除 importance < threshold 的事实，同时清掉图里的孤立节点。"""
        if strategy != "low_importance":
            return 0
        user_id = kwargs.get("user_id")
        res = self.cllection.get(where={"user_id": user_id} if user_id else None)
        to_delete = [
            (mid, meta)
            for mid, meta in zip(res["ids"], res["metadatas"])
            if float(meta["importance"]) < threshold
        ]
        if not to_delete:
            return 0
        ids = [mid for mid, _ in to_delete]
        self.cllection.delete(ids=ids)
        # 简单清理：删掉不再被任何事实引用的孤立节点
        conn = sqlite3.connect(self.db_path)
        conn.executemany(
            "DELETE FROM edges WHERE src=? OR dst=?", [(m, m) for m in ids]
        )
        conn.commit()
        conn.close()
        self.graph.clear()
        self._load_graph()
        return len(ids)


if __name__ == "__main__":
    mem = SemanticMemory(
        chroma_path="/tmp/sem_demo/chroma", db_path="/tmp/sem_demo/graph.db"
    )

    # 加三条实体关系，构成两跳：张三 -> Python -> 编程语言
    mem.add_relation("张三", "擅长", "Python")
    mem.add_relation("Python", "属于", "编程语言")
    mem.add_relation("张三", "偏好", "中文回答")

    # 验收点 1：两跳路径能查到
    print(
        "两跳路径:", mem.find_path("张三", "编程语言")
    )  # ['张三','Python','编程语言']

    # 验收点 2：不存在的关系不崩，返回空列表
    print("不存在路径:", mem.find_path("张三", "量子物理"))  # []

    mem.add(
        MemoryItem(
            content="张三偏好中文回答",
            memory_type="semantic",
            importance=0.9,
            metadata={"user_id": "user-1"},
        )
    )
    print(
        "检索命中:", [i.content for i in mem.retrieve("张三的偏好", user_id="user-1")]
    )
