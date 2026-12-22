"""MemoryManager：统一调度入口，上层只认这个类，不关心底层存哪"""

from .episodic import EpisodicMemory
from .semantic import SemanticMemory
from .working import WorkingMemory


class MemoryManager:
    """MemoryManager，但只管三层，不含感知记忆。

    参数：
        user_id: 注入每条记忆的 metadata，实现多用户隔离。

    四个动作：
        add / retrieve / consolidate / forget，
        写入 → 检索 → 整合 → 遗忘 完整生命周期
    """

    def __init__(self, user_id: str = "default_user") -> None:
        self.user_id = user_id
        self.memories = {
            "working": WorkingMemory(),
            "episodic": EpisodicMemory(),
            "semantic": SemanticMemory(),
        }

    def add(
        self,
        content: str,
        memory_type: str = "working",
        importance: float = 0.5,
        **metadata,
    ) -> str:
        """写入记忆，返回 id metadata 里可带 session_id / event_type 等"""
        if memory_type not in self.memories:
            raise ValueError(f"未知记忆类型: {memory_type}")
        from .item import MemoryItem

        item = MemoryItem(
            content=content,
            memory_type=memory_type,
            importance=importance,
            metadata={"user_id": self.user_id, **metadata},
        )
        return self.memories[memory_type].add(item)

    def retrieve(
        self, query: str, memory_types: list[str] | None = None, limit: int = 5
    ):
        """
        跨记忆类型检索：分发 → 合并 → 按 score 统一排序 → 取 Top-K
        每层都把 score 写进 item.metadata['score']，这里按它排序
        """
        # memory_types 为 None/空列表时，靠 Python 的 or 短路回退到全部三层：
        #   None 是假值 → 取右边 list(self.memories)
        #   self.memories 是 {"working":..., "episodic":..., "semantic":...}
        #   list(字典) 得到键列表 ["working","episodic","semantic"]
        # 于是下面的 for 遍历三层，结果合并、按 score 排序、取 Top-K。
        # 调用方 tool.py 的 search 分支正是传 None 来触发这个"搜全部"行为；
        # 若传 ["semantic"]，左边为真值保持不变，就只搜语义记忆这一层。
        types = memory_types or list(self.memories)
        pool = []
        for t in types:
            if t not in self.memories:
                continue
            pool.extend(
                self.memories[t].retrieve(query, limit=limit, user_id=self.user_id)
            )
        pool.sort(key=lambda it: it.metadata.get("score", it.importance), reverse=True)
        return pool[:limit]

    def consolidate(self, threshold: float = 0.7) -> int:
        """
        整合：把工作记忆里 importance >= threshold 的提升为情景记忆
        """
        promoted = self.memories["working"].drain(threshold)
        for item in promoted:
            self.memories["episodic"].add(item)
        return len(promoted)

    def forget(self, strategy: str = "low_importance", threshold: float = 0.1) -> int:
        """遗忘：通知三层各删各的，返回总删除条数。"""
        total = 0
        for men in self.memories.values():
            total += men.forget(
                strategy=strategy, threshold=threshold, user_id=self.user_id
            )
        return total


_managers: dict[str, MemoryManager] = {}


def get_manager(user_id: str = "default_user") -> MemoryManager:
    """按 user_id 取记忆管理器，同一 user_id 复用同一实例。

    工具函数里必须用它，不要直接 MemoryManager()——后者每次都会新建
    chromadb 客户端与 networkx 图，连接数与内存随调用线性增长。

    坑：早期实现是「全局唯一单例 + 首个 user_id 生效」，第二个 user_id
    传进来会被静默忽略，记忆串到别人名下。现在按 user_id 分别缓存，
    多用户隔离才真正成立。
    """
    if user_id not in _managers:
        _managers[user_id] = MemoryManager(user_id=user_id)
    return _managers[user_id]


if __name__ == "__main__":
    mgr = MemoryManager(user_id="user-1")
    mgr.add("用户是计算机从业者，正在转行 AI Agent 开发", "working", importance=0.9)
    mgr.add("用户偏好中文回答", "semantic", importance=0.8)

    print("整合提升条数:", mgr.consolidate())  # 期望 1（0.9 那条）
    print("检索结果:", [i.content for i in mgr.retrieve("用户的背景", limit=3)])
    print("遗忘条数:", mgr.forget(threshold=0.1))
