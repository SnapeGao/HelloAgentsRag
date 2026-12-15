"""WorkingMemory：工作记忆，TTL 缓存，纯内存，会话级，不落盘。"""

from cachetools import TTLCache
from .base import BaseMemory
from .item import MemoryItem


class WorkingMemory(BaseMemory):
    """用 cachetools.TTLCache 实现
    参数：
        capacity: 容量上限，默认 50
        ttl: 存活秒数，默认 3600s 。

    两个淘汰触发条件：
        1. 到期：ttl 秒后自动失效，但注意是惰性的——
           只有调用 len/cache 访问时才真正清理，所以验收要主动调 len()。
        2. 超容量：TTLCache 默认按 LRU 淘汰；教程还要求按 importance
           淘汰最低的，所以 add 里补了 _evict_lowest()。
    """

    def __init__(self, capacity: int = 50, ttl: int = 3600):
        # 问：TTLCache是什么类，有什么作用？
        self._cache: TTLCache[str, MemoryItem] = TTLCache(maxsize=capacity, ttl=ttl)

    # 问：这个函数名是什么意思？
    def _evict_lowest(self) -> None:
        """容量满时删掉 importance 最低的一条，补上 TTLCache 只做 LRU 的缺口。"""
        if not self._cache:
            return
        victim = min(self._cache, key=lambda k: self._cache[k].importance)
        del self._cache[victim]

    def add(self, item: MemoryItem) -> str:
        # 问：先腾位置再写入，避免 TTLCache 自己按 LRU 淘汰掉重要记忆，这是什么意思？
        if len(self._cache) >= self._cache.maxsize:
            self._evict_lowest()
        self._cache[item.id] = item
        return item.id

    def retrieve(self, query: str, limit: int = 5, **kwarg) -> list[MemoryItem]:
        """工作记忆没有向量索引，用子串匹配即可，按 importance 降序返回。

        **kwargs 在这里被忽略（比如 Manager 传来的 user_id），
        因为工作记忆是单会话内存，不做多用户过滤。
        """
        #
        q = query.lower().strip()
        hits = [it for it in self._cache.values() if q in it.content.lower()]
        hits.sort(key=lambda it: it.importance, reverse=True)
        return hits[:limit]

    def drain(self, threshold: float) -> list[MemoryItem]:
        """
        整合用：取出并移除 importance >= threshold 的记忆，交给情景记忆。
        单独做一个方法，避免 MemoryManager 直接碰 _cache 私有属性。
        """
        promoted = [it for it in self._cache.values() if it.importance >= threshold]
        for it in promoted:
            del self._cache[it.id]
        return promoted

    def forget(
        self, strategy: str = "low_importance", threshold: float = 0.1, **kwargs
    ) -> int:
        """删除 importance < threshold 的记忆，返回删除条数。"""
        if strategy != "low_importance":
            return 0
        victims = [k for k, it in self._cache.items() if it.importance < threshold]
        for k in victims:
            del self._cache[k]
        return len(victims)


if __name__ == "__main__":
    # 最小示例 1：基本读写
    wm = WorkingMemory(capacity=10, ttl=60)
    mid = wm.add(
        MemoryItem(content="用户喜欢科幻小说", memory_type="working", importance=0.9)
    )
    print("写入 id:", mid, "| 命中:", len(wm.retrieve("科幻")))

    # 最小示例 2：验收 TTL —— 缩短到 1 秒，等 2 秒后应归零
    import time

    short = WorkingMemory(capacity=10, ttl=1)
    short.add(MemoryItem(content="临时信息", memory_type="working"))
    time.sleep(2)
    print("TTL 后条数:", len(short._cache))  # 期望 0

    # 最小示例 3：整合阈值
    wm.add(MemoryItem(content="重要偏好", memory_type="working", importance=0.8))
    wm.add(MemoryItem(content="随手闲聊", memory_type="working", importance=0.3))
    print("可提升条数:", len(wm.drain(threshold=0.7)))  # 期望 1
