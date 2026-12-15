"""BaseMemory：三层记忆统一遵守的接口"""

from abc import ABC, abstractmethod
from .item import MemoryItem


class BaseMemory(ABC):
    """抽象基类：定义所有记忆类型必须实现的三个动作。

    用途：让 MemoryManager 用同一套方法操作三种记忆；以后新增记忆类型
    只要实现这三个方法，调度层不用改。
    """

    @abstractmethod
    def add(self, item, MemoryItem) -> str:
        "写入一条记忆，返回memory id"
        ...

    # 问：**kwargs是关键字吗，有什么作用
    @abstractmethod
    def retrieve(self, query: str, limit: int = 5, **kwarg) -> list[MemoryItem]:
        """

        按查询检索，返回按相关度排序的记忆列表。

        **kwargs 用来接收 user_id 等过滤条件；不需要的子类可以直接忽略。
        """
        ...

    @abstractmethod
    def forget(self, strategy: str, **kwargs) -> int:
        """
        根据遗忘策略，返回删除条数
        """
        ...
