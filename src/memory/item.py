"""MemoryItem：所有记忆类型的统一数据结构。"""

from datetime import datetime
from uuid import uuid4
from pydantic import BaseModel, Field


# 问：BaseModel是什么model的base？有什么作用？
class MemoryItem(BaseModel):
    """统一记忆项。
    用途：工作/情景/语义三种记忆都用这一种结构，上层 MemoryManager
    只处理这一种类型，不必关心底层是 cache 还是 chromadb。
    字段：
        id: 唯一标识，默认 uuid4 自动生成，调用方不用传。
        content: 记忆正文。
        memory_type: working / episodic / semantic 三选一。
        importance: 重要性 0-1，贯穿写入、检索、整合、遗忘四个环节。
            ge=0, le=1 让 Pydantic 在构造时拦截越界值。
        timestamp: ISO 格式时间戳，供时间近因性衰减计算用。
        metadata: 附加信息（user_id / session_id / event_type 等）。
    """

    # 问：Field是什么类？有什么作用？
    # 问：ge和le是什么单词缩写？什么意思？
    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    memory_type: str
    importance: float = Field(default=0.5, ge=0, le=1)
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = Field(default_factory=dict)


if __name__ == "__main__":
    # 最小示例：id 和 timestamp 自动生成
    m = MemoryItem(content="用户偏好中文回答", memory_type="semantic", importance=0.8)
    print(m.id, m.timestamp, m.importance)

    # 验收点：importance 越界必须被拦下
    from pydantic import ValidationError

    try:
        MemoryItem(content="x", memory_type="semantic", importance=1.5)
    except ValidationError:
        print("OK: importance=1.5 被拦截")
    else:
        print("FAIL: 越界值没被拦截")
