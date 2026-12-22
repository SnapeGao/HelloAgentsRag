# 记忆系统设计（对齐 hello-agents 第八章）

> 目标：按教程的四层记忆思想，做一套能写进简历、能跑通、不引入重型服务的记忆系统。
> 分工：本文档给出设计与验收标准，代码按文档逐节落地。
> 前提：Python 3.12（conda 环境）；下列新包均兼容 3.11+。
>
> **2026-12-22 状态：已落地。** 实现在 `src/memory/`（`base` / `item` / `working` / `episodic` /
> `semantic` / `manager` / `tool` 七个文件），依赖已进 `requirements.txt`。本文的安装步骤、
> 实施顺序、验收清单保留作设计依据与回归验证清单。

---

## 一、设计取舍（先读，决定后面装什么）

教程的设计精髓有四点，全部保留：

| 保留的设计 | 体现在哪 |
| --- | --- |
| `MemoryItem` 标准化记忆项 | 所有记忆统一数据结构，字段含 id/content/type/importance/timestamp/metadata |
| `MemoryManager` 统一调度 | 上层只调一个入口，由它分发到具体记忆类型 |
| 工具化接入 Agent | 做成 LangGraph 的 `@tool`，注册给 ReAct / Supervisor 图 |
| 生命周期：写入→检索→整合→遗忘 | TTL、重要性权重、`consolidate`、`forget` 全部实现 |

存储后端做三处替换，理由如下：

| 教程用的 | 本方案用 | 理由 |
| --- | --- | --- |
| 手写 TTL 清理 + TF-IDF | `cachetools.TTLCache` + 已有 `rank_bm25/jieba` | 成熟包替代手写过期逻辑，少写 60 行还更稳 |
| Qdrant（外部服务） | `chromadb` 嵌入式 | 自带 metadata 过滤（按 user_id / type 筛）、持久化、collection 隔离；不用起服务 |
| Neo4j（外部服务）+ spaCy | `networkx` + LLM 抽取实体 | 纯 Python 图，无需 Docker；spaCy 中文模型重且分词一般，改用项目现有的 ChatOpenAI 抽实体 |
| CLIP / CLAP 感知记忆 | **砍掉** | 本项目是纯文本 RAG，没有图像/音频输入。硬加等于为了炫技背运维包袱 |

一句话：三层记忆（工作/情景/语义），三个新包，零外部服务。

---

## 二、安装清单（✅ 已并入 requirements.txt，无需手动安装）

```bash
pip install cachetools==8.0.5 chromadb==1.5.9 networkx==3.7
```

三个包的用途（后面有最小示例）：

| 包 | 用途 | 对应教程模块 |
| --- | --- | --- |
| `cachetools` | 工作记忆的 TTL 缓存，超时/超容量自动淘汰 | `WorkingMemory._expire_old_memories()` |
| `chromadb` | 情景记忆 + 语义记忆的向量存储，带 metadata 过滤 | `QdrantVectorStore` |
| `networkx` | 语义记忆的实体关系图，纯 Python | `Neo4jGraphStore` |

**复用已有，不要重复装**：`pydantic`（MemoryItem）、`sqlite3`（标准库，结构化持久化）、`langchain-openai`（embeddings）、`rank_bm25` + `jieba`（关键词检索）、`faiss-cpu`（RAG 文档库，与记忆库职责不同）。

**一个坑先说**：`chromadb` 默认 embedding 是本地 ONNX 模型（all-MiniLM-L6-v2），首次调用会下载约 90MB，国内网络可能卡。两个选择：
- 省事：配好 HF 镜像再跑；
- 一致：写自定义 EmbeddingFunction 复用项目现有的 `OpenAIEmbeddings`（进阶，S4 再做）。

建议第一版先用默认，跑通再换。

---

## 三、三个包的用法（用途 + 参数 + 最小示例）

### 1. `cachetools.TTLCache` —— 工作记忆

**用途**：带过期时间的 LRU 缓存。`maxsize` 是容量上限，`ttl` 是存活秒数；任一条件触发都会自动淘汰旧条目。正好对应教程的 `working_memory_capacity=50`、`working_memory_ttl=60分钟`。

```python
from cachetools import TTLCache

# maxsize=50：最多存 50 条，超过按 LRU 淘汰（教程的容量上限）
# ttl=3600：每条活 3600 秒 = 60 分钟，到期自动消失（教程的 TTL）
cache = TTLCache(maxsize=50, ttl=3600)

cache["user-1"] = {"content": "用户偏好中文回答", "importance": 0.8}
print(cache["user-1"])        # 取值，存在则命中
print(len(cache))             # 当前条数

# 教程还有「按重要性淘汰最低优先级」的逻辑，TTLCache 只做 LRU。
# 补法：写入前若 len(cache) >= 50，自己扫一遍删 importance 最小的那条。
```

### 2. `chromadb.PersistentClient` —— 情景 / 语义记忆的向量库

**用途**：嵌入式向量数据库。`PersistentClient(path=...)` 把数据落盘到指定目录；`get_or_create_collection` 拿一个集合（类似表）；`where` 参数做 metadata 过滤——这是 FAISS 不擅长、记忆系统却必须的能力。

```python
import chromadb

# path：数据库落盘目录，删掉这个目录就等于清空记忆库
client = chromadb.PersistentClient(path="./memory_data/chroma")

# name：集合名，情景/语义记忆各建一个，互不干扰
# metadata={"hnsw:space": "cosine"}：用余弦相似度（教程 QDRANT_DISTANCE=cosine）
col = client.get_or_create_collection(
    name="episodic",
    metadata={"hnsw:space": "cosine"},
)

# add：写入。ids/documents/metadatas 三个列表长度必须一致
col.add(
    ids=["mem-001"],
    documents=["用户完成了 RAG 项目的 S0 阶段"],
    metadatas=[{
        "user_id": "user-1",
        "session_id": "session_20261212",
        "memory_type": "episodic",
        "importance": 0.8,       # 教程的重要性权重，检索时参与排序
        "timestamp": "2026-12-12T22:00:00",
    }],
)

# query：语义检索；where 是 metadata 过滤（FAISS 做不了这个）
res = col.query(
    query_texts=["用户做过什么项目"],
    n_results=5,
    where={"user_id": "user-1"},   # 只查这个用户，实现多用户隔离
)
print(res["documents"][0])         # 命中的文本列表

# delete：遗忘机制用得到，按 id 删
col.delete(ids=["mem-001"])
```

**关键坑**：
- `ids` 必须全局唯一，重复 add 同一个 id 会报错（更新用 `upsert`）。
- `where` 的字段必须在 add 时的 metadatas 里出现过，否则查询报错。
- 每个集合用同一个 embedding 模型，否则向量空间不一致，检索结果乱飞。

### 3. `networkx.DiGraph` —— 语义记忆的实体关系图

**用途**：有向图结构，存「实体 → 关系 → 实体」三元组，替代 Neo4j 做关系推理。纯 Python，无需服务。缺点是进程退出不持久化——解决办法是把边表存进 SQLite，启动时重建。

```python
import networkx as nx

g = nx.DiGraph()  # DiGraph = 有向图；教程的关系是有方向的（用户 → 偏好 → 中文）

# add_edge(起点, 终点, relation=关系)：三个参数构成一条知识
g.add_edge("用户张三", "Python", relation="擅长")
g.add_edge("用户张三", "中文回答", relation="偏好")

# 查某个实体直接连出去的关系（教程 _graph_search 的简化版）
for src, dst, data in g.out_edges("用户张三", data=True):
    print(f"{src} -{data['relation']}-> {dst}")

# 多跳推理：张三擅长 Python，Python 属于编程语言 → 推出张三懂编程语言
path = nx.shortest_path(g, "用户张三", "编程语言")  # 找不到会抛 NetworkXNoPath
```

**关键坑**：
- 找不到路径会抛 `NetworkXNoPath`，必须 try/except，否则用户问一个没记录的事实就崩。
- 持久化：自己写 `list(g.edges(data=True))` 到 SQLite，启动时 `add_edge` 重建，别指望 networkx 自己存盘。

---

## 四、数据结构：MemoryItem（教程的标准化记忆项）

所有记忆类型统一用这一个结构，对应教程 `MemoryItem` 的六个字段：

```python
from pydantic import BaseModel, Field
from datetime import datetime

class MemoryItem(BaseModel):
    """统一记忆项：所有记忆类型的输入输出都用这个结构。"""
    id: str                                    # 唯一标识，uuid4 生成
    content: str                               # 记忆正文
    memory_type: str                           # working / episodic / semantic
    importance: float = Field(ge=0, le=1)      # 重要性 0-1，贯穿写入/检索/整合/遗忘
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    metadata: dict = Field(default_factory=dict)  # user_id / session_id / event_type 等
```

**`importance` 是教程的核心机制**：写入时记录，检索时按 `0.8 + importance * 0.4` 加权，整合时作阈值（>0.7 才从工作记忆升为情景记忆），遗忘时作判断依据（<0.1 删除）。一个字段串起整个生命周期。

---

## 五、三层记忆的接口设计

```python
# 统一接口，三个实现类都遵守（对应教程 BaseMemory）
class BaseMemory:
    def add(self, item: MemoryItem) -> str: ...          # 返回 memory_id
    def retrieve(self, query: str, limit: int = 5, **kwargs) -> list[MemoryItem]: ...
    def forget(self, strategy: str, **kwargs) -> int: ...  # 返回删除条数

# 三个实现：
# WorkingMemory  — cachetools.TTLCache，纯内存，会话级，不持久化
# EpisodicMemory — chromadb 集合 + SQLite 事件表，长期，按时间近因性加权
# SemanticMemory — chromadb 集合 + networkx 图，长期事实与偏好
```

检索评分沿用教程公式，简化实现：

```python
# 情景记忆：(向量相似度 × 0.8 + 时间近因性 × 0.2) × (0.8 + importance × 0.4)
# 语义记忆：(向量相似度 × 0.7 + 图相似度 × 0.3) × (0.8 + importance × 0.4)
# 时间近因性用教程的指数衰减：exp(-0.1 * age_hours / 24)，最低保留 0.1
```

---

## 六、MemoryManager 与工具化接入

```python
from langchain_core.tools import tool

class MemoryManager:
    """统一调度：上层只认这个类，不关心底层是 cache 还是 chroma。"""
    def __init__(self, user_id: str = "default_user"):
        self.user_id = user_id
        self.memories = {
            "working": WorkingMemory(),    # TTL 50 条 / 60 分钟
            "episodic": EpisodicMemory(),  # chroma + sqlite
            "semantic": SemanticMemory(),  # chroma + networkx
        }

    def add(self, content: str, memory_type: str, importance: float = 0.5) -> str:
        item = MemoryItem(id=str(uuid4()), content=content,
                          memory_type=memory_type, importance=importance)
        return self.memories[memory_type].add(item)

    def retrieve(self, query: str, memory_types: list[str]) -> list[MemoryItem]:
        # 分发到指定类型，合并后按 score 排序，取 Top-K
        ...

@tool
def memory_tool(action: str, content: str = "", query: str = "",
                memory_type: str = "working", importance: float = 0.5) -> str:
    """记忆工具：存储或检索长期信息。
    action 取 add / search / consolidate / forget。
    """
    manager = get_manager()  # 全局单例，别每次新建（会重复加载 chroma）
    if action == "add":
        return manager.add(content, memory_type, importance)
    elif action == "search":
        return "\n".join(m.content for m in manager.retrieve(query, [memory_type]))
    ...
```

接入方式：把 `memory_tool` 注册进现有的 ReAct 图（`src/graphs/react.py` 的 `bind_tools` 列表）和 Supervisor 的 researcher 工具列表。教程强调「记忆做成工具而不是新 Agent」，这一点照搬。

---

## 七、文件结构（在原项目上增量加，不重构现有代码）

```
src/
├── memory/                    # 新建：整个记忆系统
│   ├── __init__.py
│   ├── item.py                # MemoryItem 数据结构
│   ├── base.py                # BaseMemory 接口
│   ├── working.py             # WorkingMemory（cachetools）
│   ├── episodic.py            # EpisodicMemory（chromadb + sqlite）
│   ├── semantic.py            # SemanticMemory（chromadb + networkx）
│   ├── manager.py             # MemoryManager 统一调度
│   └── tool.py                # memory_tool，LangGraph @tool
├── graphs/react.py            # 改：bind_tools 列表加 memory_tool
└── graphs/supervisor.py       # 改：researcher 工具列表加 memory_tool
```

`memory_data/` 要加进 `.gitignore`（chroma 数据和 sqlite 都是运行时生成，可重建）。

---

## 八、实施顺序（按这个顺序做，每步能单独验证）

1. **装包**：执行第二节的三行 pip 命令。
2. **数据结构**：写 `item.py` + `base.py`，验证 `MemoryItem(importance=1.5)` 能被 Pydantic 拦下。
3. **工作记忆**：写 `working.py`，验证放 3 条、ttl 设 1 秒、等 2 秒后全没了。
4. **情景记忆**：写 `episodic.py`，写入 2 条不同 user_id，验证 `where` 过滤只返回目标用户的。
5. **语义记忆**：写 `semantic.py`，加 3 条实体关系，验证两跳路径能查到、不存在的关系不崩。
6. **管理器 + 工具**：写 `manager.py` + `tool.py`，单独调 `memory_tool.invoke(...)` 验证。
7. **接入图**：改 `react.py` / `supervisor.py` 的工具列表，跑一次端到端问答。

前 5 步都是独立模块，任何一步卡住不影响其他步。

---

## 九、验收标准

- [ ] `pip list` 能看到三个包的固定版本；`requirements.txt` 已更新（用 `==`）。
- [ ] `MemoryItem(importance=1.5)` 抛 `ValidationError`。
- [ ] 工作记忆：ttl=1 秒，等 2 秒后 `len(cache)==0`。
- [ ] 情景记忆：两个 user_id 各写一条，查询只返回目标用户的。
- [ ] 语义记忆：两跳关系能查到；查不存在的关系时捕获 `NetworkXNoPath` 不崩。
- [ ] `consolidate`：importance=0.8 的工作记忆能升到情景记忆，0.3 的不能。
- [ ] `forget`：删除 importance<0.1 的记忆，返回删除条数。
- [ ] 端到端：ReAct 图里问「之前提到过喜欢什么」，能从记忆里取出偏好。
- [ ] `memory_data/` 已进 `.gitignore`，`git status` 干净。

---

## 十、面试话术（为什么这么设计）

问：「为什么不用 Qdrant / Neo4j？」
答：「教程用的是外部服务，适合教学全景。本项目场景是单进程简历项目，chromadb 嵌入式提供同等的 metadata 过滤能力，networkx 提供轻量图推理，零运维成本。真要上生产、多实例共享时再换 Qdrant + Neo4j，接口层（MemoryManager）不用改。」

问：「为什么保留感知记忆的取舍是砍掉？」
答：「项目输入是纯文本技术文档，没有图像音频。加 CLIP/CLAP 只会增加 200MB 模型下载和推理延迟，不产生业务价值。这是按场景裁剪，不是能力缺失。」

问：「importance 机制解决什么问题？」
答：「记忆不能只按时间排，否则重要的长期偏好会被最新闲聊挤掉。importance 在写入时标注，检索时加权、整合时做阈值、遗忘时做判断，一个字段贯穿生命周期。」
