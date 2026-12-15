# 教学框架 vs 工程框架：8 章 RAG 结构对照

> 来源：hello-agents 第 8 章 8.3 之后（8.3.1 ~ 8.5）。
> 目的：回答三个问题——他的代码结构好在哪 / 该不该靠过去 / 图里哪些我们已实现。

---

## 一、结论先行

1. **不要退回教学框架。** 他的"好读"来自把复杂度藏进 `execute("ask", ...)` 字符串派发，
   是教学取舍，不是工程优点。你的按职责分文件结构（graph/retriever/ingest/agent/cli）更接近生产。
2. **有一处你反超他：重排。** 原文自己写明没有独立 reranker，只是「去重后按 score 降序」。
   你用的是百炼 qwen3-rerank 真精排。别被图的外观骗了。
3. **该拿的是能力点，不是结构。** HyDE / MQE / 查询路由 / 在线答案校验 / 元数据提取——
   这 5 个都能用 LangGraph 节点实现，不必 adopted 他的 `RAGTool.execute` 那一套。

---

## 二、他的代码结构（8.3 之后的真实样子）

### 2.1 架构口号：五层七步

```
用户层   RAGTool 统一接口（一个 execute 派发所有动作）
应用层   智能问答 / 搜索 / 管理
处理层   文档解析 / 分块 / 向量化
存储层   向量数据库(Qdrant) / 文档存储
基础层   嵌入模型 / LLM / 数据库
```

分层思想本身是对的——每层可独立替换（嵌入从 sentence-transformers 换百炼不影响上层）。
**但落地方式有问题**：五层全塞进一个大 `RAGTool` 类，靠 `execute(action, **kwargs)` 的字符串分支调度。

### 2.2 8.3 之后出现的类与方法

| 类 | 方法 | 作用 |
|---|---|---|
| `RAGTool` | `__init__` / `create_rag_pipeline` | 统一入口，内部按 action 派发 |
| | `_convert_to_markdown` / `_enhanced_pdf_processing` | 多模态转 Markdown（MarkItDown） |
| | `_get_markitdown_instance` / `_fallback_text_reader` | 读取器 + 兜底 |
| | `_split_paragraphs_with_headings` / `_chunk_paragraphs` | 按 Markdown 标题智能分块 + overlap |
| | `_approx_token_len` / `_is_cjk` | 中英混合 token 估算 |
| | `index_chunks` / `get_text_embedder` / `get_dimension` | 向量化写 Qdrant |
| | `_prompt_mqe(query, n)` | LLM 生成 n 个扩展查询 |
| | `_prompt_hyde(query)` | LLM 生成假设答案段落 |
| | `search_vectors_expanded(...)` | 扩展→检索→合并→Top-K |
| | `embed_query` / `store.search_similar` | 查询向量化 + 相似检索 |
| `PDFLearningAssistant` | `__init__` / `load_document` / `ask` | 组合 RAGTool + MemoryTool |
| | `add_note` / `recall` / `get_stats` / `generate_report` | 记忆与统计 |

### 2.3 他的检索核心（search_vectors_expanded）真实逻辑

```python
expansions = [query]
if enable_mqe:  expansions += _prompt_mqe(query, mqe_expansions)
if enable_hyde: expansions.append(_prompt_hyde(query))

# 每个扩展单独检索 → 按 memory_id 去重、保留最高分 → 按 score 降序 → top_k
# 注意：这里的「重排」只是分数排序，没有 reranker 模型
```

---

## 三、"他更易读"的真相拆解

你觉得他好读，是因为三件事，**没有一件需要你改结构**：

| 他好读的原因 | 本质 | 你的对应物 |
|---|---|---|
| 五层七步分层图 | 概念分层，不等于代码分层 | 你已按文件分层，更彻底 |
| `enable_mqe / enable_hyde` 参数开关 | 能力做成可配置项 | 你刚写的 prompt 版本开关，同一个思路 |
| `_prompt_xxx` 命名 + 单一职责小函数 | 好命名习惯 | 你的 `rewrite/retrieve/generate/_rerank` 同类 |

**他的坏处（工程视角）**：
- `execute("ask", enable_mqe=True)` 字符串派发 → 拼错 action 名运行时才炸，IDE 无补全、类型检查失效。
- 一个类承担文档解析 + 分块 + 向量化 + 检索 + 问答 + 记忆 → 违反单一职责。
- `rag_namespace` / `where` 过滤是 Qdrant 专属，绑死向量库。

---

## 四、图中结构：我们已实现 / 未实现

### 4.1 查询与生成流程

| 图中节点 | 状态 | 我们的对应物 |
|---|---|---|
| 用户查询 | ✅ | cli.py `input()` / 门面 `ask()` |
| 查询类型判断（知识/闲聊路由） | ❌ | 未做——所有问题进同一条链 |
| 假设性文档 HyDE | ❌ | 未做 |
| 多查询扩展 MQE | ❌ | 未做 |
| 直接查询 | ✅ | `rewrite` 后直接 `retrieve` |
| 查询向量化 | ✅ | `retriever.py` embeddings + `vector_retriever` |
| 向量相似度搜索 | ✅ | FAISS（且加了 BM25 双路） |
| 候选文档重排 | ✅ 更强 | 百炼 qwen3-rerank（他只有分数排序） |
| Top-K 文档片段 | ✅ | top-4（评估口径 top-3） |
| 智能上下文构建 | ✅ | `retrieve` 拼 `【出处：id】` context |
| HelloAgents LLM 生成 | ✅ | `generate` 节点 |
| 答案后处理与校验 | ❌ | 离线评估有 faithfulness，生成链路上没有在线校验 |
| 返回最终答案 | ✅ | `messages[-1]` / `agent.ask()` |

### 4.2 数据处理流程

| 图中节点 | 状态 | 我们的对应物 |
|---|---|---|
| 原始文档 | ✅ | epub + 教程 md |
| 文档预处理 | ✅ | `load_books` / `load_documents` |
| 智能分块 | ⚠️ 部分 | 有 RecursiveCharacterTextSplitter + overlap 50 + 空壳过滤 + CJK 清洗；但没有按标题层级语义分块 |
| 元数据提取 | ⚠️ 部分 | 只有 `source` + `id`；没有 LLM 提取标题/摘要/关键词 |
| 构建可检索单元 | ✅ | chunk + metadata['id'] |
| 统一嵌入模型 | ✅ | `build_embeddings` 全/增量共用，防参数漂移 |
| 向量化 | ✅ | embed → FAISS |
| Qdrant 向量数据库 | ⚠️ 替换 | 用 FAISS 本地库，功能等价、零服务依赖 |

---

## 五、工程框架能实现哪些（他教学框架有的能力）

**全部能实现，且多数已实现。** 教学框架不是能力上限，只是实现方式选择。

| 他的能力 | 用你的工程框架怎么落 | 优先级 |
|---|---|---|
| MQE 多查询扩展 | `rewrite` 节点改成一次产出 N 个 query，检索后并入现有 RRF 融合；开关控制 | 中——直接补 Hit@k，接 PROMPT-ENGINEERING 阶段 3 |
| HyDE 假设文档 | 同上，LLM 先生成假设答案再 embed；可与 MQE 共用扩展框架 | 中——需 A/B 验证，教学版自己也称专业域才明显 |
| 查询类型路由 | LangGraph 条件边：START 后加 `route` 节点判断闲聊/知识问答，闲聊直达 generate 免检索 | 低——省检索成本，不改质量 |
| 在线答案校验 | generate 后加 `grade` 节点做 self-check，不通过重试一次；复用已有 judge prompt | 中——把离线 faithfulness 挪到线上 |
| 元数据提取 | ingest 时 LLM 给每个 chunk 打标题/关键词，写进 metadata 供 BM25 加权 | 低——成本高质量收益不确定 |
| MarkItDown 多模态 | 只在需要 PDF/图片/OCR 时引入；当前语料 md+epub 已够 | 低——不为用而用 |
| 记忆分层（情景/语义） | 你已有 SqliteSaver 对话记忆；分层记忆是另一个课题，非 RAG 主链 | 低 |

---

## 六、可迁移的 3 个好习惯（不改结构就能学）

1. **能力参数化**：把 MQE/HyDE/top_k 做成开关，而不是写死在流程里——和你 prompt 版本开关同思路。
2. **小函数 + `_` 前缀私有**：`_prompt_mqe` / `_prompt_hyde` 一眼知道是内部工具；你的 `_tokenize` / `_rerank` 已是这个风格。
3. **CJK token 估算**：`_approx_token_len` / `_is_cjk` 用于精确控制分块；你的 `chunk_size=500` 是字符数口径，若以后按 token 切可借鉴。

---

## 七、一句话

他的框架是"把 RAG 讲清楚"的教学产物，你的是"把 RAG 做扎实"的工程产物。
**学他的能力清单和命名习惯，别学他的 `execute` 派发结构**——你已经走在前面了。

---

## 八、多模态文档载入：能不能拿来用

**结论：不用。** 三条理由：

| 理由 | 说明 |
|---|---|
| 用不上 | 你的语料是 md + epub，全是文本；教学版那段是给 PDF/Word/PPT/图片/音频准备的 |
| "拿来"=装库，不是抄代码 | `_convert_to_markdown` 本体只有 30 行，真正干活的是微软开源库 `markitdown[all]`；PDF 另走 `_enhanced_pdf_processing`。你自己写的正则去标签已经等价 |
| 你的 loader 更可控 | `load_documents`/`load_books` 带空壳过滤、CJK 清洗、id 稳定——这些是保住 55 题 gold 的关键，markitdown 一概不管 |

教学版支持格式（原文）：PDF / Word / Excel / PowerPoint / JPG / PNG / GIF（OCR）/ MP3 / WAV / M4A（转录）/ TXT / CSV / JSON / XML / HTML / 代码。**OCR 和转录是 markitdown 内部能力，不是教学版自己写的。**

什么时候才值得加：真要支持用户上传 PDF 问答时，单独加一个 `load_pdf` 分支（pypdf 或 markitdown 单格式引入），不动现有主链、不动 chunk id。**现在不为用而用、不擅自装包。**

---

## 九、未实现项落地方案

### 9.1 五项分级：哪些能做，哪些碰不得

| 节点 | 分级 | 判断 |
|---|---|---|
| 按标题层级语义分块 | 🚫 **碰不得** | 重排 chunk id → 55 题 `relevant_chunk_ids` 全部失效 → 评估地基塌了。收益（语义完整）远小于代价 |
| 元数据提取（LLM 打标题/关键词） | ⏸ 缓 | 建库时每个块都调 LLM，成本高、对 Hit@k 收益不确定 |
| 查询路由（知识/闲聊） | 🟢 可做 | 闲聊免检索省钱，不碰评估集；但你的场景几乎全是知识问答，收益偏低 |
| MQE 多查询扩展 | 🟢 **先做** | 直接作用于 Hit@k（你最在意的指标），开关控制、可 A/B，不破坏 0.94 基线 |
| 在线答案校验（self-check） | 🟢 可做 | 把离线 faithfulness 搬到线上，失败重试一次；要防死循环 |

### 9.2 MQE：完整代码（追加到 `src/retriever.py`，不覆盖任何原函数）

```python
# ========== MQE 多查询扩展（增量追加，不改原检索函数）==========
# 用途：把一个问题改写成 n 个等价问法，各检索一轮，结果并进同一候选池，
#       再交给原来的 rerank 精排。目的：用词不同也能命中，补 Hit@k。
# 为什么新增函数而不是改 invoke_ranked：
#   1) 不破坏现有基线（Hit@3=0.94），A/B 时可随时切回；
#   2) 增量开发——在原文件追加，不覆盖、不起新文件。
# 成本：每轮多 1 次 LLM（生成改写）+ n 次向量检索 + n 次 BM25；
#       rerank 仍只对融合后的 top-10 做一次，不会翻倍。

_mqe_llm = ChatOpenAI(                       # ChatOpenAI 已在文件顶部 import，无需新增 import
    model=os.environ["LLM_MODEL_ID"],        # 与 graph.py 的 llm 同参数，保证改写风格可比
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)

def _expand_query(query: str, n: int = 2) -> list[str]:
    """
    把 1 个问题扩展成 n+1 个查询（原查询 + n 个改写）。
    参数：
        query: 原始问题（来自 graph.rewrite 的独立问题）
        n:     改写数量，默认 2——太多会稀释候选池、拉高成本
    返回：
        list[str]，第 0 个永远是原查询：即使改写全错，检索也不劣于基线。
    坑：
        - prompt 要求「每行一个、只输出问题」，便于按行切分；
        - LLM 失败必须兜底只返回原查询，绝不能让检索链路崩掉；
        - 这里调 LLM 是计费的，A/B 时留意成本。
    """
    prompt = (
        "你是检索查询扩展助手。把用户问题改写成语义等价的多种问法，"
        "用于检索同一个知识点。要求：中文、简短、每行一个、只输出改写后的问题、"
        f"不要编号不要解释。原始问题：{query}\n请给出{n}个改写："
    )
    try:
        resp = _mqe_llm.invoke(prompt)
        lines = [ln.strip("- \t。.") for ln in str(resp.content).splitlines()]
        extra = [ln for ln in lines if ln][:n]
    except Exception as e:
        print(f"[MQE 降级] {type(e).__name__}: {e} → 只用原查询")
        extra = []
    return [query] + extra

# 把下面这个方法「追加」进 HybridRetriever 类体内（放在 invoke_ranked 之后）：
    def invoke_ranked_mqe(self, query: str, top_n: int = 10, n: int = 2) -> list[Document]:
        """
        MQE 版检索：多查询各召回一轮 → 二次 RRF 融合 → rerank 精排。
        参数：
            query:  原始问题
            top_n:  返回条数（评估时传 10，一次拿满再本地切 k）
            n:      改写数量，默认 2
        返回：
            list[Document]，按 rerank 相关性降序。
        坑：
            - 二次融合用 _rrf_fuse(lists)：lists 里每个元素已经是「一条 query 的已排序结果」，
              RRF 只认排名，跨 query 合并天然去重；
            - rerank 必须用「原 query」而不是改写句，否则会被改写带偏；
            - 这个方法与 invoke_ranked 并存——A/B 时按环境变量选一个，不改调用方。
        最小示例：
            ranked = retriever.invoke_ranked_mqe("ReAct的核心循环是怎样的？", top_n=10)
        """
        queries = _expand_query(query, n)
        lists = []
        for q in queries:
            vec = vector_retriever.invoke(q)
            bm25_docs = _bm25_topk(q, 10)
            lists.append(_rrf_fuse([vec, bm25_docs]))
        fused = _rrf_fuse(lists)[:10]
        k = min(top_n, len(fused))
        try:
            return _rerank(query, fused, top_n=k)
        except Exception as e:
            print(f"[rerank 降级] {type(e).__name__}: {e} → 回退 RRF top-{k}")
            return fused[:k]
```

### 9.3 A/B 接法（在 `test/t01.py` 的多 k 评估处）

```python
import os
USE_MQE = os.environ.get("USE_MQE", "0") == "1"   # 默认关：不跑 A/B 时行为与基线完全一致
ranked = (retriever.invoke_ranked_mqe(q, top_n=10) if USE_MQE
          else retriever.invoke_ranked(q, top_n=10))
# 用法：先跑一遍不设 USE_MQE 记基线，再 USE_MQE=1 跑一遍。
# 判据：Hit@3 不下降、Recall@10 上升 → 保留；Hit@3 下降 → 关掉，别硬上。
```

### 9.4 查询路由（可选，改动 3 处）

在 `graph.py` 的 `RagState` 加 `route: str`；新增 `route` 节点用 `llm` 判断 `chat`/`rag`；
边改成 `START → route`，条件边 `{"rag": "rewrite", "chat": "generate"}`。
**必须同时把 `generate` 里的 `state["context"]` 改成 `state.get("context", "")`**，
否则闲聊直连时没有 context 会 KeyError。
代价：每轮多 1 次 LLM 判断；你的场景几乎全是知识问答，收益偏低，排最后做。

### 9.5 在线答案校验（可选）

`generate` 后加 `grade` 节点：把问题 + 资料 + 答案送 judge LLM，输出 pass/fail；
fail 则带着"上次答案不够忠实"重生成一次，**最多重试 1 次**（用 state 里的 `retry: int` 计数，
防止死循环）。复用 `t01.py` 的 faithfulness judge prompt，不用重写。
代价：每次生成多 1 次 judge 调用，失败时再多 1 次生成。

---

## 十、落地顺序

**先做 MQE 并 A/B；路由和在线校验排后面。**
按标题分块单列第十一节——它不是"碰不得"，是要换一条不破坏评估的路来做。

---

## 十一、按标题语义分块：为体验而做，双库并存

### 11.1 纠正上轮的判断

上轮说"碰不得"太绝对。准确说法：它碰不得的是**评估 gold**（chunk id 重排 → 55 题标注失效），
不是代码、不是系统功能。既然目标是**使用体验**，就另开一条路——不动老库，建新库对比。

### 11.2 你的语料实测（2026-12-12）

| 指标 | 数值 | 含义 |
|---|---|---|
| 教程 md 文件 | 22 个 | 有规范 `#/##/###` 标题 |
| `##` / `###` 标题 | 240 / 341 | 标题密度足够，语义边界清晰 |
| 语义段落（≥50字） | 488 个 | 小节中位数 **1079 字**，90 分位 3657，最大 9149 |
| 超过 500 字的段落 | 相当多 | **按标题切完必须二次切块**——教学版不是"切一刀就完事" |
| epub 书块 | 无 `#` 标题 | 用 `【第X章】`,标题解析对书无效，需降级 |

结论：标题的价值不在"切块边界"（段落太长还得切），在**给每个块带上真实章节路径**。

### 11.3 体验提升诚实评估

| 维度 | 提升 | 说明 |
|---|---|---|
| 出处可读性 | **大（质变）** | `docs/第8章.md#123` → `8.3 记忆 > 8.3.5 高级检索 > MQE`，每次回答都受益 |
| 答案主题纯度 | 中 | 同标题内容聚一块，不跨节混杂；overlap=50 已部分缓解 |
| Hit@k | 小甚至负 | 已 0.94 天花板；标题对"问题词命中块"帮助有限 |
| 覆盖 | 一半 | epub 书无 `#` 标题，享受不到 |

**定位：体验层打磨，不是检索层飞跃。值得学，但别期待回答质量上一个台阶。**

### 11.4 双库方案：老库不动，新库实验

核心：**同一个向量库目录换成新路径**，id 和 gold 全部隔离。

- 老库 `faiss_index/` —— 现有系统、评估、55 题 gold，一个字不动；
- 新库 `faiss_index_byheading/` —— 标题分块实验，只用来看体验；
- 切换：`retriever.py` 的 `DB_PATH` 改成读环境变量，默认仍是老库。

### 11.5 完整代码（追加，不改任何现有函数）

```python
# ===== 追加到 src/ingest.py：标题语义分块 + 双库建库 =====
# 用途：按 Markdown 标题层级给每个块打上真实章节路径，改善出处可读性。
# 为什么追加而不是改 split_documents：老函数产出的 id 是评估地基，
#   改它 = 55 题 gold 全废。新函数产出独立库，两者并存。
# 成本：新库要重新 embed 全库（计费）；建议先用 --all 的思路只跑教程验证体验。

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")   # 匹配 #/##/### 标题行

def parse_heading_path(text: str) -> list[tuple[int, str, str]]:
    """
    解析 Markdown，返回每个语义段的 (标题路径, 正文, 该段在全文的字符位置)。
    参数 text: 整篇 md 正文。
    返回 list，元素为 (heading_path, body, start_pos)。
    坑：
      - 标题栈：遇到新标题时弹掉「层级 >= 当前」的所有项，只留上级——
        否则 "8.3 > 8.3.1 > 8.3.2" 会错误累积；
      - 标题行本身不进正文（已在 path 里），避免重复 embed；
      - 返回字符位置是为了后面复用现有 split_documents 的编号规则。
    """
    stack: list[tuple[int, str]] = []       # [(层级, 标题文字)]
    segments: list[tuple[str, str]] = []    # [(路径, 正文)]
    buf: list[str] = []

    def flush():
        if not buf:
            return
        body = "\n".join(buf).strip()
        if body:
            segments.append((" > ".join(h for _, h in stack) or "正文", body))
        buf.clear()

    for line in text.splitlines():
        m = HEADING_RE.match(line.strip())
        if m:
            flush()                              # 新标题：先结算上一段
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()                      # 弹掉同级及更深，保留上级链
            stack.append((level, m.group(2).strip()))
        else:
            buf.append(line)
    flush()
    return segments

def split_documents_by_heading(docs: list[Document]) -> list[Document]:
    """
    标题语义分块：每个语义段单独切块，块 metadata 带 heading_path。
    参数 docs: load_documents 产出的整篇文档。
    返回切块列表，id 规则与老库一致（source#n），但存在独立库所以不冲突。
    坑：
      - 只对 md 生效；书块（source 带 CNbook_data）无 # 标题，
        parse 会返回单段"正文"，等价于普通切块——自动降级，不用特判；
      - 二次切块复用 RecursiveCharacterTextSplitter，参数与老库完全相同，
        这样两库唯一变量就是"标题边界"，对比才公平；
      - heading_path 只写进 metadata，不拼进 page_content——
        拼进去会稀释正文语义（实测命中率反降），只用于出处展示。
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )
    out: list[Document] = []
    for d in docs:
        src = d.metadata["source"]
        counter = 0
        for path, body in parse_heading_path(d.page_content):
            for piece in splitter.split_text(body):
                out.append(Document(
                    page_content=piece,
                    metadata={
                        "source": src,
                        "id": f"{src}#{counter}",
                        "heading_path": path,     # 新增：给 generate 展示用
                    },
                ))
                counter += 1
    return out

def build_heading_index():
    """建标题分块库到 faiss_index_byheading/，不碰老库 faiss_index/。"""
    files = collect_files(REPO_ROOT)
    docs = load_documents(files, REPO_ROOT)
    chunks = split_documents_by_heading(docs)
    db = FAISS.from_documents(chunks, build_embeddings())   # 全量 embed，计费
    db.save_local("faiss_index_byheading")
    print(f"标题库已建：{len(docs)} 篇 → {len(chunks)} 块 → faiss_index_byheading/")

# ===== 改 cli.py 的 __main__ 或加一个开关，二选一切库 =====
# 方式A（临时体验，不改代码）：改 retriever.py 一行
#   DB_PATH = os.environ.get("RAG_INDEX_DIR", "faiss_index")
#   然后 RAG_INDEX_DIR=faiss_index_byheading python -m src.cli
# 方式B（代码内切换）：在 cli.py 里 ask() 前设 os.environ["RAG_INDEX_DIR"]=...，
#   但注意 retriever 模块导入时就 load_local 了，必须在 import retriever 之前设。
```

### 11.6 让 generate 用上 heading_path（一处小改）

```python
# graph.py 的 retrieve 节点，把出处从 id 换成章节路径（没路径则回退 id）
f"【出处：{d.metadata.get('heading_path') or d.metadata['id']}】\n{d.page_content}"
# 坑：老库没有 heading_path 字段，用 .get() + or 回退，两库都能跑。
```

### 11.7 体验对比步骤

1. 先记老库基线：随便问 5 个知识题，看答案的【出处】长什么样；
2. 建新库 `python -m src.ingest` 里调 `build_heading_index()`（计费，先跟主人确认）；
3. 切到新库，问同样 5 题，对比出处的可读性和答案是否更聚焦；
4. 体验好就留着新库，不好就删目录——老库和评估全程零影响。

---

## 十二、落地手敲清单：先查询路由，再 MQE

### 12.0 开工前必读：加在哪才生效

| 功能 | 落点 | 为什么 |
|---|---|---|
| 查询路由 | `src/graph.py` 固定 RAG 图 | **你默认跑的是 ReAct 图**（`__main__`→`main_stream`→`react_graph`），
  ReAct 靠模型自己决定调不调检索工具，**天生带路由**；只有固定图是无条件检索，才需要加路由 |
| MQE | `src/retriever.py` | 三张图都通过 `retriever.invoke()` 检索，一处改全链路生效，评估也自动同步 |

**验证路由必须切模式**：`HelloAgentsRAG(mode="rag")` 或直接用 `graph.invoke()`。
继续用默认的 `main_stream`（ReAct）看不到路由效果——不是代码没生效，是走错图了。

---

### 12.1 第一步：查询路由（`src/graph.py`，4 处改动）

**改动 1** — 给 `RagState`（约 L57）加一个字段：

```python
class RagState(TypedDict):
    messages:Annotated[list,add_messages]
    query:str
    context:str
    route:str     # 新增：route 节点产出，rag=查资料 / chat=闲聊直答
```

**改动 2** — 在 `rewrite` 函数**之前**插入新节点：

```python
def route(state:RagState)->dict:
    """节点0：判断用户最后一句是「知识问答」还是「闲聊」。

    返回 dict 必须带 context=""：闲聊分支跳过 retrieve，
    generate 要读 state["context"]，不初始化就 KeyError——这是本功能最大的坑。

    为什么带上最近 3 条消息：多轮里「它怎么样」「再详细点」是承接上文的指代，
    只看最后一句会误判成 chat，把知识问题当闲聊答了。
    """
    recent=state["messages"][-3:]
    history="\n".join(
        f"{'用户' if isinstance(m,HumanMessage) else '助手'}:{m.content}"
        for m in recent
    )
    prompt=(
        "判断用户最后一句话是否需要查知识库才能回答。\n"
        "需要查资料（概念定义、机制原理、教程内容、章节细节）→ 只输出 rag\n"
        "闲聊、问候、感谢、与教程无关的常识 → 只输出 chat\n"
        "注意：'它怎么样''再详细点'这类指代上文的问题，也要输出 rag。\n"
        "只输出 rag 或 chat 一个词，不要解释。\n\n"
        + history
    )
    resp=llm.invoke(prompt)
    # 兜底判成 rag：宁可多检索一次，也别把知识问题当闲聊裸答
    decision="chat" if "chat" in str(resp.content).lower() else "rag"
    return {"route":decision,"context":""}
```

**改动 3** — 替换 `generate`（约 L112）：

```python
def generate(state:RagState):
    """节点3：知识问答带资料生成；闲聊直答不走资料约束。"""
    if state.get("route")=="chat":
        # 闲聊没有 context，若套用下面的资料约束，模型会对着空资料说"没有提到"
        system="你是 HelloAgents 教程的问答助手。用户在闲聊，友好简洁地回应即可。"
    else:
        system=("你是 HelloAgents 教程的问答助手。\n"
                "规则：只根据资料回答；资料里没有的，说'资料中没有提到'；"
                "每条结论后用 [出处：xxx] 标注来源。\n\n"
                f"资料：\n{state['context']}")
    msgs=[SystemMessage(content=system)]+list(state["messages"])
    resp=llm.invoke(msgs)
    return{"messages":[resp]}
```

**改动 4** — 替换图组装（约 L190-198）：

```python
builder=StateGraph(RagState)
builder.add_node("route", route)          # 新增入口节点
builder.add_node("rewrite", rewrite)
builder.add_node("retrieve", retrieve)
builder.add_node("generate", generate)
builder.add_edge(START, "route")
# 条件边：route() 的返回值必须是下面字典的 key，拼错运行时才报错
builder.add_conditional_edges(
    "route",
    lambda s: s["route"],
    {"rag": "rewrite", "chat": "generate"},   # chat 跳过检索直达生成
)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
```

**验证路由（不装新包、可直接跑，但会计费 1~2 次 LLM）**：

```python
if __name__ == "__main__":
    from src.graph import graph
    for q in ("你好呀", "ReAct 的核心循环是怎样的？"):
        r = graph.invoke(
            {"messages": [("user", q)]},
            config={"configurable": {"thread_id": "route-test"}},
        )
        print(q, "->", r["route"], "|", r["messages"][-1].content[:60])
```
预期：`你好呀 → chat`，`ReAct... → rag`。率不对就调 prompt，别急着改结构。

---

### 12.2 第二步：MQE（`src/retriever.py`，4 处改动）

**开关设计**：默认关，行为与现在**完全一致**；设 `USE_MQE=1` 才启用。
好处是三张图和评估脚本一行都不用改——开关收口在 retriever 内部。

**改动 1** — 顶部 import 区（约 L11 `from langchain_openai import OpenAIEmbeddings` 后）加一行：

```python
from langchain_openai import ChatOpenAI   # MQE 改写查询用，与 graph.py 同一个模型
```

**改动 2** — 在 `class HybridRetriever` **之前**插入：

```python
# ========== MQE 多查询扩展 ==========
# 用途：把 1 个问题扩成多个等价问法，各自检索后合并，缓解"问法与文档用词不一致"的漏检。
_mqe_llm = ChatOpenAI(
    model=os.environ["LLM_MODEL_ID"],
    api_key=SecretStr(os.environ["LLM_API_KEY"]),
    base_url=os.environ["LLM_BASE_URL"],
)

def _expand_query(query: str, n: int = 2) -> list[str]:
    """生成 n 个等价改写；第 0 个永远是原查询——改写全废时也不劣于基线。"""
    prompt = (
        "你是检索查询扩展助手。把用户问题改写成语义等价的多种问法，"
        "用于检索同一个知识点。要求：中文、简短、每行一个、只输出改写后的问题、"
        f"不要编号不要解释。原始问题：{query}\n请给出{n}个改写："
    )
    try:
        resp = _mqe_llm.invoke(prompt)
        extra = [l.strip("- \t。.") for l in str(resp.content).splitlines() if l.strip()][:n]
    except Exception as e:
        # LLM 失败不能拖垮检索，降级成只用原查询
        print(f"[MQE 降级] {type(e).__name__}: {e}")
        extra = []
    return [query] + extra

def _retrieve_multi(query: str, top_n: int = 4, n: int = 2) -> list[Document]:
    """MQE 检索：每个改写各跑一遍双路召回 → 二次 RRF 融合 → rerank。"""
    fused_lists = []
    for q in _expand_query(query, n):
        vec = vector_retriever.invoke(q)
        bm = _bm25_topk(q, 10)
        fused_lists.append(_rrf_fuse([vec, bm]))
    # 二次 RRF：把多个查询各自的候选池再融合一次，天然跨查询去重
    fused = _rrf_fuse(fused_lists)[:10]
    k = min(top_n, len(fused))
    try:
        # 关键：用「原 query」精排，别用改写句，否则会把检索带偏
        return _rerank(query, fused, top_n=k)
    except Exception as e:
        print(f"[rerank 降级] {type(e).__name__}: {e}")
        return fused[:k]
```

**改动 3** — 在 `HybridRetriever.invoke()`（约 L116）函数体**最开头**插入 3 行：

```python
    def invoke(self, query: str) -> list[Document]:
        # 新增这 3 行；下面原有逻辑一行不动
        if os.environ.get("USE_MQE", "0") == "1":
            return _retrieve_multi(query, top_n=4)
        vec = vector_retriever.invoke(query)   # 以下是原来的代码
        ...
```

**改动 4** — 在 `invoke_ranked()`（约 L126）函数体**最开头**同样插入 3 行：

```python
    def invoke_ranked(self,query:str,top_n:int=10)->list[Document]:
        # 新增这 3 行：评估脚本走这里，开关一开 A/B 自动生效，t01.py 一个字不用改
        if os.environ.get("USE_MQE", "0") == "1":
            return _retrieve_multi(query, top_n=top_n)
        vec=vector_retriever.invoke(query)     # 以下是原来的代码
        ...
```

**A/B 验证**：

```bash
# 基线（现有行为）
python -m test.t01 --multi-k
# MQE（同一个评估集，只有检索这一个变量变了）
USE_MQE=1 python -m test.t01 --multi-k
```

判据：**Hit@3 不下降、Recall@10 上升 → 留下；Hit@3 下降 → 关掉，别硬上。**
注意 MQE 每次检索多 1 次改写 LLM 调用 + n 次向量/BM25 召回，成本会涨，跑评估前先看余额。

### 12.3 顺序建议

1. **先做路由**：改 4 处 → py_compile → 用 `mode="rag"` 验证 chat/rag 分流；
2. **确认路由稳定后**再做 MQE：改 4 处 → 先不设开关跑一遍基线 → 再 `USE_MQE=1` 跑 A/B；
3. 两个都别同时上——同时改会让评估分不清是谁带来的变化，违背单变量原则。

