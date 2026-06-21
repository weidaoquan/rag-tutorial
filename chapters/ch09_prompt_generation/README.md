# 第 9 章 Prompt 工程与上下文组装

## 本章学习目标

- 理解 RAG 生成阶段的核心:把检索结果组装成优质上下文
- 掌握上下文组装:排序、引用标注、token 预算控制
- 实现流式生成,改善用户体验
- 把前 8 章组件串成一个**完整的最小 RAG 系统**

---

## 9.1 生成阶段做什么

检索拿到 top-k 相关 chunk 后,任务是把它们**组装进 prompt**,让 LLM 基于上下文生成**忠实、切题、可溯源**的回答。这一步看似简单(拼字符串),但组装方式直接影响生成质量:

- 上下文顺序影响「中间迷失」;
- 缺少引用标注则无法溯源;
- 超出 token 预算则被截断或报错;
- 缺少「基于上下文回答,无关则拒答」的约束则易生幻觉。

```
检索结果 top-k ──► 上下文组装(排序/引用/预算)──► Prompt ──► LLM ──► 回答
                                                    │
                                  system: 基于上下文,无关拒答,引用来源
```

## 9.2 上下文组装要点

### 引用标注
为每个 chunk 编号 `[1] [2] ...`,要求 LLM 在陈述时标注引用,使回答可溯源。这是 RAG 区别于纯生成的关键价值——**可审计**。

### 排序
有证据表明把最相关 chunk 放在上下文**开头或结尾**效果更好(避免中间迷失)。也可按相关性降序排列。

### Token 预算
上下文 + 问题 + 系统提示 不能超过模型窗口。需预估 token 数(tiktoken),按优先级填充:先放最相关 chunk,装不下则截断或丢弃低优先级。

### 拒答约束
明确指示:**「若上下文不足以回答,请说明」**。这能显著降低幻觉,让模型「知之为知之,不知为不知」。

## 9.3 一个好的 RAG Prompt 模板

```
你是一名严谨的助手。请仅基于下方【检索上下文】回答问题。
- 回答末尾用 [1][2] 标注引用了哪些片段。
- 若上下文不足以回答,直接说明「根据现有资料无法回答」。
- 不要编造上下文中没有的信息。

【检索上下文】
[1] {chunk_1}
[2] {chunk_2}
...

【问题】{question}
```

## 9.4 流式生成

RAG 回答往往较长,逐 token 流式输出能让用户**更早看到内容**,显著改善体验。我们的 `get_llm().stream()` 返回生成器,逐片段 yield。生产中还需处理:首 token 延迟、断流重连、前端渲染。

## 9.5 与框架对比

LangChain 的 `RetrievalQA` / LlamaIndex 的 `query_engine` 封装了「检索 + 组装 + 生成」全流程。但理解从零组装,才能定制 prompt、引用格式、拒答逻辑——这些往往是效果差异的关键。

---

## 9.6 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `context_assembly.py` | 上下文组装(引用/排序/预算) | 核心(离线可跑) |
| `streaming_generation.py` | 流式生成 | 核心(需 LLM) |
| `rag_minimal.py` | 完整最小 RAG(检索→组装→生成) | 核心(需 LLM 生成) |

**上下文组装**(`context_assembly.py`):实现 `assemble_context(chunks, max_tokens)`,为 chunk 编号、按相关性排序、用 tiktoken 控制预算,生成带引用的上下文串与最终 prompt。**纯字符串与 token 计算,离线可跑。**

**流式生成**(`streaming_generation.py`):用 `get_llm().stream()` 逐 token 打印,演示流式体验。需 LLM,无 Key 跳过。

**最小 RAG**(`rag_minimal.py`):**把前 8 章串起来**——加载语料 → 分段 → 嵌入(hashing_embed 离线 / get_embedder)→ 检索 top-k → 组装带引用上下文 → `get_llm().chat()` 生成。这是全教程的「收尾demo」,无 Key 时仍展示检索结果与组装好的 prompt。

---

## 实践练习

1. 在 `rag_minimal.py` 中调整 top-k(3 vs 5 vs 8),观察对生成质量与 token 消耗的影响。
2. 修改 prompt 模板,加入「用要点列表回答」的要求,观察输出格式变化。
3. 给 `context_assembly.py` 增加按 chunk 相关性降序排列(而非入库顺序),对比生成效果。

## 小结

- 生成阶段的核心是上下文组装:引用、排序、预算、拒答约束。
- 引用标注让回答可溯源,是 RAG 的关键价值。
- 流式生成改善体验;token 预算防止超窗。
- 最小 RAG 把检索与生成串联,是后续进阶架构的基础。

## 延伸阅读

- Liu et al., 2023. *Lost in the Middle*(上下文位置影响)
- [OpenAI Prompt Engineering Guide](https://platform.openai.com/docs/guides/prompt-engineering)
- [LangChain RetrievalQA](https://python.langchain.com/docs/how_to/qa_sources/)

下一章:[第 10 章 Graph RAG](../ch10_graph_rag/README.md)
