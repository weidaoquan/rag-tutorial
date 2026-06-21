# 第 10 章 Graph RAG

## 本章学习目标

- 理解朴素向量检索的局限:难以回答全局性、多跳、关系密集问题
- 理解 Graph RAG 的核心:抽取实体关系建图,在图上检索
- 能用 LLM 抽取实体关系三元组
- 能用 networkx 构建知识图谱并做图检索
- 了解社区聚类与层次化摘要的思想

---

## 10.1 为什么需要 Graph RAG

前 9 章的检索基于「文本相似」,擅长「找相关段落」。但有些问题它力不从心:

- **全局总结**:「这份文档集的主要主题有哪些?」——需要跨文档综合,而非某一段。
- **多跳推理**:「A 的作者和 B 的作者是否合作过?」——需沿关系链路跳转。
- **关系密集**:「X 依赖哪些组件,它们又依赖什么?」——本质是图结构查询。

向量检索把文档当独立片段,丢失了**实体间的关系结构**。Graph RAG 在索引阶段用 LLM 抽取「实体-关系-实体」三元组建图,查询时在图上检索相关子图或社区摘要,提供结构化的全局视角。

## 10.2 Graph RAG 流程

```
索引阶段:
文档 ──► LLM 抽取 ──► (实体, 关系, 实体) 三元组
                          │
                          ▼
                   知识图谱(networkx)
                          │
                   社区聚类(如 Leiden)
                          │
                   各社区生成层次摘要(LLM)

查询阶段:
查询 ──► 定位相关实体 ──► 图检索(子图/路径/社区摘要)──► 拼 prompt ──► LLM
```

## 10.3 实体关系抽取

用 LLM 从文本中抽取结构化三元组。典型 prompt:

```
从下面文本抽取实体关系三元组,输出 JSON 列表:
[{"head": 实体, "relation": 关系, "tail": 实体}]
文本:{passage}
```

抽取质量决定图谱质量。实践中需:实体归一(「RAG」与「检索增强生成」合并)、关系类型约束、去重。

## 10.4 图检索

- **实体定位**:从查询抽取实体,在图中定位节点。
- **邻域扩展**:取该节点的 k 跳邻居,形成子图。
- **路径检索**:找两个实体间的路径,回答多跳问题。
- **社区摘要**:微软 GraphRAG 把图按社区聚类,每社区生成摘要;全局问题直接读相关社区摘要,而非遍历全图。

## 10.5 社区与层次化摘要

大规模图全量检索不现实。微软 GraphRAG 的关键创新:**用图聚类算法(Leiden/Louvain)把图分成社区,每个社区用 LLM 生成摘要,形成层次结构**。全局问题匹配到相关社区,读其摘要即可——把「全图遍历」降为「少量社区摘要」。

---

## 10.6 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `kg_extraction.py` | LLM 抽取实体关系三元组 | 核心(需 LLM) |
| `graph_rag.py` | networkx 建图 + 图检索 | `uv sync --group ch10` |

**实体关系抽取**(`kg_extraction.py`):用 `get_llm()` 从段落抽取三元组,输出 JSON。无 Key 时展示 prompt 与一个示例三元组结构。这是 Graph RAG 索引阶段的核心。

**图检索**(`graph_rag.py`):用预置的示例三元组(networkx)建图,演示:实体定位 → 邻域扩展(k 跳子图)→ 路径检索(多跳)。**离线可跑(networkx + 示例三元组),无需 LLM。** 配合 `kg_extraction.py` 抽取的真实三元组即可端到端。

> 微软 GraphRAG 与 LlamaIndex KnowledgeGraphIndex 是工业级实现(含社区聚类、层次摘要),本章从零理解其核心:抽三元组 → 建图 → 图检索。

---

## 实践练习

1. 用 `kg_extraction.py` 对 `data/sample_docs/` 的一篇文档抽取三元组,观察抽取质量与噪声。
2. 在 `graph_rag.py` 中实现「路径检索」:给定两个实体,返回它们之间的最短路径(nx.shortest_path)。
3. 思考:Graph RAG 的索引成本(大量 LLM 抽取调用)如何控制?何时值得用 Graph RAG 而非朴素 RAG?

## 小结

- 朴素向量检索不擅长全局总结、多跳、关系密集问题。
- Graph RAG 抽取实体关系建图,在图上检索,提供结构化视角。
- 社区聚类 + 层次摘要(微软 GraphRAG)让大规模图检索可行。
- 索引成本高,适合关系密集、需全局综合的场景。

## 延伸阅读

- Edge et al., 2024. *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*(微软 GraphRAG)
- [LlamaIndex Knowledge Graph](https://docs.llamaindex.ai/en/stable/examples/query_engine/knowledge_graph_query_engine/)
- [networkx 文档](https://networkx.org/)

下一章:[第 11 章 Agentic RAG](../ch11_agentic_rag/README.md)
