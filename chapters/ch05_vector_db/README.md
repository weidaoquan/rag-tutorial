# 第 5 章 向量数据库

## 本章学习目标

- 理解向量库在 RAG 中的角色:最近邻搜索
- 区分精确 NN 与近似 NN(ANN),理解 ANN 为何必要
- 了解 HNSW / IVF / PQ 三大主流 ANN 算法
- 从零用 numpy 实现一个向量库(add / search / save / load)
- 对比 FAISS 与 Chroma,理解选型考量

---

## 5.1 向量库的角色

第 4 章我们把文本变成向量。RAG 检索的本质是:**从成千上万个文档向量中,快速找出与查询向量最相似的若干个**——即**最近邻搜索(Nearest Neighbor Search)**。

向量数据库就是专门存储高维向量并支持高效相似度检索的系统。它解决三件事:存储、检索、持久化与元数据管理。

```
查询向量 q ──► 向量库(N 个 d 维向量)──► top-k 最相似向量 ──► 对应文本
                    │
                    └─ 暴力:与每个向量算相似度,排序取前 k → O(N·d)
                       大规模下太慢 → 需要 ANN
```

## 5.2 精确 NN vs 近似 ANN

**精确最近邻**:逐一比较,复杂度 O(N·d)。N 小时无妨,N 到百万级则不可接受。

**近似最近邻(ANN)**:用空间划分/图结构,只搜索一小部分候选,牺牲少量精度(召回率)换取巨大速度提升。在 RAG 中,ANN 的少许精度损失通常可被后续 rerank 补回。

| 算法 | 思路 | 特点 |
|---|---|---|
| 暴力(Flat) | 全量比较 | 精确,O(N),小数据够用 |
| HNSW | 分层小世界图,导航式搜索 | 查询快、召回高,内存大 |
| IVF | 倒排:先聚类分桶,只搜最近几桶 | 可控召回,需训练 |
| PQ | 乘积量化压缩向量 | 内存极省,精度有损,常与 IVF 组合 |

## 5.3 主流向量库对比

| 向量库 | 定位 | 持久化 | 元数据过滤 | 分布式 | 适合 |
|---|---|---|---|---|---|
| FAISS | 算法库 | 需自管 | 无(需自管) | 否 | 研究/原型/单机 |
| Chroma | 轻量嵌入式 | 内置 | 支持 | 否 | 中小规模/快速开发 |
| Milvus | 生产级 | 内置 | 支持 | 是 | 大规模企业部署 |
| Qdrant | 生产级 | 内置 | 强 | 是 | 生产,Rust 实现快 |
| pgvector | PG 扩展 | PG | SQL | 跟随 PG | 已有 PG 栈 |

## 5.4 持久化与元数据

- **持久化**:进程结束后向量与索引要能恢复。Chroma/Milvus 内置;FAISS 需自己存索引文件 + 元数据。
- **元数据**:每个向量关联 {source, page, ...},支持预过滤(第 6 章)。元数据与向量必须同进同出。
- **CRUD**:增(add)、删(delete by id/filter)、改(re-embed)、查(search)。

---

## 5.5 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `numpy_vectorstore.py` | 从零 numpy 向量库 + 特征哈希离线嵌入 | 核心依赖(必跑) |
| `faiss_demo.py` | FAISS IndexFlatL2 / HNSW | `uv sync --group ch05` |
| `chroma_demo.py` | Chroma 持久化 + 元数据过滤 | `uv sync --group ch05` |

**从零向量库**(`numpy_vectorstore.py`):实现 `SimpleVectorStore`,方法 `add(texts, metas)`、`search(query, top_k)`、`save(path)`、`load(path)`。为离线可跑,内置 `hashing_embed`(**特征哈希**:对每个词哈希到某维,加权 ±1)——这是一种无需模型的确定性「伪嵌入」,共享词多的文本向量更接近,足以演示检索机制。也可传入 `get_embedder().embed` 使用真实语义嵌入。**必跑通。**

**FAISS**(`faiss_demo.py`):演示 `IndexFlatL2`(暴力精确)与 `IndexHNSWFlat`(图近似),对比查询结果与速度。向量来源同上策略。

**Chroma**(`chroma_demo.py`):`PersistentClient` 持久化到磁盘,`collection.add`/`query`,演示 `where` 元数据过滤。

> 提示:`faiss` 与 `chromadb` 依赖较重,若安装失败,`numpy_vectorstore.py` 已能完整演示向量库原理。

---

## 实践练习

1. 用 `SimpleVectorStore` 把 `data/sample_docs/` 全部 chunk 入库,查询「RAG 如何解决幻觉」,观察 top-3 是否相关。
2. 把 `hashing_embed` 换成 `get_embedder().embed`(配置 Key 后),对比检索结果质量差异。
3. 实现 `SimpleVectorStore.delete(ids)` 与 `update(id, text)` 方法,补全 CRUD。

## 小结

- 向量库 = 高效最近邻搜索 + 持久化 + 元数据。
- 大规模用 ANN(HNSW/IVF/PQ)换速度;小数据暴力即可。
- 从零 numpy 实现理解原理;FAISS 算法全、Chroma 开箱即用、Milvus 分布式生产。
- 检索质量上限由嵌入质量决定,向量库只决定「找得多快多准地召回」。

## 延伸阅读

- [FAISS 文档](https://faiss.ai/)
- [Chroma 文档](https://docs.trychroma.com/)
- [HNSW 论文](https://arxiv.org/abs/1603.09320)
- [Ann-Benchmarks(ANN 算法评测)](https://ann-benchmarks.com/)

下一章:[第 6 章 检索策略](../ch06_retrieval/README.md)
