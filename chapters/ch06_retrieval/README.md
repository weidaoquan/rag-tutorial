# 第 6 章 检索策略

## 本章学习目标

- 理解语义检索与关键词检索各自的优劣
- 掌握 BM25 关键词检索原理
- 实现混合检索(语义 + 关键词 + RRF 融合)
- 理解并实现 MMR 多样性控制
- 掌握元数据过滤检索

---

## 6.1 语义检索 vs 关键词检索

**语义检索(稠密 / Dense)**:用嵌入模型把查询与文档都向量化,按余弦相似度检索。
- ✅ 理解同义、近义、跨语言语义(「RAG 是什么」≈「检索增强生成怎么理解」)
- ❌ 对精确关键词(产品型号 `XQ-2000`、人名、代码标识符)不敏感;依赖嵌入模型质量

**关键词检索(稀疏 / Sparse)**:基于词频统计,代表是 **BM25**。
- ✅ 精确词匹配敏感、无需模型、可解释、对低频专有词友好
- ❌ 不懂同义、无法处理形态变化(「跑」vs「奔跑」)

## 6.2 BM25 原理

BM25(Best Matching 25)是改进的 TF-IDF,核心公式(对查询 q 与文档 d):

```
score(q, d) = Σ_t  IDF(t) · (tf(t,d) · (k1+1)) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))
```

- `tf(t,d)`:词 t 在文档 d 中的频次(饱和,防止单词堆砌刷分);
- `IDF(t)`:词的反文档频率(罕见词权重高);
- `|d|` / `avgdl`:文档长度归一化(短文档命中权重更高),`b` 控制归一化强度;
- `k1`、`b`:可调超参,典型 `k1=1.5, b=0.75`。

BM25 至今是搜索引擎的基石,无需训练、可解释、对精确匹配稳健。

## 6.3 混合检索(Hybrid Search)

语义与关键词各有盲区,生产 RAG 通常**两路并检再融合**:

```
        查询
       ┌──┴──┐
   语义检索  关键词检索(BM25)
   top-50     top-50
       └──┬──┘
        融合(RRF)
        top-k → 喂下游
```

**RRF(Reciprocal Rank Fusion)** 是最常用的融合法:

```
score(d) = Σ_i  1 / (k + rank_i(d))
```

`rank_i(d)` 是文档在第 i 路检索中的排名(从 1 开始),`k` 常取 60。RRF 只用**排名**不用原始分数,因此不受两路分数尺度差异影响,鲁棒且无需调权重。混合检索是生产 RAG 的事实标准。

## 6.4 多样性控制:MMR

朴素 top-k 检索可能返回高度重复的相似 chunk(同一观点的多个片段)。**最大边际相关性(MMR)** 在选择时同时考虑「与查询的相关性」和「与已选结果的差异度」:

```
MMR = argmax_d  [ λ·sim(d, q) − (1−λ)·max_{d'∈selected} sim(d, d') ]
```

`λ=1` 退化为纯相关性(可能冗余);`λ=0` 纯多样性。通常 `λ≈0.5~0.7`。MMR 避免冗余、提升上下文覆盖。

## 6.5 元数据过滤

实际场景常需先按元数据筛选再检索:「只搜 2024 年后的文档」「只搜某产品线」。这要求向量库支持**预过滤(pre-filter)**——先按 metadata 缩小候选集,再在其中做向量检索,而非先全量检索再过滤(低效且可能 top-k 全被过滤光)。

---

## 6.6 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `semantic_search.py` | 语义检索(embedding,离线用特征哈希) | 核心依赖 |
| `bm25_search.py` | BM25 关键词检索(rank-bm25) | `uv sync --group ch06` |
| `hybrid_search.py` | 语义+BM25 RRF 融合 | `uv sync --group ch06` |
| `mmr.py` | MMR 多样性重排(从零) | 核心依赖 |

**语义检索**(`semantic_search.py`):用 `get_embedder`(有 Key)或 `hashing_embed`(离线)嵌入语料,余弦相似度取 top-k。演示同义查询的召回。

**BM25**(`bm25_search.py`):用 `rank_bm25` 建 BM25Okapi 索引,演示精确词匹配检索,对比与语义检索的差异(尤其对专有名词)。

**混合检索**(`hybrid_search.py`):语义 + BM25 各取 top-N,用 RRF 融合,展示融合后兼顾语义与精确匹配的效果。

**MMR**(`mmr.py`):从零实现 MMR,在语义检索结果上做多样性重排,对比 `λ` 不同取值时的冗余度差异。

---

## 实践练习

1. 构造一个含专有名词的查询(如「HNSW 算法」),对比语义检索与 BM25 谁召回更准,理解混合检索的必要性。
2. 在 `hybrid_search.py` 中调整 RRF 的 `k` 参数,观察融合结果稳定性。
3. 用 `mmr.py` 对一组高度相似的 chunk 做 MMR 重排,对比 `λ=0.3` 与 `λ=0.9` 的多样性差异。

## 小结

- 语义检索懂同义,BM25 精确匹配,二者互补。
- 混合检索 + RRF 融合是生产标配,鲁棒无需调权重。
- MMR 控制多样性,避免 top-k 冗余。
- 元数据过滤要在检索前做(pre-filter),保障效率与召回。

## 延伸阅读

- Robertson & Zaragoza, 2009. *The Probabilistic Relevance Framework: BM25 and Beyond*
- [Cormack et al., 2009. Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- Carbonell & Goldstein, 1998. *Use of MMR for Diversity Retrieval*

下一章:[第 7 章 重排序 Rerank](../ch07_rerank/README.md)
