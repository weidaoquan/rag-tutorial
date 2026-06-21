# 第 4 章 Embedding 原理与实践

## 本章学习目标

- 理解嵌入(Embedding)是什么,为什么向量能表达语义相似度
- 掌握余弦、点积、欧氏三种相似度度量及其适用场景
- 理解维度、归一化对检索的影响
- 能用共享 `get_embedder()` 嵌入文本并计算相似度
- 对比 API embedder 与本地 sentence-transformers 的取舍

---

## 4.1 什么是 Embedding

**嵌入**把一段文本映射成一个固定维度的实数向量(如 1536 维)。关键在于:语义相近的文本,向量也相近;语义无关的文本,向量相远。这样,**「语义相似度」就被转化为「向量距离」**,可以高效计算与检索。

```
"什么是 RAG"          ──► [0.12, -0.33, 0.88, ...]   ┐
"RAG 是什么意思"      ──► [0.11, -0.30, 0.85, ...]   ├─ 距离近(同义)
                                                        │
"今天天气不错"        ──► [-0.45, 0.67, 0.02, ...]    ┘ 距离远(无关)
```

嵌入模型通过对比学习训练:正样本对(同义/同主题)拉近,负样本对推远。训练好后,模型就把「语义空间」学到了向量空间里。

## 4.2 为什么向量能表达语义

直觉:语言中存在大量「分布假设」——**上下文相似的词,语义相近**。嵌入模型在大规模语料上学习「每个词/句出现在什么上下文」,从而把语义压缩进向量维度。现代嵌入模型(如 BGE、text-embedding-3)基于 Transformer,能编码长文本的上下文语义,而非仅词频。

## 4.3 维度与信息量

向量维度 `d` 决定能承载的语义信息量。维度越高,表达能力越强,但存储与计算成本也越高:

| 模型 | 维度 | 说明 |
|---|---|---|
| OpenAI text-embedding-3-small | 1536 | 性价比好,默认选择 |
| OpenAI text-embedding-3-large | 3072 | 更准,更贵 |
| BAAI/bge-small-zh | 512 | 中文,轻量本地 |
| nomic-embed-text | 768 | Ollama 本地常用 |

> 维度并非越高越好:数据量小时,过高维度可能过拟合噪声。需平衡精度与成本。

## 4.4 三种相似度度量

给定查询向量 `q` 与文档向量 `d`(都为 `d` 维):

| 度量 | 公式 | 特点 |
|---|---|---|
| 余弦相似度 | `q·d / (‖q‖‖d‖)` | 只看方向,对模长不敏感;文本检索最常用 |
| 点积 | `q·d` | 归一化后等价余弦;未归一化时同时考虑模长 |
| 欧氏距离(L2) | `√Σ(qᵢ-dᵢ)²` | 看绝对距离,对模长敏感;值越小越相似 |

**关键事实**:当向量都归一化(模长=1)时,余弦相似度 = 点积,且欧氏距离单调对应余弦——三者排序结果一致。因此嵌入向量通常预先归一化,检索时用最快的方式即可。

## 4.5 归一化的意义

把向量除以自身模长,使其成为单位向量(`d / ‖d‖`)。归一化后:

- 余弦相似度退化为点积,计算更快(一次矩阵乘法);
- 不同文档向量的「模长噪声」被消除,比较更公平;
- 向量库可用内积索引加速。

我们的 `cosine_similarity()` 工具内部就做了归一化,调用方无需关心。

## 4.6 API embedder vs 本地 sentence-transformers

| 维度 | API(OpenAI/智谱) | 本地(sentence-transformers) |
|---|---|---|
| 成本 | 按 token 计费 | 免费(算力自付) |
| 隐私 | 数据上传 | 数据不出本机 |
| 延迟 | 网络往返 | 本地推理,小模型很快 |
| 质量 | 顶级商用模型 | 开源模型,持续进步 |
| 部署 | 零运维 | 需管理模型文件 |

本教程的 `get_embedder()` 默认走 API(OpenAI 兼容);本章 `local_embedder.py` 演示本地方案,接口与共享 embedder 一致,可无缝替换。

---

## 4.7 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `similarity_metrics.py` | 从零实现三种度量 + 对比 | 核心依赖(numpy) |
| `embedding_basics.py` | 用 `get_embedder` 嵌入并算相似度矩阵 | 需 embedding(无 Key 跳过) |
| `local_embedder.py` | 本地 sentence-transformers 嵌入 | `uv sync --group ch04` |

**三种度量**(`similarity_metrics.py`):纯 numpy 实现 `cosine`、`dot_product`、`euclidean`,构造同义/反义/无关向量组,对比三者结果,验证归一化下排序一致。**无任何外部依赖,必跑通。**

**嵌入基础**(`embedding_basics.py`):用 `get_embedder()` 嵌入若干句子,计算两两余弦相似度矩阵,展示「同义句相似度高、无关句低」。需 API Key,无则优雅跳过。

**本地嵌入**(`local_embedder.py`):封装 `LocalEmbedder` 类(接口与 `BaseEmbedder` 一致:`.embed()`、`.dim`),用 `sentence-transformers` 加载小模型,无需 API Key。与 API embedder 嵌入同样句子,对比效果差异。

---

## 实践练习

1. 用 `similarity_metrics.py` 构造 5 个向量,验证「归一化后三种度量排序一致」。
2. 在 `embedding_basics.py` 中加入一个「同义不同词」的句子对(如「RAG 是什么」vs「检索增强生成怎么理解」),观察相似度是否高于无关对。
3. 对比 API embedder 与 local_embedder 对同一组句子的相似度矩阵,思考差异来源(模型、训练数据、维度)。

## 小结

- 嵌入把语义相似度转化为向量距离,是 RAG 检索的基础。
- 文本检索默认用余弦相似度;归一化后三种度量等价。
- 维度权衡表达能力与成本;嵌入向量通常预归一化。
- API embedder 省事,本地 sentence-transformers 重隐私/成本,接口可互换。

## 延伸阅读

- [OpenAI Embeddings 指南](https://platform.openai.com/docs/guides/embeddings)
- [sentence-transformers 文档](https://www.sbert.net/)
- [BGE 嵌入模型](https://huggingface.co/BAAI/bge-small-zh-v1.5)

下一章:[第 5 章 向量数据库](../ch05_vector_db/README.md)
