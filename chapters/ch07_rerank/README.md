# 第 7 章 重排序 Rerank

## 本章学习目标

- 理解为什么需要重排序(rerank)
- 区分 Bi-Encoder(双塔)与 Cross-Encoder(交叉编码器)
- 理解 Cross-Encoder 为何更准却更慢
- 实现「检索 → 重排序」两级流水线
- 知道 rerank 在 RAG 中的典型位置与配置

---

## 7.1 为什么需要重排序

第 6 章的检索(尤其向量检索)追求**高召回 + 快速**的「粗排」,会用轻量模型从大规模库中召回 top-50 候选。但粗排模型(嵌入向量)的判别力有限,候选里常混入「看着相关实则无关」的结果。若直接把 top-50 喂给 LLM,既浪费上下文又污染生成。

**重排序(rerank)** 用一个更强的模型对「查询-文档」对**逐一精排**,把真正最相关的提到前面,只取 top-k 喂 LLM。这是用「少量但精细的计算」换「更准的最终候选」,性价比极高。

```
粗排(向量检索,快)          精排(cross-encoder,准)
库 N 个 → top-50 候选  ──►  逐一打分重排  ──►  top-5 → 喂 LLM
   高召回/低精度                  低召回/高精度
```

## 7.2 Bi-Encoder vs Cross-Encoder

| 维度 | Bi-Encoder(双塔) | Cross-Encoder(交叉) |
|---|---|---|
| 输入 | query 与 doc **分别**编码 | query 与 doc **拼接**后一起编码 |
| 文档向量 | 预计算,可入库 | 无法预计算,查询时实时算 |
| 速度 | 极快(向量近邻) | 慢(每对一次前向) |
| 精度 | 较低(独立编码损失交互) | 高(捕获 query-doc 交互) |
| 用途 | 大规模粗排召回 | 小规模精排重排 |

**关键区别**:Bi-Encoder 把 query 和 doc 各自独立编码成向量,再算相似度——独立编码丢失了二者间的细粒度交互。Cross-Encoder 把 `[query, doc]` 拼接输入 Transformer,attention 让二者充分交互,因此更准;但每对都要一次前向,无法预计算,只能用于小批量精排。

这正解释了「为什么不全用 Cross-Encoder」——它太慢,无法对全库检索;也解释了「为什么需要它」——粗排不够准。

## 7.3 典型 RAG 流水线

```
用户查询
  │
  ▼
混合检索(语义+BM25)─► top-50 候选        ← 第 6 章
  │
  ▼
Cross-Encoder rerank ─► top-5             ← 本章
  │
  ▼
拼 prompt ─► LLM 生成                      ← 第 9 章
```

典型配置:粗排召回 50–100,重排取 5–10。重排是「花小钱办大事」的一环——少量前向计算换来候选质量显著提升。

## 7.4 主流 rerank 方案

- **开源 Cross-Encoder**:`sentence-transformers` 的 `cross-encoder/ms-marco-*` 系列,本地部署,免费。
- **Cohere Rerank**:商用 API,效果好,按调用计费。
- **bge-reranker**:智源开源,中英文表现佳。
- **LLM-as-reranker**:直接让 LLM 对候选打分/排序,灵活但贵且慢。

---

## 7.5 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `cross_encoder_rerank.py` | 用 sentence-transformers CrossEncoder 重排 | `uv sync --group ch07` |
| `rerank_pipeline.py` | 完整「检索→重排」流水线 | 核心(回退词法重排)/ ch07(真实) |

**Cross-Encoder 重排**(`cross_encoder_rerank.py`):用 `sentence-transformers.CrossEncoder` 加载 `ms-marco` 模型,对一组「查询-文档」对打分重排。需下载模型,失败时友好提示。

**重排流水线**(`rerank_pipeline.py`):先用 `hashing_embed`(离线)或 `get_embedder` 粗排召回 top-20,再用 reranker 精排取 top-5。reranker 优先用真实 Cross-Encoder;若 `sentence-transformers` 不可用,**回退到词法重排**(基于查询词覆盖与密度的确定性打分),使流水线模式离线可演示——回退会明确标注「词法重排(演示用),真实场景请装 Cross-Encoder」。

---

## 实践练习

1. 配置 `uv sync --group ch07` 后跑 `cross_encoder_rerank.py`,观察 Cross-Encoder 对「看着相关实则无关」候选的降权。
2. 在 `rerank_pipeline.py` 中把粗排 top-20 改为 top-50,观察重排后 top-5 的变化,理解「粗排召回量 vs 重排成本」的权衡。
3. 思考:为什么 rerank 只重排 top-N 而非全库?若 N 太小会丢相关结果,N 太大则重排成本高,如何取舍?

## 小结

- 粗排(向量)高召回低精度,rerank(交叉编码器)低召回高精度,二者级联。
- Cross-Encoder 拼接 query-doc 充分交互,更准但无法预计算,只用于小批量精排。
- 典型配置:召回 50–100,重排取 5–10。
- rerank 是 RAG 里「性价比极高」的一环,显著提升最终候选质量。

## 延伸阅读

- [sentence-transformers Cross-Encoders](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [Cohere Rerank](https://docs.cohere.com/docs/reranking)
- [BGE Reranker](https://huggingface.co/BAAI/bge-reranker-base)

下一章:[第 8 章 查询改写与扩展](../ch08_query_rewriting/README.md)
