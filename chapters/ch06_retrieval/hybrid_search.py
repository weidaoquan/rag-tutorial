"""第 6 章 示例:混合检索(语义 + BM25 + RRF 融合)。

运行:uv run python chapters/ch06_retrieval/hybrid_search.py
依赖:需先 `uv sync --group ch06`(rank-bm25)。语义部分有 Key 用 get_embedder,否则特征哈希。

RRF(Reciprocal Rank Fusion):只用各路排名融合,不受分数尺度差异影响。
    score(d) = Σ_i 1 / (k + rank_i(d))
"""
from __future__ import annotations

import sys

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
    tokenize,
)


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """RRF 融合多路检索的排名。

    rankings: 每一路的文档 id 排序列表(最相关在前)。
    返回 {doc_id: rrf_score}。
    """
    scores: dict[int, float] = {}
    for ranks in rankings:
        for rank, doc_id in enumerate(ranks, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 6 章 · 混合检索(语义 + BM25 + RRF)")
    print("=" * 60)

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("\n[跳过] 未安装 rank-bm25。请先运行:uv sync --group ch06")
        return 0

    embed_fn = (get_embedder().embed
                if (settings.embed_provider == "ollama" or settings.embed_api_key)
                else lambda t: hashing_embed(t, 256))

    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})

    matrix = embed_fn(texts)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    print(f"入库 {len(texts)} 段(语义 + BM25 双索引)\n")

    queries = ["HNSW 算法", "RAG 如何缓解幻觉"]
    for q in queries:
        # 语义路:top-10 排名
        sims = cosine_similarity(embed_fn(q), matrix)
        sem_rank = sims.argsort()[::-1][:10].tolist()
        # BM25 路:top-10 排名
        bm_scores = bm25.get_scores(tokenize(q))
        bm_rank = bm_scores.argsort()[::-1][:10].tolist()
        # RRF 融合
        fused = rrf_fuse([sem_rank, bm_rank], k=60)
        final = sorted(fused.items(), key=lambda x: -x[1])[:3]

        print(f"查询:{q}")
        print(f"  [语义] top3: {[metas[i]['source'] for i in sem_rank[:3]]}")
        print(f"  [BM25] top3: {[metas[i]['source'] for i in bm_rank[:3]]}")
        print(f"  [RRF融合] top3:")
        for doc_id, score in final:
            print(f"    [{score:.4f}] {metas[doc_id]['source']}: {texts[doc_id][:50]}...")
        print()

    print("[完成] RRF 融合兼顾语义与精确匹配,是生产 RAG 的事实标准。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
