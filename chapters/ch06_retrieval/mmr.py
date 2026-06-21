"""第 6 章 示例:MMR 最大边际相关性(多样性重排,从零实现)。

运行:uv run python chapters/ch06_retrieval/mmr.py
依赖:核心依赖。语义部分有 Key 用 get_embedder,否则特征哈希。

MMR = argmax_d [ λ·sim(d, q) − (1−λ)·max_{d'∈selected} sim(d, d') ]
λ=1 纯相关性(可能冗余);λ=0 纯多样性。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
)


def mmr_select(
    query_vec: np.ndarray,
    doc_matrix: np.ndarray,
    top_k: int = 5,
    lambda_: float = 0.5,
) -> list[int]:
    """从零实现 MMR 选择。

    返回选中的文档索引顺序(先选最相关,再逐步加入兼顾多样性的)。
    """
    n = doc_matrix.shape[0]
    rel = cosine_similarity(query_vec, doc_matrix)  # (n,)
    selected: list[int] = []
    remaining = set(range(n))

    while remaining and len(selected) < top_k:
        best, best_score = None, -np.inf
        for i in remaining:
            if selected:
                # 与已选最相似度
                max_sim_to_selected = cosine_similarity(
                    doc_matrix[i], doc_matrix[selected]
                ).max()
            else:
                max_sim_to_selected = 0.0
            score = lambda_ * rel[i] - (1 - lambda_) * max_sim_to_selected
            if score > best_score:
                best_score, best = score, i
        selected.append(best)
        remaining.discard(best)
    return selected


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 6 章 · MMR 多样性重排(从零)")
    print("=" * 60)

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

    query = "RAG 检索与生成"
    qv = embed_fn(query)
    print(f"查询:{query}\n")

    for lam in [0.3, 0.7]:
        sel = mmr_select(qv, matrix, top_k=4, lambda_=lam)
        print(f"[λ={lam}] MMR 选择(top-4):")
        for i in sel:
            print(f"  {metas[i]['source']}: {texts[i][:50]}...")
        print()

    # 对比纯 top-k(λ=1)可能重复来源
    sims = cosine_similarity(qv, matrix)
    topk = sims.argsort()[::-1][:4]
    print("[对比] 纯相关性 top-4(λ=1,可能来源重复):")
    for i in topk:
        print(f"  {metas[i]['source']}: {texts[i][:50]}...")

    print("\n[完成] MMR 在相关性与多样性间权衡,避免 top-k 冗余。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
