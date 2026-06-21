"""第 6 章 示例:语义检索(从零)。

运行:uv run python chapters/ch06_retrieval/semantic_search.py
依赖:核心依赖。有 API Key 用 get_embedder,否则用特征哈希(离线)。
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
)


def _get_embed_fn():
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        emb = get_embedder()
        return lambda t: emb.embed(t), "API"
    return lambda t: hashing_embed(t, 256), "特征哈希(离线)"


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 6 章 · 语义检索")
    print("=" * 60)

    embed_fn, mode = _get_embed_fn()
    print(f"嵌入模式:{mode}\n")

    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})

    matrix = embed_fn(texts)
    print(f"入库 {len(texts)} 段\n")

    queries = [
        "RAG 如何缓解幻觉",          # 语义(无关键词精确匹配)
        "检索增强生成是什么",         # 同义表达
        "HNSW",                      # 专有名词(语义检索弱项)
    ]
    for q in queries:
        qv = embed_fn(q)
        sims = cosine_similarity(qv, matrix)
        order = sims.argsort()[::-1][:3]
        print(f"查询:{q}")
        for i in order:
            print(f"  [{sims[i]:.3f}] {metas[i]['source']}: {texts[i][:50]}...")
        print()

    print("[完成] 语义检索理解同义,但对专有名词(如 HNSW)不如关键词检索。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
