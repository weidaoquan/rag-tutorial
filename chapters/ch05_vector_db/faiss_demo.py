"""第 5 章 示例:FAISS 向量索引(IndexFlatL2 / HNSW)。

运行:uv run python chapters/ch05_vector_db/faiss_demo.py
依赖:需先 `uv sync --group ch05`(安装 faiss-cpu)。

对比精确(Flat)与近似(HNSW)两种索引的检索结果与速度。
向量来源:有 API Key 用 get_embedder,否则用特征哈希(离线)。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import hashing_embed, load_sample_docs, settings, setup_console


def _get_embed_fn():
    """有 Key 用真实嵌入,否则用特征哈希。"""
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        from rag_tutorial import get_embedder
        emb = get_embedder()
        dim = emb.dim
        return lambda t: emb.embed(t), dim
    print("[提示] 无 embedding Key,使用特征哈希(离线)演示。\n")
    return lambda t: hashing_embed(t, 256), 256


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 5 章 · FAISS 索引(Flat / HNSW)")
    print("=" * 60)

    try:
        import faiss
    except ImportError:
        print("\n[跳过] 未安装 faiss-cpu。请先运行:uv sync --group ch05")
        return 0

    embed_fn, dim = _get_embed_fn()

    # 准备语料
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    vectors = embed_fn(texts).astype(np.float32)
    faiss.normalize_L2(vectors)  # 归一化后可用内积
    print(f"入库 {len(texts)} 段,维度 {dim}\n")

    query = "RAG 如何缓解幻觉"
    qv = embed_fn(query).astype(np.float32).reshape(1, -1)
    faiss.normalize_L2(qv)

    # 1) 精确:IndexFlatIP(内积,等价归一化余弦)
    flat = faiss.IndexFlatIP(dim)
    flat.add(vectors)
    sims_flat, idx_flat = flat.search(qv, 3)

    print("[1] IndexFlatIP(精确):")
    for s, i in zip(sims_flat[0], idx_flat[0]):
        print(f"  [{s:.3f}] {metas[i]['source']}: {texts[i][:50]}...")

    # 2) 近似:HNSW
    if dim <= 1000:
        hnsw = faiss.IndexHNSWFlat(dim, 16)
        hnsw.add(vectors)
        sims_hnsw, idx_hnsw = hnsw.search(qv, 3)
        print("\n[2] IndexHNSWFlat(近似):")
        for s, i in zip(sims_hnsw[0], idx_hnsw[0]):
            print(f"  [{s:.3f}] {metas[i]['source']}: {texts[i][:50]}...")
        print("\n  HNSW 返回结果与 Flat 接近,但大规模下查询快得多(代价是少许召回损失)。")
    else:
        print("\n[2] HNSW 在高维下跳过(演示用)。")

    print("\n[完成] FAISS 算法丰富、性能强;持久化与元数据需自行管理(或用 Chroma)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
