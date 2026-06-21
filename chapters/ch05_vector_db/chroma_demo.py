"""第 5 章 示例:Chroma 向量库(持久化 + 元数据过滤)。

运行:uv run python chapters/ch05_vector_db/chroma_demo.py
依赖:需先 `uv sync --group ch05`(安装 chromadb)。

演示 PersistentClient 持久化、collection.add/query、where 元数据过滤。
向量来源:有 API Key 用 get_embedder,否则用特征哈希(离线)。
"""
from __future__ import annotations

import sys

from rag_tutorial import hashing_embed, load_sample_docs, settings, setup_console


def _get_embed_fn():
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        from rag_tutorial import get_embedder
        emb = get_embedder()
        return lambda t: emb.embed(t).tolist() if not isinstance(t, str) else emb.embed(t).tolist()
    print("[提示] 无 embedding Key,使用特征哈希(离线)演示。\n")
    return lambda t: hashing_embed(t, 256).tolist()


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 5 章 · Chroma(持久化 + 元数据过滤)")
    print("=" * 60)

    try:
        import chromadb
    except ImportError:
        print("\n[跳过] 未安装 chromadb。请先运行:uv sync --group ch05")
        return 0

    embed_fn = _get_embed_fn()

    # 持久化客户端:数据写盘,重启可恢复
    persist_dir = str(settings.data_dir / "local" / "chroma_db")
    client = chromadb.PersistentClient(path=persist_dir)
    collection = client.get_or_create_collection(
        name="rag_tutorial",
        metadata={"hnsw:space": "cosine"},
    )

    # 入库(若已有则跳过,避免重复)
    if collection.count() == 0:
        docs = load_sample_docs()
        texts, metas = [], []
        for d in docs:
            for para in d["content"].split("\n\n"):
                para = para.strip()
                if len(para) > 20:
                    texts.append(para)
                    metas.append({"source": d["source"]})
        embeddings = embed_fn(texts)
        collection.add(
            documents=texts,
            metadatas=metas,
            embeddings=embeddings,
            ids=[f"chunk-{i}" for i in range(len(texts))],
        )
        print(f"已入库 {collection.count()} 段(持久化到 {persist_dir})\n")
    else:
        print(f"复用已持久化的集合:{collection.count()} 段\n")

    # 1) 普通语义检索
    query = "RAG 如何缓解幻觉"
    res = collection.query(query_embeddings=[embed_fn(query)], n_results=3)
    print(f"[1] 语义检索:{query}")
    for doc, src, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"  [dist={dist:.3f}] {src['source']}: {doc[:50]}...")

    # 2) 元数据过滤:只搜某篇文档
    target = "01_rag_overview.md"
    res2 = collection.query(
        query_embeddings=[embed_fn(query)], n_results=3,
        where={"source": target},
    )
    print(f"\n[2] 元数据过滤(只搜 {target}):")
    for doc, src in zip(res2["documents"][0], res2["metadatas"][0]):
        print(f"  {src['source']}: {doc[:50]}...")

    print("\n[完成] Chroma 内置持久化与元数据过滤,开箱即用,适合中小规模开发。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
