"""第 13 章 示例:异步并发检索(从零)。

运行:uv run python chapters/ch13_production/async_rag.py
依赖:核心(离线可跑,用 executor 包装同步嵌入)。

演示 asyncio.gather 并发处理多查询检索,对比同步串行的耗时。
真实场景:嵌入/LLM 是 I/O 密集,async 并发可大幅提升吞吐。
"""
from __future__ import annotations

import asyncio
import sys
import time

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
)


def get_embed_fn():
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        return get_embedder().embed
    return lambda t: hashing_embed(t, 256)  # noqa: E731


def build_corpus():
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    return texts, metas


def sync_retrieve(query, embed_fn, matrix, texts, metas, top_k=3):
    """同步检索一次(模拟一次含 I/O 的检索)。"""
    qv = embed_fn(query)
    sims = cosine_similarity(qv, matrix)
    order = sims.argsort()[::-1][:top_k]
    return [{"source": metas[i]["source"], "score": float(sims[i])} for i in order]


async def async_retrieve(query, embed_fn, matrix, texts, metas, loop, top_k=3):
    """异步检索:把同步嵌入/检索放到 executor,释放事件循环。"""
    return await loop.run_in_executor(
        None, sync_retrieve, query, embed_fn, matrix, texts, metas, top_k
    )


async def concurrent(queries, embed_fn, matrix, texts, metas):
    loop = asyncio.get_event_loop()
    tasks = [async_retrieve(q, embed_fn, matrix, texts, metas, loop) for q in queries]
    return await asyncio.gather(*tasks)


def sequential(queries, embed_fn, matrix, texts, metas):
    return [sync_retrieve(q, embed_fn, matrix, texts, metas) for q in queries]


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 13 章 · 异步并发检索")
    print("=" * 60)

    embed_fn = get_embed_fn()
    texts, metas = build_corpus()
    matrix = embed_fn(texts)
    queries = [
        "RAG 如何缓解幻觉",
        "向量数据库有哪些",
        "分块策略怎么选",
        "如何评估 RAG",
    ] * 3  # 12 个查询

    # 给同步检索人为加一点延迟,模拟真实 I/O 等待,体现并发收益
    import time as _t
    _orig = sync_retrieve

    def _slow(*a, **kw):
        _t.sleep(0.05)  # 模拟网络 I/O
        return _orig(*a, **kw)

    # 串行
    t0 = time.perf_counter()
    seq = [_slow(q, embed_fn, matrix, texts, metas) for q in queries]
    t_seq = time.perf_counter() - t0

    # 并发(executor 里也带延迟)
    async def _run():
        loop = asyncio.get_event_loop()

        async def _slow_a(q):
            return await loop.run_in_executor(None, _slow, q, embed_fn, matrix, texts, metas)

        return await asyncio.gather(*[_slow_a(q) for q in queries])

    t0 = time.perf_counter()
    con = asyncio.run(_run())
    t_con = time.perf_counter() - t0

    print(f"\n查询数:{len(queries)}(每个含 ~50ms 模拟 I/O)")
    print(f"  同步串行: {t_seq:.3f}s")
    print(f"  异步并发: {t_con:.3f}s")
    print(f"  加速比:   {t_seq / t_con:.1f}x")
    print(f"  结果一致: {seq == con}")

    print("\n[完成] I/O 密集场景下,async 并发显著降低总耗时,提升吞吐。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
