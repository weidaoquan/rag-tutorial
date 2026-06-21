"""第 13 章 示例:精确缓存 + 语义缓存(从零实现)。

运行:uv run python chapters/ch13_production/caching.py
依赖:核心(离线可跑,用 hashing_embed 做语义相似)。

精确缓存:hash(query) 作 key,完全相同查询直接命中。
语义缓存:查询向量化,找历史查询中余弦 > 阈值者,命中返回其答案。
"""
from __future__ import annotations

import hashlib
import sys

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    hashing_embed,
    settings,
    setup_console,
)


class ExactCache:
    """精确缓存:按查询哈希命中。"""

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def get(self, query: str) -> str | None:
        return self._store.get(self._key(query))

    def set(self, query: str, answer: str) -> None:
        self._store[self._key(query)] = answer

    @staticmethod
    def _key(query: str) -> str:
        return hashlib.md5(query.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        return len(self._store)


class SemanticCache:
    """语义缓存:查询向量相似度命中。"""

    def __init__(self, embed_fn, threshold: float = 0.92) -> None:
        self._embed = embed_fn
        self.threshold = threshold
        self._vecs: list[np.ndarray] = []
        self._queries: list[str] = []
        self._answers: list[str] = []

    def get(self, query: str) -> str | None:
        if not self._vecs:
            return None
        qv = self._embed(query)
        sims = cosine_similarity(qv, np.asarray(self._vecs, dtype=np.float32))
        best = int(sims.argmax())
        if sims[best] >= self.threshold:
            return self._answers[best]
        return None

    def set(self, query: str, answer: str) -> None:
        self._vecs.append(self._embed(query))
        self._queries.append(query)
        self._answers.append(answer)

    def __len__(self) -> int:
        return len(self._answers)


def fake_generate(query: str) -> str:
    """模拟一次「昂贵」的检索+生成(真实场景调 RAG pipeline)。"""
    return f"[针对「{query}」的生成答案]"


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 13 章 · 精确缓存 + 语义缓存")
    print("=" * 60)

    embed_fn = (get_embedder().embed
                if (settings.embed_provider == "ollama" or settings.embed_api_key)
                else lambda t: hashing_embed(t, 256))

    exact = ExactCache()
    # 离线用特征哈希(词重叠),相似度偏低,故阈值取低以演示机制;
    # 真实嵌入(同义改写相似度高)可用 0.85+ 的严格阈值,误命中更少。
    sem = SemanticCache(embed_fn, threshold=0.3)

    queries = [
        "RAG 如何缓解幻觉",          # 首次,miss
        "RAG 如何缓解幻觉",          # 精确命中
        "RAG 怎么降低幻觉",          # 语义命中(相似)
        "向量数据库有哪些",          # 新查询,miss
    ]

    for q in queries:
        # 先精确
        ans = exact.get(q)
        hit = "精确命中" if ans else None
        if ans is None:
            ans = sem.get(q)
            hit = hit or ("语义命中" if ans else None)
        if ans is None:
            ans = fake_generate(q)
            exact.set(q, ans)
            sem.set(q, ans)
            hit = "未命中(计算并缓存)"
        print(f"  查询: {q}")
        print(f"    -> {hit} | {ans}\n")

    print(f"[统计] 精确缓存 {len(exact)} 条,语义缓存 {len(sem)} 条")
    print("\n[完成] 语义缓存能命中「换种说法」的查询,命中率高于精确缓存。")
    print("       (离线特征哈希按词重叠,真实嵌入对纯同义改写命中率更高。)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
