"""第 4 章 示例:用共享 get_embedder 嵌入文本并计算相似度矩阵。

运行:uv run python chapters/ch04_embeddings/embedding_basics.py
依赖:核心依赖 + embedding(远程需 API Key,ollama 本地无需;无 Key 时优雅跳过)。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    settings,
    setup_console,
)


def _has_api_access() -> bool:
    if settings.embed_provider == "ollama":
        return True
    return bool(settings.embed_api_key)


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 4 章 · Embedding 基础:嵌入 + 相似度矩阵")
    print("=" * 60)

    if not _has_api_access():
        print("\n[跳过] 需要 embedding。请在 .env 配置 EMBED_API_KEY,")
        print("       或用本地 ollama / 跑 local_embedder.py(本地 sentence-transformers)。")
        return 0

    # 故意构造语义有差异的句子
    sentences = [
        "什么是 RAG?",                       # 0
        "检索增强生成是什么意思?",            # 1 同义(应与 0 高相似)
        "RAG 如何缓解大模型的幻觉?",          # 2 相关
        "今天北京的天气怎么样?",              # 3 无关
        "怎么用 Python 写一个 HTTP 服务?",    # 4 无关
    ]

    embedder = get_embedder()
    print(f"\n嵌入器:{embedder}")
    embs = embedder.embed(sentences)  # (5, d)
    print(f"向量形状:{embs.shape}\n")

    # 两两余弦相似度矩阵
    sim_matrix = cosine_similarity(embs, embs)  # (5, 5)
    print("余弦相似度矩阵:")
    header = "        " + "  ".join(f"  s{i}" for i in range(len(sentences)))
    print(header)
    for i, row in enumerate(sim_matrix):
        cells = "  ".join(f"{v:5.2f}" for v in row)
        print(f"  s{i}  | {cells}")

    print("\n关键观察:")
    print(f"  sim(s0, s1) 同义 = {sim_matrix[0, 1]:.3f}  (应较高)")
    print(f"  sim(s0, s2) 相关 = {sim_matrix[0, 2]:.3f}")
    print(f"  sim(s0, s3) 无关 = {sim_matrix[0, 3]:.3f}  (应较低)")
    print(f"  sim(s0, s4) 无关 = {sim_matrix[0, 4]:.3f}  (应较低)")

    # 检索演示:用 s0 当查询,找最相似的
    print("\n用 s0 作查询检索最相似的句子:")
    sims = sim_matrix[0].copy()
    sims[0] = -1  # 排除自身
    order = np.argsort(-sims)
    for rank, j in enumerate(order, 1):
        print(f"  {rank}. [{sims[j]:.3f}] {sentences[j]}")

    print("\n[完成] 语义检索本质就是这一步:嵌入 → 算相似度 → 取 top-k。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
