"""第 4 章 示例:三种相似度度量(从零实现 + 对比)。

运行:uv run python chapters/ch04_embeddings/similarity_metrics.py
依赖:核心依赖(numpy)。无任何外部服务,必跑通。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import setup_console


def normalize(v: np.ndarray) -> np.ndarray:
    """L2 归一化为单位向量。"""
    v = np.asarray(v, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8
    return v / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """余弦相似度(单向量对单向量)。"""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    """点积。"""
    return float(np.asarray(a, dtype=np.float32) @ np.asarray(b, dtype=np.float32))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """欧氏距离(值越小越相似)。"""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 4 章 · 三种相似度度量(从零实现)")
    print("=" * 60)

    # 构造三组向量(模拟语义关系)
    base = np.array([1.0, 0.2, 0.0, 0.5], dtype=np.float32)         # 基准
    synonym = np.array([0.95, 0.25, 0.05, 0.48], dtype=np.float32)   # 同义(方向接近)
    antonym = np.array([-0.9, -0.2, 0.1, -0.5], dtype=np.float32)    # 反义(方向相反)
    unrelated = np.array([0.0, 0.9, 0.8, 0.1], dtype=np.float32)     # 无关(方向正交)

    pairs = [("同义", synonym), ("反义", antonym), ("无关", unrelated)]

    print("\n[1] 原始向量(未归一化)三种度量:")
    print(f"    {'':6s} {'cosine':>8s} {'dot':>8s} {'euclid':>8s}(越小越似)")
    for name, v in pairs:
        cos = cosine_similarity(base, v)
        dot = dot_product(base, v)
        euc = euclidean_distance(base, v)
        print(f"    {name:6s} {cos:8.3f} {dot:8.3f} {euc:8.3f}")
    print("    → 未归一化时,点积受模长影响,与余弦排序未必一致。")

    print("\n[2] 归一化后三种度量:")
    b_n = normalize(base)
    print(f"    {'':6s} {'cosine':>8s} {'dot':>8s} {'euclid':>8s}")
    for name, v in pairs:
        v_n = normalize(v)
        cos = cosine_similarity(b_n, v_n)
        dot = dot_product(b_n, v_n)
        euc = euclidean_distance(b_n, v_n)
        print(f"    {name:6s} {cos:8.3f} {dot:8.3f} {euc:8.3f}")
    print("    → 归一化后:cosine == dot;且 euclid 与 cosine 单调对应,排序一致。")

    # 验证 cosine == dot(归一化后)
    assert abs(cosine_similarity(b_n, normalize(synonym)) - dot_product(b_n, normalize(synonym))) < 1e-5
    print("\n[验证] 归一化后 cosine == dot,断言通过。")

    print("\n[完成] 文本检索默认用余弦;归一化后三度量等价,可用最快的点积。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
