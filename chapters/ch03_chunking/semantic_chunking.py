"""第 3 章 示例:语义分块(从零实现)。

运行:uv run python chapters/ch03_chunking/semantic_chunking.py
依赖:核心依赖 + embedding(远程需 API Key,ollama 本地无需;无 Key 时优雅跳过)。

思路:句子切分 → 相邻句用 embedding 嵌入 → 计算余弦相似度 →
      在相似度「跌幅」超过阈值处切分,使每块主题内聚。
"""
from __future__ import annotations

import re
import sys

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    load_sample_docs,
    settings,
    setup_console,
)


def split_sentences(text: str) -> list[str]:
    """按句末标点切句(中英文兼顾)。"""
    parts = re.split(r"(?<=[。!?;.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def semantic_chunk(
    text: str,
    embedder,
    threshold_percentile: float = 50.0,
) -> list[str]:
    """语义分块:在相邻句相似度低于阈值处切分。

    threshold_percentile:用所有相邻相似度的百分位作为切分阈值(自适应)。
    """
    sentences = split_sentences(text)
    if len(sentences) <= 1:
        return sentences

    # 嵌入所有句子
    embs = embedder.embed(sentences)  # (n, d)
    # 相邻句相似度
    sims = np.array([
        cosine_similarity(embs[i], embs[i + 1].reshape(1, -1))[0]
        for i in range(len(embs) - 1)
    ])
    # 自适应阈值:取相似度的某百分位,低于它视为「主题切换」
    threshold = float(np.percentile(sims, threshold_percentile))

    chunks: list[str] = []
    current = [sentences[0]]
    for i, sim in enumerate(sims):
        if sim < threshold:
            chunks.append(" ".join(current))
            current = [sentences[i + 1]]
        else:
            current.append(sentences[i + 1])
    if current:
        chunks.append(" ".join(current))
    return chunks


def _has_api_access() -> bool:
    """判断当前提供方是否可联网调用 embedding。"""
    if settings.embed_provider == "ollama":
        return True  # 本地
    return bool(settings.embed_api_key)


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 3 章 · 语义分块(相邻句相似度)")
    print("=" * 60)

    if not _has_api_access():
        print("\n[跳过] 语义分块需要 embedding。请在 .env 配置 EMBED_API_KEY,")
        print("       或用本地 ollama(EMBED_PROVIDER=ollama)后重试。")
        print("       逻辑已实现,这里仅演示句子切分:")
        docs = load_sample_docs()
        sents = split_sentences(docs[0]["content"])
        print(f"       {docs[0]['source']} 切出 {len(sents)} 句,前 3 句:")
        for s in sents[:3]:
            print(f"         - {s[:50]}")
        return 0

    docs = load_sample_docs()
    text = docs[0]["content"]
    print(f"\n源文档:{docs[0]['source']}({len(text)} 字符)")

    embedder = get_embedder()
    print(f"嵌入器:{embedder}\n")

    chunks = semantic_chunk(text, embedder, threshold_percentile=50.0)
    print(f"[语义分块] 共 {len(chunks)} 块(按主题内聚切分):")
    for i, c in enumerate(chunks):
        print(f"\n  块{i}({len(c)}字): {c[:80]}...")

    print("\n[完成] 语义分块比定长更内聚,但需嵌入计算,成本更高。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
