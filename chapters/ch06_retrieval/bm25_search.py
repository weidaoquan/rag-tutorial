"""第 6 章 示例:BM25 关键词检索。

运行:uv run python chapters/ch06_retrieval/bm25_search.py
依赖:需先 `uv sync --group ch06`(安装 rank-bm25)。

演示精确词匹配检索,对比语义检索的差异(尤其对专有名词)。
"""
from __future__ import annotations

import sys

from rag_tutorial import load_sample_docs, setup_console, tokenize


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 6 章 · BM25 关键词检索")
    print("=" * 60)

    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        print("\n[跳过] 未安装 rank-bm25。请先运行:uv sync --group ch06")
        return 0

    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})

    # BM25 需要 token 化的语料
    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    print(f"建好 BM25 索引,共 {len(texts)} 段\n")

    queries = [
        "HNSW 算法",                 # 专有名词(BM25 强项)
        "RAG 幻觉",                  # 关键词组合
        "检索增强生成是什么",         # BM25 不懂同义(弱项)
    ]
    for q in queries:
        scores = bm25.get_scores(tokenize(q))
        order = scores.argsort()[::-1][:3]
        print(f"查询:{q}")
        for i in order:
            print(f"  [{scores[i]:.3f}] {metas[i]['source']}: {texts[i][:50]}...")
        print()

    print("[完成] BM25 精确匹配强(专有名词命中准),但不懂同义。")
    print("       与语义检索互补 → 下一文件用 RRF 融合。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
