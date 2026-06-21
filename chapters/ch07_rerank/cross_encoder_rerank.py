"""第 7 章 示例:Cross-Encoder 重排序。

运行:uv run python chapters/ch07_rerank/cross_encoder_rerank.py
依赖:需先 `uv sync --group ch07`(sentence-transformers)。首次下载模型,需网络。

Cross-Encoder 把 [query, doc] 拼接输入,捕获二者交互,比双塔更准。
用于对粗排候选精排。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 7 章 · Cross-Encoder 重排序")
    print("=" * 60)

    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        print("\n[跳过] 未安装 sentence-transformers。请先运行:uv sync --group ch07")
        return 0

    query = "RAG 如何缓解大模型的幻觉"
    # 候选:有的相关,有的「看着相关实则无关」
    candidates = [
        "RAG 通过让回答锚定在检索到的真实文档上,显著降低幻觉。",          # 相关
        "检索增强生成把检索与生成结合,缓解知识截止与幻觉问题。",          # 相关
        "大语言模型通过预训练学习语言规律,参数量决定能力。",              # 无关(提到模型但非幻觉)
        "幻觉是指模型编造不存在的事实,是 LLM 的固有局限。",              # 部分相关
        "向量数据库用于存储高维向量并支持相似度检索。",                    # 无关
    ]

    print(f"\n查询:{query}")
    print(f"\n加载 Cross-Encoder(ms-marco-MiniLM-L-6-v2,首次需下载)...")
    try:
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception as e:  # noqa: BLE001  下载失败
        print(f"\n[模型下载失败] {type(e).__name__}: {e}")
        print("请检查网络,或离线时改跑 rerank_pipeline.py(含词法重排回退)。")
        return 0

    pairs = [(query, c) for c in candidates]
    scores = model.predict(pairs)

    print("\n重排结果(Cross-Encoder 打分,越高越相关):")
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    for i, (c, s) in enumerate(ranked, 1):
        print(f"  {i}. [{float(s):.4f}] {c}")

    print("\n[完成] Cross-Encoder 对「无关但含关键词」的候选有效降权。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
