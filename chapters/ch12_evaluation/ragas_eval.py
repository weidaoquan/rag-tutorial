"""第 12 章 示例:用 RAGAS 库评估 RAG。

运行:uv run python chapters/ch12_evaluation/ragas_eval.py
依赖:需先 `uv sync --group ch12`(ragas、datasets)。RAGAS 会自动用 .env 中的 OpenAI 兼容配置。

对一组 (question, answer, contexts, ground_truth) 跑 faithfulness / answer_relevancy /
context_precision / context_recall 四项指标。
"""
from __future__ import annotations

import sys

from rag_tutorial import settings, setup_console

# 示例评估样本(真实场景由 build_testset.py 生成 + RAG 系统产出 answer)
SAMPLES = {
    "question": ["RAG 主要解决大模型的哪些固有局限?"],
    "answer": ["RAG 主要解决知识截止、幻觉和私有知识缺失三个问题。"],
    "contexts": [["RAG 缓解大模型的三个固有局限:知识截止、幻觉、私有知识缺失。"]],
    "ground_truth": ["知识截止、幻觉、私有知识缺失。"],
}


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 12 章 · RAGAS 库评估")
    print("=" * 60)

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError:
        print("\n[跳过] 未安装 ragas/datasets。请先运行:uv sync --group ch12")
        return 0

    if not has_llm():
        print("\n[跳过] RAGAS 评估需要 LLM(作为 judge)。请配置 LLM_API_KEY。")
        return 0

    ds = Dataset.from_dict(SAMPLES)
    print(f"\n评估样本数:{len(ds)}")
    print(f"问题:{SAMPLES['question'][0]}\n")

    try:
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        )
    except Exception as e:  # noqa: BLE001  RAGAS 版本/配置差异较多
        print(f"\n[评估失败] {type(e).__name__}: {e}")
        print("RAGAS 对 LLM/embedding 配置较敏感,请确认 .env 中 OpenAI 兼容配置可用。")
        print("也可改用 custom_metrics.py(从零实现,依赖更少)。")
        return 0

    print("RAGAS 评估结果:")
    for k, v in result.items():
        print(f"  {k}: {v:.3f}")
    print("\n[完成] RAGAS 一键产出检索+生成四项指标,适合批量评估。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
