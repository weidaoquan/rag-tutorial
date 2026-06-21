"""第 12 章 示例:从零实现 faithfulness 与 answer relevance(LLM-as-judge)。

运行:uv run python chapters/ch12_evaluation/custom_metrics.py
依赖:核心(需 LLM;无 Key 时展示评估 prompt 与示例)。

faithfulness:把答案拆成原子陈述,逐一判断是否被上下文支持,支持比例即分数。
answer_relevance:从答案反推问题,与原问题相似度(简化:LLM 直接判断切题度)。
"""
from __future__ import annotations

import sys

from rag_tutorial import get_llm, settings, setup_console

FAITH_PROMPT = """判断【答案】中的每个陈述是否被【上下文】支持。
先把答案拆成原子陈述,逐条判断,最后输出支持比例(0~1)。
只输出 JSON:{{"claims": ["陈述1","陈述2"], "supported": [true,false], "score": 0.5}}
【上下文】{context}
【答案】{answer}"""

RELEV_PROMPT = """判断【答案】是否切题回答了【问题】,有无冗余跑题。
只输出 JSON:{{"score": 0.8, "reason": "..."}}(score 0~1,越高越切题)
【问题】{question}
【答案】{answer}"""


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def faithfulness(answer: str, context: str) -> float | None:
    """返回忠实度 0~1;无 LLM 返回 None。"""
    import json
    raw = get_llm().chat(
        [{"role": "user", "content": FAITH_PROMPT.format(context=context, answer=answer)}],
        temperature=0.0,
    )
    try:
        return float(json.loads(raw.strip().strip("`").strip())["score"])
    except (json.JSONDecodeError, KeyError, ValueError):
        return None


def answer_relevance(answer: str, question: str) -> float | None:
    import json
    raw = get_llm().chat(
        [{"role": "user", "content": RELEV_PROMPT.format(question=question, answer=answer)}],
        temperature=0.0,
    )
    try:
        return float(json.loads(raw.strip().strip("`").strip())["score"])
    except (json.JSONDecodeError, KeyError, ValueError):
        return None


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 12 章 · 自定义指标(faithfulness / answer relevance)")
    print("=" * 60)

    context = "RAG 通过让回答锚定在检索到的真实文档上,显著降低幻觉。RAG 缓解知识截止与私有知识缺失。"
    question = "RAG 如何降低幻觉?"
    answer_good = "RAG 把回答锚定在检索到的真实文档上,从而降低幻觉。"
    answer_hallucinate = "RAG 通过微调模型参数来降低幻觉,并使用量子计算加速检索。"

    print(f"\n【上下文】{context}")
    print(f"【问题】{question}")
    print(f"【好答案】{answer_good}")
    print(f"【幻觉答案】{answer_hallucinate}\n")

    if not has_llm():
        print("[跳过评估] 无 LLM Key。展示评估 prompt:")
        print(f"  faithfulness prompt:\n    {FAITH_PROMPT.format(context='...', answer='...')[:80]}...")
        print(f"  relevance prompt:\n    {RELEV_PROMPT.format(question='...', answer='...')[:80]}...")
        print("\n  预期:好答案 faithfulness≈1.0;幻觉答案 faithfulness<0.5(量子计算等不被支持)。")
        print("\n[完成] 配 Key 后可自动打分。")
        return 0

    for label, ans in [("好答案", answer_good), ("幻觉答案", answer_hallucinate)]:
        f = faithfulness(ans, context)
        r = answer_relevance(ans, question)
        print(f"  [{label}] faithfulness={f}, answer_relevance={r}")

    print("\n[完成] 幻觉答案的 faithfulness 应明显低于好答案,体现幻觉检测能力。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
