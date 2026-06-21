"""第 12 章 示例:用 LLM 从文档自动生成评估测试集。

运行:uv run python chapters/ch12_evaluation/build_testset.py
依赖:核心(需 LLM;无 Key 时展示 prompt 与示例测试集)。

生成 {question, ground_truth, context} 三元组,供 RAGAS / 自定义指标评估。
"""
from __future__ import annotations

import json
import sys

from rag_tutorial import get_llm, load_sample_docs, settings, setup_console

GEN_PROMPT = """基于下面这段文档,生成 1 个适合考察 RAG 检索的问题,以及该段文档能支撑的标准答案。
只输出 JSON,不要解释:
{{"question": "...", "ground_truth": "..."}}
文档:{passage}"""

SAMPLE_TESTSET = [
    {
        "question": "RAG 主要解决大模型的哪三个固有局限?",
        "ground_truth": "知识截止、幻觉、私有知识缺失。",
        "context": "",
    },
    {
        "question": "BM25 相比语义检索的优势是什么?",
        "ground_truth": "对精确关键词匹配敏感、无需模型、可解释。",
        "context": "",
    },
]


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def gen_qa(passage: str) -> dict | None:
    raw = get_llm().chat(
        [{"role": "user", "content": GEN_PROMPT.format(passage=passage)}], temperature=0.0
    )
    try:
        data = json.loads(raw.strip().strip("`").strip())
        if "question" in data and "ground_truth" in data:
            data["context"] = passage
            return data
    except json.JSONDecodeError:
        pass
    return None


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 12 章 · 自动构建评估测试集")
    print("=" * 60)

    docs = load_sample_docs()
    passages = [d["content"].split("\n\n")[1] for d in docs if "\n\n" in d["content"]]
    print(f"\n语料段落数:{len(passages)}")
    print(f"[生成 prompt]\n  {GEN_PROMPT.format(passage=passages[0][:50]+'...')}\n")

    if not has_llm():
        print("[跳过生成] 无 LLM Key。展示示例测试集结构:")
        for i, t in enumerate(SAMPLE_TESTSET, 1):
            print(f"  {i}. Q: {t['question']}")
            print(f"     A: {t['ground_truth']}")
        print("\n[完成] 配 Key 后可自动批量生成测试集。")
        return 0

    testset = []
    for p in passages[:3]:
        qa = gen_qa(p)
        if qa:
            testset.append(qa)
    print(f"[LLM 生成 {len(testset)} 条测试集]:")
    for i, t in enumerate(testset, 1):
        print(f"  {i}. Q: {t['question']}")
        print(f"     A: {t['ground_truth']}")
    print("\n[完成] 测试集用于后续 faithfulness / context 等指标评估。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
