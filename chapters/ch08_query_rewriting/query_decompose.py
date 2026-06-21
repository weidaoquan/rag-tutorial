"""第 8 章 示例:子问题分解检索。

运行:uv run python chapters/ch08_query_rewriting/query_decompose.py
依赖:核心(需 LLM 才能分解;无 Key 时用原查询演示)。

思路:把复杂/对比问题拆成多个可独立检索的子问题,分别检索,综合答案。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, dedupe, get_embed_fn, has_llm, llm_chat, retrieve

DECOMPOSE_PROMPT = """你是查询改写助手。把下面这个复杂问题拆成 {n} 个可独立检索的子问题,
每行一个,用于分别检索后综合。只输出子问题,不要编号和解释。
复杂问题:{question}
"""


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 8 章 · 子问题分解检索")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    query = "对比 RAG 和微调的成本与知识更新速度"
    n = 2
    print(f"\n原查询:{query}(分解为 {n} 个子问题)\n")

    raw = llm_chat([{"role": "user", "content": DECOMPOSE_PROMPT.format(n=n, question=query)}])
    if raw is None:
        print("[跳过分解] 无 LLM Key,用原查询演示检索。")
        sub_queries = [query]
    else:
        sub_queries = [q.strip() for q in raw.strip().split("\n") if q.strip()][:n]
        print("[LLM 分解的子问题]:")
        for i, sq in enumerate(sub_queries, 1):
            print(f"  {i}. {sq}")
        print()

    all_results = []
    for sq in sub_queries:
        all_results.extend(retrieve(sq, embed_fn, matrix, texts, metas, top_k=3))
    merged = dedupe(all_results)[:5]

    print("[各子问题检索合并后] top-5:")
    for r in merged:
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    print("\n[完成] 分解让对比/多跳问题各部分都能被检索到,再综合。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
