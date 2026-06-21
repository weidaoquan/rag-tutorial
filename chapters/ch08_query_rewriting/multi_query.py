"""第 8 章 示例:Multi-Query —— 多查询扩展与合并。

运行:uv run python chapters/ch08_query_rewriting/multi_query.py
依赖:核心(需 LLM 才能生成多查询;无 Key 时用原查询演示)。

思路:让 LLM 把原查询改写成 N 个不同角度的子查询,分别检索,合并去重。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, dedupe, get_embed_fn, has_llm, llm_chat, retrieve

MQ_PROMPT = """你是查询改写助手。把下面的问题改写成 {n} 个不同角度的检索查询,
每行一个,用于从技术文档库中召回更多相关内容。只输出查询,不要编号和解释。
原问题:{question}
"""


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 8 章 · Multi-Query(多查询扩展)")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    query = "如何评估 RAG 系统的好坏"
    n = 3
    print(f"\n原查询:{query}(生成 {n} 个子查询)\n")

    raw = llm_chat([{"role": "user", "content": MQ_PROMPT.format(n=n, question=query)}])
    if raw is None:
        print("[跳过改写] 无 LLM Key,用原查询演示检索流程。")
        sub_queries = [query]
    else:
        sub_queries = [q.strip() for q in raw.strip().split("\n") if q.strip()][:n]
        print("[LLM 生成的子查询]:")
        for i, sq in enumerate(sub_queries, 1):
            print(f"  {i}. {sq}")
        print()

    # 各子查询分别检索,合并去重
    all_results = []
    for sq in sub_queries:
        all_results.extend(retrieve(sq, embed_fn, matrix, texts, metas, top_k=3))
    merged = dedupe(all_results)[:5]

    print("[多查询合并后] top-5(去重):")
    for r in merged:
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    baseline = retrieve(query, embed_fn, matrix, texts, metas, top_k=5)
    print("\n[对比] 单查询 top-5:")
    for r in baseline:
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    print("\n[完成] 多查询从不同角度召回,合并后覆盖更广。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
