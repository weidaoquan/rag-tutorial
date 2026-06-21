"""第 8 章 示例:Step-Back —— 后退一步查询。

运行:uv run python chapters/ch08_query_rewriting/step_back.py
依赖:核心(需 LLM 才能生成后退查询;无 Key 时用原查询演示)。

思路:具体问题往往依赖更抽象的背景。让 LLM 生成一个更抽象的「后退」查询,
先检索背景知识,再结合原查询回答。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, get_embed_fn, has_llm, llm_chat, retrieve

STEPBACK_PROMPT = """你是查询改写助手。针对下面这个具体问题,生成一个更抽象、更宏观的「后退」查询,
用于检索相关背景知识。只输出后退查询,不要解释。
具体问题:{question}
后退查询:"""


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 8 章 · Step-Back(后退一步查询)")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    query = "为什么 HNSW 比 IVF 召回高?"
    print(f"\n原查询:{query}\n")

    back = llm_chat([{"role": "user", "content": STEPBACK_PROMPT.format(question=query)}])
    if back is None:
        print("[跳过改写] 无 LLM Key,用原查询演示检索。")
        back = query
    else:
        print(f"[LLM 生成的后退查询]\n  {back}\n")

    # 用后退查询检索背景
    print("[用后退查询检索背景] top-3:")
    for r in retrieve(back, embed_fn, matrix, texts, metas, top_k=3):
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    print("\n[对比] 直接用原查询检索 top-3:")
    for r in retrieve(query, embed_fn, matrix, texts, metas, top_k=3):
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    print("\n[完成] Step-Back 补充背景知识,辅助具体问题回答。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
