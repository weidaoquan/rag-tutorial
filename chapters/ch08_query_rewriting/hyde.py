"""第 8 章 示例:HyDE —— 假设性文档检索。

运行:uv run python chapters/ch08_query_rewriting/hyde.py
依赖:核心(需 LLM 才能改写;无 Key 时展示 prompt 与原查询检索)。

思路:先让 LLM 生成「假设性答案文档」,再用它(而非原查询)去检索,
桥接短查询与长文档的向量分布差异。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, get_embed_fn, has_llm, llm_chat, retrieve


HYDE_PROMPT = """请针对下面的问题,写一段 100 字左右的假设性答案文档。
要求:用陈述句,文风贴近技术文档,即使不确定也给出合理推测。
问题:{question}
假设性答案文档:"""


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 8 章 · HyDE(假设性文档检索)")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    query = "这玩意儿怎么解决幻觉?"
    print(f"\n原查询:{query}\n")

    # 1) 生成假设性文档
    prompt = HYDE_PROMPT.format(question=query)
    print(f"[HyDE prompt]\n{prompt}\n")

    hyde_doc = llm_chat([{"role": "user", "content": prompt}])
    if hyde_doc is None:
        print("[跳过改写] 无 LLM Key。用原查询演示检索(真实场景 HyDE 会改写):\n")
        hyde_doc = query
    else:
        print(f"[LLM 生成的假设文档]\n{hyde_doc}\n")

    # 2) 用假设文档检索
    results = retrieve(hyde_doc, embed_fn, matrix, texts, metas, top_k=3)
    print("[用假设文档检索] top-3:")
    for r in results:
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    # 3) 对比:直接用原查询检索
    baseline = retrieve(query, embed_fn, matrix, texts, metas, top_k=3)
    print("\n[对比] 直接用原查询检索 top-3:")
    for r in baseline:
        print(f"  [{r['score']:.3f}] {r['source']}: {r['content'][:50]}...")

    print("\n[完成] HyDE 用假设文档桥接 query-doc 差异,扩大召回。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
