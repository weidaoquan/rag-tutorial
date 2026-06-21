"""第 11 章 示例:自纠正 RAG(CRAG 思路)。

运行:uv run python chapters/ch11_agentic_rag/self_corrective_rag.py
依赖:核心。评估/改写优先用 LLM,无 Key 时用词法评估 + 展示改写 prompt(离线演示)。

流程:检索 → 评估相关性 → 不相关则改写查询重检(最多 N 轮)。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, get_embed_fn, has_llm, llm_chat, lexical_relevance, retrieve

GRADE_PROMPT = """判断下方【文档】是否与【问题】相关足以支撑回答。只输出 relevant 或 irrelevant。
【问题】{question}
【文档】{doc}
判断:"""

REWRITE_PROMPT = """下面这个问题检索效果不好,请改写成一个更利于检索技术文档的查询。
只输出改写后的查询,不要解释。
原问题:{question}
改写:"""

THRESHOLD = 0.25  # 词法相关度阈值(离线回退用)


def grade(query: str, doc: str) -> bool:
    """评估文档是否相关。LLM 优先,否则词法回退。"""
    raw = llm_chat([{"role": "user", "content": GRADE_PROMPT.format(question=query, doc=doc[:200])}])
    if raw is not None:
        return "relevant" in raw.lower()
    return lexical_relevance(query, doc) >= THRESHOLD


def rewrite(query: str) -> str | None:
    """改写查询。无 LLM 返回 None。"""
    return llm_chat([{"role": "user", "content": REWRITE_PROMPT.format(question=query)}])


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 11 章 · 自纠正 RAG(评估 → 改写 → 重检)")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    query = "火星探测器的轨道参数是多少"  # 故意构造一个与语料无关的查询,触发纠正
    max_rounds = 3
    print(f"查询:{query}(故意无关,测试纠正)\n最大重试:{max_rounds} 轮\n")

    current_q = query
    for rnd in range(1, max_rounds + 1):
        results = retrieve(current_q, embed_fn, matrix, texts, metas, top_k=3)
        top = results[0]
        print(f"[第 {rnd} 轮] 检索 top1: {top['source']} (score={top['score']:.3f})")
        relevant = grade(current_q, top["content"])
        print(f"  评估: {'[相关]' if relevant else '[不相关]'}")
        if relevant:
            print(f"  → 检索足够,输出:{top['content'][:50]}...")
            print("\n[完成] 自纠正 RAG 在检索不足时改写重检,提升召回。")
            return 0
        # 不相关 → 改写
        new_q = rewrite(current_q)
        if new_q is None:
            print("  [无 LLM,无法改写] 离线演示到此。配 Key 后会改写查询并重新检索。")
            print("\n[完成] 展示了「检索→评估→(需改写)」循环结构。")
            return 0
        print(f"  → 改写查询: {current_q}  =>  {new_q}")
        current_q = new_q

    print(f"\n[达到最大轮数] 仍无相关结果 → 回退网络搜索 / 拒答。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
