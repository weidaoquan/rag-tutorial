"""第 11 章 示例:路由式 RAG。

运行:uv run python chapters/ch11_agentic_rag/router_rag.py
依赖:核心。路由器优先用 LLM 分类,无 Key 时回退关键词规则路由(离线可演示)。

按问题类型把查询分发到不同「检索源」(此处用语料子集模拟)。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console
from common import build_corpus, get_embed_fn, has_llm, llm_chat, retrieve

ROUTE_PROMPT = """判断下面问题应路由到哪个检索源,只输出其中一个词:
- knowledge_base(事实/概念/原理类问题)
- web_search(最新资讯/时效性强的问题)
- sql_db(精确数值/统计类问题)
问题:{question}
路由:"""

# 关键词规则路由(离线回退)
KEYWORD_RULES = {
    "web_search": ["最新", "今天", "现在", "2025", "2026", "当前", "实时"],
    "sql_db": ["多少", "统计", "数量", "销售额", "总数", "平均"],
}


def route_by_keywords(query: str) -> str:
    for source, kws in KEYWORD_RULES.items():
        if any(k in query for k in kws):
            return source
    return "knowledge_base"


def route(query: str) -> str:
    raw = llm_chat([{"role": "user", "content": ROUTE_PROMPT.format(question=query)}])
    if raw is None:
        return route_by_keywords(query)
    for src in ("knowledge_base", "web_search", "sql_db"):
        if src in raw:
            return src
    return route_by_keywords(query)


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 11 章 · 路由式 RAG")
    print("=" * 60)

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)
    mode = "LLM 路由" if has_llm() else "关键词规则路由(离线回退)"
    print(f"路由模式:{mode}\n")

    queries = [
        "什么是 RAG 的幻觉问题?",       # → knowledge_base
        "2026 年 RAG 最新进展?",         # → web_search
        "公司知识库有多少篇文档?",       # → sql_db
    ]
    for q in queries:
        src = route(q)
        print(f"查询:{q}")
        print(f"  路由到 → {src}")
        if src == "knowledge_base":
            for r in retrieve(q, embed_fn, matrix, texts, metas, top_k=2):
                print(f"    [{r['score']:.3f}] {r['source']}: {r['content'][:40]}...")
        else:
            print(f"    (本演示无 {src} 源;实际会查询对应数据源)")
        print()

    print("[完成] 路由式 RAG 按问题类型分发,避免单一检索源的盲区。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
