"""第 11 章 示例:用 LangGraph 编排自纠正 RAG(框架对比)。

运行:uv run python chapters/ch11_agentic_rag/langgraph_demo.py
依赖:需先 `uv sync --group ch11`(langgraph、langchain、langchain-openai)。

用 StateGraph 把「检索→评估→改写」声明为节点与条件边,
对比 self_corrective_rag.py 的手写 if-else 编排。
无依赖或无 Key 时友好跳过。
"""
from __future__ import annotations

import sys
from typing import TypedDict

from rag_tutorial import setup_console
from common import build_corpus, get_embed_fn, has_llm, lexical_relevance, retrieve


class State(TypedDict):
    question: str
    query: str
    doc: str
    relevant: bool
    rounds: int


def make_graph():
    """构建 LangGraph 状态机。"""
    from langgraph.graph import StateGraph, END

    texts, metas = build_corpus()
    embed_fn = get_embed_fn()
    matrix = embed_fn(texts)

    def retrieve_node(state: State) -> dict:
        results = retrieve(state["query"], embed_fn, matrix, texts, metas, top_k=1)
        return {"doc": results[0]["content"] if results else ""}

    def grade_node(state: State) -> dict:
        relevant = lexical_relevance(state["query"], state["doc"]) >= 0.25
        return {"relevant": relevant, "rounds": state["rounds"] + 1}

    def rewrite_node(state: State) -> dict:
        # 简化:演示中改写为追加「技术原理」(真实用 LLM)
        return {"query": state["query"] + " 技术原理"}

    def should_retry(state: State) -> str:
        if state["relevant"]:
            return END
        if state["rounds"] >= 3:
            return END
        return "rewrite"

    g = StateGraph(State)
    g.add_node("retrieve", retrieve_node)
    g.add_node("grade", grade_node)
    g.add_node("rewrite", rewrite_node)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade")
    g.add_conditional_edges("grade", should_retry, {"rewrite": "rewrite", END: END})
    g.add_edge("rewrite", "retrieve")
    return g.compile()


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 11 章 · LangGraph 编排自纠正 RAG")
    print("=" * 60)

    try:
        from langgraph.graph import StateGraph  # noqa: F401
    except ImportError:
        print("\n[跳过] 未安装 langgraph。请先运行:uv sync --group ch11")
        return 0

    app = make_graph()
    init: State = {"question": "火星探测器", "query": "火星探测器的轨道参数是多少", "doc": "", "relevant": False, "rounds": 0}
    print(f"\n初始查询:{init['query']}(故意无关)\n运行状态机:\n")

    final = app.invoke(init)
    print(f"  最终轮数:{final['rounds']}")
    print(f"  最终相关:{final['relevant']}")
    print(f"  最终文档(节选):{final['doc'][:60]}...")

    print("\n[完成] LangGraph 用节点+条件边声明流程,比手写 if-else 更清晰、可可视化。")
    print("       逻辑等价于 self_corrective_rag.py,适合复杂多步 Agent 编排。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
