"""第 10 章 示例:用 networkx 构建知识图谱并做图检索。

运行:uv run python chapters/ch10_graph_rag/graph_rag.py
依赖:需先 `uv sync --group ch10`(networkx)。离线可跑(用示例三元组)。

演示:建图 → 实体定位 → k 跳邻域子图 → 多跳路径检索。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console

# 复用 kg_extraction 的示例三元组
from kg_extraction import SAMPLE_TRIPLES


def build_graph(triples: list[dict]):
    """用三元组构建无向图(关系作为边属性)。"""
    import networkx as nx

    g = nx.Graph()
    for t in triples:
        h, r, tl = t["head"], t["relation"], t["tail"]
        g.add_node(h)
        g.add_node(tl)
        g.add_edge(h, tl, relation=r)
    return g


def neighborhood(g, entity: str, k: int = 2):
    """取 entity 的 k 跳邻域子图。"""
    import networkx as nx
    if entity not in g:
        return []
    return list(nx.single_source_shortest_path_length(g, entity, cutoff=k).keys())


def find_path(g, src: str, dst: str):
    """找两实体间最短路径(多跳检索)。"""
    import networkx as nx
    try:
        return nx.shortest_path(g, source=src, target=dst)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 10 章 · 知识图谱与图检索(networkx)")
    print("=" * 60)

    try:
        import networkx  # noqa: F401
    except ImportError:
        print("\n[跳过] 未安装 networkx。请先运行:uv sync --group ch10")
        return 0

    g = build_graph(SAMPLE_TRIPLES)
    print(f"\n构建图谱:{g.number_of_nodes()} 个实体,{g.number_of_edges()} 条关系")
    print(f"实体:{sorted(g.nodes())}\n")

    # 1) 实体定位 + 邻域扩展
    entity = "RAG"
    neigh = neighborhood(g, entity, k=2)
    print(f"[1] 以「{entity}」为中心的 2 跳邻域:")
    for n in neigh:
        print(f"    - {n}")

    # 2) 多跳路径检索
    src, dst = "RAG", "FAISS"
    path = find_path(g, src, dst)
    print(f"\n[2] 多跳路径检索:「{src}」到「{dst}」")
    if path:
        print(f"    路径: {' -[*]-> '.join(path)}")
        print(f"    (解释:RAG 含检索,检索用向量数据库,FAISS 是向量数据库之一)")
    else:
        print("    无路径")

    # 3) 邻接关系列举
    print(f"\n[3] 「{entity}」的直接关系:")
    for nb in g.neighbors(entity):
        rel = g.edges[entity, nb]["relation"]
        print(f"    ({entity}) -[{rel}]-> ({nb})")

    print("\n[完成] 图检索擅长多跳与关系密集查询,补充向量检索的全局/关系盲区。")
    print("       真实场景用 kg_extraction.py 抽取三元组建图;大规模用社区摘要(微软 GraphRAG)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
