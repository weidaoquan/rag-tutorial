"""第 10 章 示例:用 LLM 抽取实体关系三元组。

运行:uv run python chapters/ch10_graph_rag/kg_extraction.py
依赖:核心(需 LLM;无 Key 时展示 prompt 与示例三元组结构)。

Graph RAG 索引阶段的核心:把非结构化文本转成 (head, relation, tail) 三元组。
"""
from __future__ import annotations

import json
import sys

from rag_tutorial import get_llm, load_sample_docs, settings, setup_console

EXTRACT_PROMPT = """从下面文本中抽取实体关系三元组,只输出 JSON 数组,不要解释:
[{{"head": "实体1", "relation": "关系", "tail": "实体2"}}]
关系示例:属于、包含、解决、依赖、对比、是...的方法。
文本:{passage}"""

# 示例三元组(无 LLM 时演示图谱结构用)
SAMPLE_TRIPLES = [
    {"head": "RAG", "relation": "缓解", "tail": "幻觉"},
    {"head": "RAG", "relation": "缓解", "tail": "知识截止"},
    {"head": "RAG", "relation": "包含", "tail": "检索"},
    {"head": "RAG", "relation": "包含", "tail": "生成"},
    {"head": "检索", "relation": "使用", "tail": "向量数据库"},
    {"head": "检索", "relation": "使用", "tail": "嵌入模型"},
    {"head": "向量数据库", "relation": "例如", "tail": "FAISS"},
    {"head": "向量数据库", "relation": "例如", "tail": "Chroma"},
    {"head": "RAG", "relation": "对比", "tail": "微调"},
    {"head": "混合检索", "relation": "融合", "tail": "语义检索"},
    {"head": "混合检索", "relation": "融合", "tail": "BM25"},
]


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def extract_triples(passage: str) -> list[dict]:
    """用 LLM 抽取三元组。"""
    prompt = EXTRACT_PROMPT.format(passage=passage)
    raw = get_llm().chat([{"role": "user", "content": prompt}], temperature=0.0)
    try:
        data = json.loads(raw.strip().strip("`").strip())
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass
    return []


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 10 章 · 实体关系三元组抽取")
    print("=" * 60)

    docs = load_sample_docs()
    passage = docs[0]["content"].split("\n\n")[1]  # 取一段
    print(f"\n输入文本(节选):\n  {passage[:80]}...\n")
    print(f"[抽取 prompt]\n  {EXTRACT_PROMPT.format(passage=passage[:60]+'...')}\n")

    if not has_llm():
        print("[跳过抽取] 无 LLM Key。展示示例三元组结构(供 graph_rag.py 建图):")
        for t in SAMPLE_TRIPLES:
            print(f"  ({t['head']}) -[{t['relation']}]-> ({t['tail']})")
        print("\n[完成] 配 Key 后可对真实文本抽取三元组。")
        return 0

    triples = extract_triples(passage)
    print(f"[LLM 抽取到 {len(triples)} 个三元组]:")
    for t in triples:
        print(f"  ({t.get('head')}) -[{t.get('relation')}]-> ({t.get('tail')})")
    print("\n[完成] 三元组可喂给 graph_rag.py 构建知识图谱。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
