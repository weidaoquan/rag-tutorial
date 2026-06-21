"""第 9 章 示例:完整最小 RAG(检索 → 组装 → 生成)。

运行:uv run python chapters/ch09_prompt_generation/rag_minimal.py
依赖:核心。检索/组装离线可跑;生成需 LLM(无 Key 则展示检索与 prompt)。

这是前 8 章组件的「收尾串联」:加载 → 嵌入 → 检索 → 组装 → 生成。
"""
from __future__ import annotations

import sys

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    get_llm,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
)

from context_assembly import assemble_context, build_prompt


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def build_index():
    """加载语料 + 嵌入,返回 (texts, metas, matrix, embed_fn)。"""
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        embed_fn = get_embedder().embed
    else:
        embed_fn = lambda t: hashing_embed(t, 256)  # noqa: E731
    matrix = embed_fn(texts)
    return texts, metas, matrix, embed_fn


def retrieve(query, embed_fn, matrix, texts, metas, top_k=4):
    qv = embed_fn(query)
    sims = cosine_similarity(qv, matrix)
    order = sims.argsort()[::-1][:top_k]
    return [
        {"content": texts[i], "source": metas[i]["source"], "score": float(sims[i])}
        for i in order
    ]


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 9 章 · 完整最小 RAG")
    print("=" * 60)

    texts, metas, matrix, embed_fn = build_index()
    print(f"索引就绪:{len(texts)} 段\n")

    query = "RAG 和微调有什么区别?分别适合什么场景?"
    print(f"问题:{query}\n")

    chunks = retrieve(query, embed_fn, matrix, texts, metas, top_k=4)
    print("[检索] top-4:")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c['source']} (score={c['score']:.3f}): {c['content'][:45]}...")

    context, kept = assemble_context(chunks, max_tokens=800)
    messages = build_prompt(query, context)

    if not has_llm():
        print("\n[跳过生成] 无 LLM Key。已组装好的 prompt(可手动喂任意 LLM):")
        print(f"  system: {messages[0]['content'][:60]}...")
        print(f"  user(节选): {messages[1]['content'][:120]}...")
        print("\n[完成] 检索与组装完成,配 Key 后即可端到端生成。")
        return 0

    print("\n[生成] 调用 LLM...\n")
    answer = get_llm().chat(messages, temperature=0.3)
    print(answer)
    print(f"\n[完成] 端到端 RAG:检索 {len(kept)} 段 → 组装 → 生成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
