"""第 9 章 示例:上下文组装(引用标注 + token 预算)。

运行:uv run python chapters/ch09_prompt_generation/context_assembly.py
依赖:核心(tiktoken)。离线可跑,无需 LLM。

把检索到的 chunk 组装成带引用、控预算的上下文,并生成最终 prompt。
"""
from __future__ import annotations

import sys

import tiktoken

from rag_tutorial import hashing_embed, load_sample_docs, setup_console

SYSTEM_PROMPT = """你是一名严谨的助手。请仅基于下方【检索上下文】回答问题。
- 回答时用 [1][2] 标注引用了哪些片段。
- 若上下文不足以回答,直接说明「根据现有资料无法回答」。
- 不要编造上下文中没有的信息。"""


def num_tokens(text: str, model: str = "gpt-4o-mini") -> int:
    """用 tiktoken 估算 token 数。"""
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def assemble_context(
    chunks: list[dict],
    max_tokens: int = 1500,
) -> tuple[str, list[dict]]:
    """把 chunk 组装成带引用的上下文串,控制 token 预算。

    chunks: [{"content","source","score"}],按相关性降序传入更佳。
    返回 (上下文串, 实际采用的 chunks)。
    """
    enc = tiktoken.get_encoding("cl100k_base")
    lines, kept = [], []
    used = 0
    for i, c in enumerate(chunks, start=1):
        line = f"[{i}] {c['content']}"
        t = len(enc.encode(line))
        if used + t > max_tokens:
            break  # 超预算则停止
        lines.append(line)
        kept.append({**c, "cite": i})
        used += t
    return "\n\n".join(lines), kept


def build_prompt(question: str, context: str) -> list[dict]:
    """组装最终 messages(OpenAI 格式)。"""
    user = f"【检索上下文】\n{context}\n\n【问题】{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 9 章 · 上下文组装(引用 + token 预算)")
    print("=" * 60)

    # 模拟检索结果(用 hashing_embed 做一次真实检索)
    from rag_tutorial import cosine_similarity
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    matrix = hashing_embed(texts, 256)
    query = "RAG 如何缓解幻觉"
    sims = cosine_similarity(hashing_embed(query, 256), matrix)
    order = sims.argsort()[::-1][:5]
    chunks = [
        {"content": texts[i], "source": metas[i]["source"], "score": float(sims[i])}
        for i in order
    ]

    context, kept = assemble_context(chunks, max_tokens=400)
    print(f"\n查询:{query}")
    print(f"检索到 {len(chunks)} 个候选,预算内采用 {len(kept)} 个\n")
    print("【组装后的上下文(带引用)】:")
    print(context[:300] + ("..." if len(context) > 300 else ""))

    messages = build_prompt(query, context)
    print(f"\n【最终 Prompt】token 数 ≈ {sum(num_tokens(m['content']) for m in messages)}")
    print(f"  system: {messages[0]['content'][:40]}...")
    print(f"  user: {messages[1]['content'][:80]}...")

    print("\n[完成] 上下文组装完成,带引用标注与预算控制,可直接喂 LLM。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
