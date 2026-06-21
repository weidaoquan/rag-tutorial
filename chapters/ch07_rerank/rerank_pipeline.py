"""第 7 章 示例:检索 → 重排 完整流水线。

运行:uv run python chapters/ch07_rerank/rerank_pipeline.py
依赖:核心即可跑(词法重排回退);装 ch07 组后用真实 Cross-Encoder。

流程:hashing_embed/get_embedder 粗排 top-N → reranker 精排 → top-k。
reranker 优先用 sentence-transformers CrossEncoder;不可用时回退词法重排(离线可演示)。
"""
from __future__ import annotations

import sys

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
    tokenize,
)


def lexical_rerank(query: str, docs: list[str]) -> list[float]:
    """词法重排(离线回退,演示用):查询词在文档中的覆盖与密度打分。

    非真实 cross-encoder,仅用于无模型时演示「重排」这一步对顺序的影响。
    """
    q_tokens = set(tokenize(query))
    scores = []
    for d in docs:
        d_tokens = tokenize(d)
        if not d_tokens:
            scores.append(0.0)
            continue
        overlap = sum(1 for t in d_tokens if t in q_tokens)
        coverage = overlap / len(q_tokens) if q_tokens else 0.0
        density = overlap / len(d_tokens)
        scores.append(coverage + 0.5 * density)
    return scores


def get_reranker():
    """返回 (rerank_fn, 名称)。优先真实 Cross-Encoder,否则词法回退。"""
    try:
        from sentence_transformers import CrossEncoder
        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

        def _rerank(query, docs):
            return [float(s) for s in model.predict([(query, d) for d in docs])]

        return _rerank, "Cross-Encoder(ms-marco-MiniLM-L-6-v2)"
    except Exception:  # noqa: BLE001  未装依赖或下载失败
        return lexical_rerank, "词法重排(离线回退,演示用)"


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 7 章 · 检索 → 重排 流水线")
    print("=" * 60)

    embed_fn = (get_embedder().embed
                if (settings.embed_provider == "ollama" or settings.embed_api_key)
                else lambda t: hashing_embed(t, 256))

    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    matrix = embed_fn(texts)

    query = "RAG 如何缓解幻觉"
    qv = embed_fn(query)

    # 1) 粗排:向量召回 top-20
    sims = cosine_similarity(qv, matrix)
    cand_idx = sims.argsort()[::-1][:20]
    cand_texts = [texts[i] for i in cand_idx]
    print(f"查询:{query}")
    print(f"粗排(向量)召回 top-20\n")

    # 2) 精排:reranker 重排
    rerank_fn, reranker_name = get_reranker()
    print(f"重排器:{reranker_name}")
    rerank_scores = rerank_fn(query, cand_texts)
    ranked = sorted(zip(cand_idx, rerank_scores), key=lambda x: -x[1])[:5]

    print("\n重排后 top-5(喂给 LLM):")
    for rank, (idx, score) in enumerate(ranked, 1):
        print(f"  {rank}. [{score:.4f}] {metas[idx]['source']}: {texts[idx][:50]}...")

    # 对比粗排 top-5
    print("\n[对比] 粗排 top-5(未经重排):")
    for rank, idx in enumerate(cand_idx[:5], 1):
        print(f"  {rank}. {metas[idx]['source']}: {texts[idx][:50]}...")

    print("\n[完成] 重排把更相关的候选上提。装 ch07 组可用真实 Cross-Encoder。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
