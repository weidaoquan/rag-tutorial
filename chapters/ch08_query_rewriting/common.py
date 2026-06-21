"""第 8 章 共享:检索管线与 LLM 调用封装(供同目录脚本 import)。

把重复的「加载语料 / 嵌入 / 检索 / LLM 调用」样板集中在此,
各脚专注展示查询改写逻辑本身。
"""
from __future__ import annotations

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    get_llm,
    hashing_embed,
    load_sample_docs,
    settings,
)


def has_llm() -> bool:
    """当前提供方是否能联网调用 LLM(ollama 本地无需 key)。"""
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def get_embed_fn():
    """有 Key 用真实嵌入,否则特征哈希(离线)。"""
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        emb = get_embedder()
        return emb.embed
    return lambda t: hashing_embed(t, 256)


def build_corpus() -> tuple[list[str], list[dict]]:
    """加载语料,按段落切成 (texts, metas)。"""
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    return texts, metas


def retrieve(query: str, embed_fn, matrix, texts, metas, top_k: int = 3) -> list[dict]:
    """用 embed_fn 检索 top_k,返回 [{score, content, source}]。"""
    qv = embed_fn(query)
    sims = cosine_similarity(qv, matrix)
    order = sims.argsort()[::-1][:top_k]
    return [
        {"score": float(sims[i]), "content": texts[i], "source": metas[i]["source"]}
        for i in order
    ]


def llm_chat(messages: list[dict], temperature: float = 0.3) -> str | None:
    """调用 LLM;不可用则返回 None。"""
    if not has_llm():
        return None
    return get_llm().chat(messages, temperature=temperature)


def dedupe(results: list[dict]) -> list[dict]:
    """按 content 去重(多查询合并用)。"""
    seen, out = set(), []
    for r in results:
        if r["content"] not in seen:
            seen.add(r["content"])
            out.append(r)
    return out
