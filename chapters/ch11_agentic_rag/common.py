"""第 11 章 共享:检索管线与 LLM 封装(供同目录脚本 import)。"""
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
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def get_embed_fn():
    if settings.embed_provider == "ollama" or settings.embed_api_key:
        return get_embedder().embed
    return lambda t: hashing_embed(t, 256)  # noqa: E731


def build_corpus():
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    return texts, metas


def retrieve(query, embed_fn, matrix, texts, metas, top_k=3):
    sims = cosine_similarity(embed_fn(query), matrix)
    order = sims.argsort()[::-1][:top_k]
    return [
        {"score": float(sims[i]), "content": texts[i], "source": metas[i]["source"]}
        for i in order
    ]


def llm_chat(messages, temperature=0.2):
    if not has_llm():
        return None
    return get_llm().chat(messages, temperature=temperature)


def _ngram_tokens(text: str) -> set[str]:
    """英文按词、中文按二元组,避免单字误匹配(供词法相关度评估)。"""
    import re
    text = text.lower()
    toks = re.findall(r"[a-z]+", text)
    cjk = re.findall(r"[一-龥]", text)
    toks += [cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)]
    return set(toks)


def lexical_relevance(query: str, doc: str) -> float:
    """词法相关度(离线回退评估用):查询二元组在文档中的覆盖率。"""
    qt = _ngram_tokens(query)
    if not qt:
        return 0.0
    dt = _ngram_tokens(doc)
    return len(qt & dt) / len(qt)
