"""rag_tutorial:RAG 教程共享抽象层。

统一封装 LLM、Embedding 的多提供方接入,供各章节代码复用。
所有章节通过 `from rag_tutorial import get_llm, get_embedder` 获取统一接口。
"""
from .config import settings
from .llm import BaseLLM, get_llm, PROVIDERS
from .embeddings import BaseEmbedder, get_embedder, EMBED_PROVIDERS
from .utils import (
    cosine_similarity,
    format_sources,
    hashing_embed,
    load_sample_docs,
    pretty_print,
    setup_console,
    tokenize,
)

__all__ = [
    "settings",
    "BaseLLM", "get_llm", "PROVIDERS",
    "BaseEmbedder", "get_embedder", "EMBED_PROVIDERS",
    "cosine_similarity", "format_sources", "hashing_embed",
    "load_sample_docs", "pretty_print", "setup_console", "tokenize",
]

__version__ = "0.1.0"
