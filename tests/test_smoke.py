"""烟雾测试:验证共享抽象层核心函数可用(纯离线,无需 API Key)。"""
from __future__ import annotations

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    format_sources,
    get_embedder,
    get_llm,
    hashing_embed,
    load_sample_docs,
    settings,
    tokenize,
)


def test_hashing_embed_single():
    v = hashing_embed("hello world", dim=64)
    assert v.shape == (64,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5  # 已归一化


def test_hashing_embed_batch():
    m = hashing_embed(["a", "b", "c"], dim=64)
    assert m.shape == (3, 64)


def test_cosine_similarity():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    sims = cosine_similarity(a, b)
    assert abs(sims[0] - 1.0) < 1e-5
    assert abs(sims[1]) < 1e-5


def test_tokenize():
    toks = tokenize("RAG 很好")
    assert "rag" in toks
    assert "好" in toks


def test_load_sample_docs():
    docs = load_sample_docs()
    assert len(docs) >= 1
    assert all("content" in d and "source" in d for d in docs)


def test_format_sources():
    out = format_sources([{"content": "ctx", "source": "doc.md", "score": 0.9}])
    assert "doc.md" in out and "ctx" in out


def test_provider_factory():
    # 构造对象不联网,各提供方均可实例化
    for p in ("openai", "ollama", "zhipu", "deepseek"):
        assert get_llm(p) is not None
    for p in ("openai", "ollama", "zhipu"):
        assert get_embedder(p) is not None


def test_settings_paths():
    assert settings.project_root.exists()
    assert settings.sample_docs_dir.exists()
