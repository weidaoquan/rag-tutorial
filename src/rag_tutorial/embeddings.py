"""统一 Embedding 抽象层。

与 llm.py 同理:各提供方的 embedding 接口也兼容 OpenAI 格式,
故用一个 `OpenAICompatibleEmbedder` 统一适配。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from openai import OpenAI

from .config import settings


class BaseEmbedder(ABC):
    """Embedding 抽象基类。"""

    @abstractmethod
    def embed(self, texts: str | list[str]) -> np.ndarray:
        """返回 float32 向量。单条输入返回 (d,),多条返回 (n, d)。"""

    @property
    @abstractmethod
    def dim(self) -> int:
        """向量维度。"""


class OpenAICompatibleEmbedder(BaseEmbedder):
    """适配所有 OpenAI 兼容 embedding 接口的统一实现。"""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model or settings.embed_model
        self.client = OpenAI(
            base_url=base_url or (settings.embed_base_url or None),
            api_key=api_key or (settings.embed_api_key or "ollama"),
        )
        self._dim: int | None = None

    def embed(self, texts: str | list[str]) -> np.ndarray:
        single = isinstance(texts, str)
        inputs = [texts] if single else list(texts)
        # 批量请求(超大批次应在外部分批,这里按提供方上限简单切片)
        vecs: list[list[float]] = []
        for i in range(0, len(inputs), 64):
            batch = inputs[i : i + 64]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            vecs.extend(d.embedding for d in resp.data)
        arr = np.asarray(vecs, dtype=np.float32)
        if self._dim is None:
            self._dim = arr.shape[1]
        return arr[0] if single else arr

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self.embed("dimension probe").shape[0])
        return self._dim

    def __repr__(self) -> str:
        return f"<OpenAICompatibleEmbedder model={self.model!r} dim={self._dim}>"


EMBED_PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {
        "model": "text-embedding-3-small",
    },
    "ollama": {
        "model": "nomic-embed-text",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
    },
    "zhipu": {
        "model": "embedding-3",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
    },
}


def get_embedder(provider: str | None = None, **overrides: Any) -> BaseEmbedder:
    """获取 Embedder 实例。优先级同 get_llm。"""
    provider = provider or settings.embed_provider
    cfg: dict[str, Any] = {"model": settings.embed_model}
    if settings.embed_base_url:
        cfg["base_url"] = settings.embed_base_url
    if settings.embed_api_key:
        cfg["api_key"] = settings.embed_api_key
    cfg.update(EMBED_PROVIDERS.get(provider, {}))
    cfg.update(overrides)
    return OpenAICompatibleEmbedder(**cfg)
