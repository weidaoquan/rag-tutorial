"""统一 LLM 抽象层。

核心思想:OpenAI / Ollama / 智谱 GLM / DeepSeek 都提供「OpenAI 兼容接口」,
因此只需一个 `OpenAICompatibleLLM` 实现,通过切换 base_url / api_key / model 即可适配全部提供方。
这样教程代码与提供方解耦,学习者切换模型只改 .env,不改代码。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from openai import OpenAI

from .config import settings


class BaseLLM(ABC):
    """LLM 抽象基类。所有章节通过本接口调用模型,不直接依赖具体 SDK。"""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """同步对话。messages 为 OpenAI 消息格式 [{role, content}, ...]。"""

    @abstractmethod
    def stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> Iterator[str]:
        """流式对话,逐 token 产出文本片段。"""


class OpenAICompatibleLLM(BaseLLM):
    """适配所有 OpenAI 兼容接口的统一实现。"""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.model = model or settings.llm_model
        # Ollama 本地无需 key,占位即可;远程服务必须提供真实 key
        self.client = OpenAI(
            base_url=base_url or (settings.llm_base_url or None),
            api_key=api_key or (settings.llm_api_key or "ollama"),
        )

    def chat(self, messages, temperature=0.7, **kwargs) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            **kwargs,
        )
        return resp.choices[0].message.content or ""

    def stream(self, messages, **kwargs) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
            **kwargs,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    def __repr__(self) -> str:
        return f"<OpenAICompatibleLLM model={self.model!r}>"


# 预置提供方默认配置;可被 .env 或调用参数覆盖
PROVIDERS: dict[str, dict[str, str]] = {
    "openai": {
        "model": "gpt-4o-mini",
    },
    "ollama": {
        "model": "qwen2.5:7b",
        "base_url": "http://localhost:11434/v1",
        "api_key": "ollama",
    },
    "zhipu": {
        "model": "glm-4-flash",
        "base_url": "https://open.bigmodel.cn/api/paas/v4/",
    },
    "deepseek": {
        "model": "deepseek-chat",
        "base_url": "https://api.deepseek.com",
    },
}


def get_llm(provider: str | None = None, **overrides: Any) -> BaseLLM:
    """获取 LLM 实例。

    优先级(从高到低):调用参数 overrides > .env > PROVIDERS 默认值。
    provider 为空时取 settings.llm_provider。
    """
    provider = provider or settings.llm_provider
    cfg: dict[str, Any] = {"model": settings.llm_model}
    if settings.llm_base_url:
        cfg["base_url"] = settings.llm_base_url
    if settings.llm_api_key:
        cfg["api_key"] = settings.llm_api_key
    # 叠加提供方默认值(不覆盖已由 .env 设定的项)
    cfg.update(PROVIDERS.get(provider, {}))
    # 调用参数优先级最高
    cfg.update(overrides)
    return OpenAICompatibleLLM(**cfg)
