"""配置管理:统一读取环境变量与 .env 文件。

设计要点:
- 所有提供方配置集中在 .env,代码不硬编码密钥。
- 每项都有合理默认值,方便开箱即用。
- `settings` 是全局单例,各模块直接导入使用。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 从项目根目录(本文件上三级)加载 .env
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env")


def _env(key: str, default: str = "") -> str:
    """读取环境变量,默认去掉首尾空白。"""
    return os.getenv(key, default).strip()


@dataclass(frozen=True)
class Settings:
    """全局配置。frozen=True 防止运行时被意外修改。"""

    # ---------- LLM ----------
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "openai"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "gpt-4o-mini"))
    llm_base_url: str = field(default_factory=lambda: _env("LLM_BASE_URL"))
    llm_api_key: str = field(default_factory=lambda: _env("LLM_API_KEY"))

    # ---------- Embedding ----------
    embed_provider: str = field(default_factory=lambda: _env("EMBED_PROVIDER", "openai"))
    embed_model: str = field(default_factory=lambda: _env("EMBED_MODEL", "text-embedding-3-small"))
    embed_base_url: str = field(default_factory=lambda: _env("EMBED_BASE_URL"))
    embed_api_key: str = field(default_factory=lambda: _env("EMBED_API_KEY"))

    # ---------- 路径 ----------
    project_root: Path = field(default_factory=lambda: _PROJECT_ROOT)

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def sample_docs_dir(self) -> Path:
        return self.data_dir / "sample_docs"


settings = Settings()
