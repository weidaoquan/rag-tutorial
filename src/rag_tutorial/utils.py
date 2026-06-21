"""通用工具函数:相似度计算、来源格式化、语料加载等。"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

import numpy as np

from .config import settings


def setup_console() -> None:
    """把标准输出/错误重配置为 UTF-8,解决 Windows 控制台(GBK)打印中文/emoji 乱码。

    每个示例脚本应在打印前调用一次。非 Windows 或不支持 reconfigure 时静默跳过。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def cosine_similarity(
    query: np.ndarray,
    docs: np.ndarray,
) -> np.ndarray:
    """计算余弦相似度。

    Args:
        query: 形状 (d,) 或 (nq, d) 的查询向量。
        docs: 形状 (n, d) 的文档向量矩阵。

    Returns:
        query 为 (d,) 时返回 (n,);为 (nq, d) 时返回 (nq, n)。
    """
    q = np.asarray(query, dtype=np.float32)
    d = np.asarray(docs, dtype=np.float32)
    eps = 1e-8

    if q.ndim == 1:
        q_norm = q / (np.linalg.norm(q) + eps)
        d_norm = d / (np.linalg.norm(d, axis=1, keepdims=True) + eps)
        return q_norm @ d_norm.T  # (n,)

    q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + eps)
    d_norm = d / (np.linalg.norm(d, axis=1, keepdims=True) + eps)
    return q_norm @ d_norm.T  # (nq, n)


def format_sources(sources: list[dict], top_k: int = 3) -> str:
    """把检索到的来源格式化为可放进 prompt 的文本。

    每个 source 形如 {"content": ..., "source": ..., "score": ...}。
    """
    lines = []
    for i, s in enumerate(sources[:top_k], 1):
        src = s.get("source", "?")
        score = s.get("score")
        score_str = f"(score={score:.3f})" if isinstance(score, float) else ""
        lines.append(f"[{i}] {src} {score_str}\n{s['content']}")
    return "\n\n".join(lines)


def load_sample_docs(directory: Path | None = None) -> list[dict]:
    """加载示例语料目录下的所有 .md/.txt 文件。

    返回 [{"source": 文件名, "content": 全文}, ...]。
    """
    directory = directory or settings.sample_docs_dir
    if not directory.exists():
        return []
    docs = []
    for path in sorted(directory.glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append({"source": path.name, "content": path.read_text(encoding="utf-8")})
    return docs


def pretty_print(title: str, text: str) -> None:
    """简单格式化打印(不依赖 rich 时的回退)。"""
    bar = "=" * 60
    print(f"\n{bar}\n{title}\n{bar}\n{text}\n")


def tokenize(text: str) -> list[str]:
    """简单分词:中文按字、英文按词(小写)。供 hashing_embed / BM25 等使用。"""
    text = text.lower()
    return re.findall(r"[a-z]+|[一-龥]", text)


def hashing_embed(texts, dim: int = 256) -> np.ndarray:
    """特征哈希嵌入:确定性、无需模型/API,供离线演示。

    每个词经 md5 哈希到 [0, dim) 的某维,符号位决定 ±1,累加后 L2 归一化。
    共享词多的文本 → 向量更接近 → 可演示语义检索机制(非真实语义,仅供离线 demo)。
    单条输入返回 (dim,),多条返回 (n, dim)。
    """
    single = isinstance(texts, str)
    inputs = [texts] if single else list(texts)
    vecs = np.zeros((len(inputs), dim), dtype=np.float32)
    for i, text in enumerate(inputs):
        for tok in tokenize(text):
            h = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(h[:4], "little") % dim
            sign = 1.0 if (h[4] & 1) == 0 else -1.0
            vecs[i, idx] += sign
    norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
    vecs /= norms
    return vecs[0] if single else vecs
