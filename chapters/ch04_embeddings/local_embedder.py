"""第 4 章 示例:本地 sentence-transformers 嵌入(无需 API Key)。

运行:uv run python chapters/ch04_embeddings/local_embedder.py
依赖:需先 `uv sync --group ch04`(安装 sentence-transformers、scikit-learn)。
      首次运行会从 HuggingFace 下载模型(约 100MB),需网络。

封装 LocalEmbedder 类,接口与共享 BaseEmbedder 一致(.embed() / .dim),
可无缝替换 get_embedder()。适合隐私敏感 / 无 API / 离线场景。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import cosine_similarity, setup_console


class LocalEmbedder:
    """基于 sentence-transformers 的本地嵌入器。

    接口与 rag_tutorial.BaseEmbedder 一致:.embed(text_or_list) -> np.ndarray, .dim。
    """

    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "未安装 sentence-transformers。请先运行:uv sync --group ch04"
            ) from e
        print(f"[加载模型] {model_name}(首次需下载,请稍候)...")
        self.model = SentenceTransformer(model_name)
        self._dim = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: str | list[str]) -> np.ndarray:
        single = isinstance(texts, str)
        vecs = self.model.encode([texts] if single else texts, normalize_embeddings=True)
        arr = np.asarray(vecs, dtype=np.float32)
        return arr[0] if single else arr

    @property
    def dim(self) -> int:
        return self._dim

    def __repr__(self) -> str:
        return f"<LocalEmbedder dim={self._dim}>"


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 4 章 · 本地 sentence-transformers 嵌入")
    print("=" * 60)

    try:
        embedder = LocalEmbedder()
    except ImportError as e:
        print(f"\n[跳过] {e}")
        return 0
    except Exception as e:  # noqa: BLE001  下载失败等
        print(f"\n[模型加载/下载失败] {type(e).__name__}: {e}")
        print("请检查网络,或换用更小模型(如 'sentence-transformers/all-MiniLM-L6-v2')。")
        return 0

    sentences = [
        "什么是 RAG?",
        "检索增强生成是什么意思?",
        "RAG 如何缓解幻觉?",
        "今天天气怎么样?",
    ]
    print(f"\n嵌入器:{embedder}")
    embs = embedder.embed(sentences)
    print(f"向量形状:{embs.shape}\n")

    sim = cosine_similarity(embs, embs)
    print("余弦相似度矩阵(已归一化,所以 cosine == dot):")
    for i, row in enumerate(sim):
        cells = "  ".join(f"{v:5.2f}" for v in row)
        print(f"  s{i} | {cells}")

    print(f"\n  sim(s0,s1) 同义 = {sim[0, 1]:.3f}  sim(s0,s3) 无关 = {sim[0, 3]:.3f}")
    print("\n[完成] 本地嵌入无需 API Key,数据不出本机,接口与共享 embedder 一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
