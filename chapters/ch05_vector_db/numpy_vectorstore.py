"""第 5 章 示例:从零用 numpy 实现向量数据库。

运行:uv run python chapters/ch05_vector_db/numpy_vectorstore.py
依赖:核心依赖(numpy)。无 API/无模型即可跑通。

内置 hashing_embed(特征哈希)作为离线确定性「伪嵌入」:
对每个词哈希到某维并加权 ±1,共享词多的文本向量更接近。
足以演示 add/search/save/load 检索机制;真实语义嵌入可换 get_embedder().embed。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from rag_tutorial import (
    cosine_similarity,
    hashing_embed,
    load_sample_docs,
    settings,
    setup_console,
)


class SimpleVectorStore:
    """从零实现的向量库:add / search / save / load。"""

    def __init__(self, dim: int, embed_fn=None) -> None:
        self.dim = dim
        self._embed = embed_fn or (lambda t: hashing_embed(t, dim))
        self._vectors: list[np.ndarray] = []
        self._texts: list[str] = []
        self._metas: list[dict] = []

    def add(self, texts: list[str], metas: list[dict] | None = None) -> list[int]:
        metas = metas or [{} for _ in texts]
        vecs = self._embed(texts)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        ids = []
        for v, t, m in zip(vecs, texts, metas):
            self._vectors.append(v)
            self._texts.append(t)
            self._metas.append(m)
            ids.append(len(self._vectors) - 1)
        return ids

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if not self._vectors:
            return []
        q = self._embed(query)
        matrix = np.asarray(self._vectors, dtype=np.float32)
        sims = cosine_similarity(q, matrix)  # (n,)
        order = np.argsort(-sims)[:top_k]
        return [
            {"id": int(i), "score": float(sims[i]),
             "content": self._texts[i], "metadata": self._metas[i]}
            for i in order
        ]

    def __len__(self) -> int:
        return len(self._vectors)

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy",
                np.asarray(self._vectors, dtype=np.float32))
        (path / "data.json").write_text(
            json.dumps({"texts": self._texts, "metas": self._metas, "dim": self.dim},
                       ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str, embed_fn=None) -> "SimpleVectorStore":
        path = Path(path)
        data = json.loads((path / "data.json").read_text(encoding="utf-8"))
        store = cls(dim=data["dim"], embed_fn=embed_fn)
        store._vectors = list(np.load(path / "vectors.npy"))
        store._texts = data["texts"]
        store._metas = data["metas"]
        return store


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 5 章 · 从零实现向量数据库(numpy + 特征哈希)")
    print("=" * 60)
    print("[提示] 使用特征哈希伪嵌入(离线确定性),演示检索机制。")
    print("       真实语义检索请配置 Key 后改用 get_embedder().embed。\n")

    store = SimpleVectorStore(dim=256)

    # 加载语料,按段落粗切入库
    docs = load_sample_docs()
    texts, metas = [], []
    for d in docs:
        for para in d["content"].split("\n\n"):
            para = para.strip()
            if len(para) > 20:
                texts.append(para)
                metas.append({"source": d["source"]})
    store.add(texts, metas)
    print(f"已入库 {len(store)} 个段落(来自 {len(docs)} 篇文档)\n")

    queries = [
        "RAG 如何缓解幻觉",
        "向量数据库有哪些",
        "文本分块的 chunk_size 怎么选",
    ]
    for q in queries:
        print(f"查询:{q}")
        for r in store.search(q, top_k=2):
            src = r["metadata"]["source"]
            print(f"  [{r['score']:.3f}] {src}: {r['content'][:50]}...")
        print()

    # 演示 save / load
    persist_dir = settings.data_dir / "local" / "numpy_store"
    store.save(persist_dir)
    loaded = SimpleVectorStore.load(persist_dir)
    r = loaded.search("RAG 如何缓解幻觉", top_k=1)[0]
    print(f"[持久化] save/load 后检索结果一致:{r['metadata']['source']} score={r['score']:.3f}")
    print("\n[完成] 向量库 add/search/save/load 全流程演示完毕。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
