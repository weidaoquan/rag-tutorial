"""第 3 章 示例:递归字符分块(从零实现 + LangChain 对比)。

运行:uv run python chapters/ch03_chunking/recursive_splitter.py
依赖:从零部分仅核心依赖;对比部分需 `uv sync --group ch03`。

核心思路:按分隔符优先级递归切分,尽量在自然边界(段落→换行→句号)断开,
同时控制每块不超过 chunk_size,并带 overlap。
"""
from __future__ import annotations

import sys

from rag_tutorial import load_sample_docs, setup_console

# 分隔符优先级:越靠前越优先(段落 > 换行 > 句末标点 > 逗号 > 空格)
DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "!", "?", ";", ",", " ", ""]


class RecursiveSplitter:
    """从零实现的递归字符分块器。"""

    def __init__(
        self,
        chunk_size: int = 400,
        overlap: int = 50,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = separators or DEFAULT_SEPARATORS

    def split(self, text: str) -> list[str]:
        return self._split(text, self.separators)

    def _split(self, text: str, separators: list[str]) -> list[str]:
        final_chunks: list[str] = []

        # 找到文本中存在的最高优先级分隔符
        sep = ""
        for i, s in enumerate(separators):
            if s == "":
                sep = ""
                break
            if s in text:
                sep = s
                # 剩余更低优先级分隔符,供子块再分
                separators = separators[i + 1:]
                break
        else:
            sep = ""

        # 按当前分隔符切出段
        if sep:
            pieces = text.split(sep)
        else:
            pieces = [text]

        # 用 sep 把 pieces 重新拼成不超过 chunk_size 的块
        good: list[str] = []
        for piece in pieces:
            if len(piece) > self.chunk_size:
                # 单段仍超长 → 用更低优先级分隔符递归切
                good.extend(self._split(piece, separators))
            else:
                # 尝试与已有段合并
                if good and len(good[-1]) + len(sep) + len(piece) <= self.chunk_size:
                    good[-1] = good[-1] + sep + piece
                else:
                    good.append(piece)

        # 合并后仍可能超长(单段本身超长且无更低分隔符),硬切带 overlap
        for g in good:
            if len(g) <= self.chunk_size:
                final_chunks.append(g)
            else:
                for i in range(0, len(g), self.chunk_size - self.overlap):
                    final_chunks.append(g[i : i + self.chunk_size])
                    if i + self.chunk_size >= len(g):
                        break

        # 给块之间加 overlap:简单做法——相邻块共享末尾 overlap 字符
        return self._add_overlap(final_chunks)

    def _add_overlap(self, chunks: list[str]) -> list[str]:
        if self.overlap <= 0 or len(chunks) <= 1:
            return chunks
        result = [chunks[0]]
        for prev, cur in zip(chunks, chunks[1:]):
            prefix = prev[-self.overlap :] if len(prev) >= self.overlap else prev
            result.append(prefix + cur)
        return result


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 3 章 · 递归字符分块(从零 + LangChain 对比)")
    print("=" * 60)

    docs = load_sample_docs()
    text = docs[1]["content"]  # 分块策略那篇
    print(f"\n源文档:{docs[1]['source']}({len(text)} 字符)\n")

    # 1) 从零实现
    splitter = RecursiveSplitter(chunk_size=200, overlap=30)
    chunks = splitter.split(text)
    print(f"[1] 从零递归分块:chunk_size=200, overlap=30 → {len(chunks)} 块")
    for i, c in enumerate(chunks[:3]):
        print(f"    块{i}({len(c)}字): {c[:70]!r}...")

    # 2) 与 LangChain 对比
    print("\n[2] LangChain RecursiveCharacterTextSplitter 对比:")
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        lc = RecursiveCharacterTextSplitter(
            chunk_size=200, chunk_overlap=30,
            separators=DEFAULT_SEPARATORS,
        )
        lc_chunks = lc.split_text(text)
        print(f"    LangChain → {len(lc_chunks)} 块")
        for i, c in enumerate(lc_chunks[:3]):
            print(f"    块{i}({len(c)}字): {c[:70]!r}...")
        print(f"\n    [对比] 从零={len(chunks)} 块,LangChain={len(lc_chunks)} 块")
        print("    数量与边界接近;LangChain 实现更鲁棒(处理边界、合并细节)。")
    except ImportError:
        print("    [跳过] 未安装 langchain-text-splitters。请先:uv sync --group ch03")

    print("\n[完成] 递归分块演示完毕。它是工程中最常用的默认分块方式。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
