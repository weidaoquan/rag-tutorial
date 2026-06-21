"""第 3 章 示例:按 Markdown 标题层级分块(从零实现)。

运行:uv run python chapters/ch03_chunking/markdown_header_split.py
依赖:核心依赖(仅标准库)。

结构感知分块:按 # / ## / ### 切分,每块带上「标题路径」元数据,
保留文档结构语义,适合 Markdown / 技术文档。
"""
from __future__ import annotations

import re
import sys

from rag_tutorial import load_sample_docs, setup_console


def split_by_markdown_headers(
    text: str,
    min_chunk_chars: int = 0,
) -> list[dict]:
    """按 Markdown 标题分块。

    返回 [{"content", "headers": ["一级", "二级", ...], "level"}]。
    min_chunk_chars:过短的块合并到上一块(避免标题下只有一句话的碎片)。
    """
    lines = text.split("\n")
    header_re = re.compile(r"^(#{1,6})\s+(.+)$")

    chunks: list[dict] = []
    current_headers: list[str] = []
    current_level = 0
    buffer: list[str] = []

    def flush():
        content = "\n".join(buffer).strip()
        if not content:
            return
        new = {
            "content": content,
            "headers": list(current_headers),
            "level": current_level,
        }
        # 合并过短块
        if min_chunk_chars > 0 and chunks and len(content) < min_chunk_chars:
            chunks[-1]["content"] += "\n\n" + content
        else:
            chunks.append(new)

    for line in lines:
        m = header_re.match(line)
        if m:
            flush()
            buffer = []
            level = len(m.group(1))
            title = m.group(2).strip()
            # 维护标题路径:弹出到当前层级,再压入
            current_headers = [h for h in current_headers[: level - 1]] + [title]
            current_level = level
            buffer.append(line)  # 标题行也算入块内容
        else:
            buffer.append(line)
    flush()
    return chunks


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 3 章 · Markdown 标题分块(结构感知)")
    print("=" * 60)

    docs = load_sample_docs()
    for d in docs[:2]:
        print(f"\n{'─' * 50}")
        print(f"源文档:{d['source']}")
        chunks = split_by_markdown_headers(d["content"], min_chunk_chars=20)
        print(f"按标题切出 {len(chunks)} 块:")
        for i, c in enumerate(chunks):
            path = " > ".join(c["headers"]) if c["headers"] else "(无标题)"
            print(f"  块{i} [L{c['level']}] {path} ({len(c['content'])}字)")
            preview = c["content"].replace("\n", " ")[:60]
            print(f"        {preview}...")

    print(f"\n{'─' * 50}")
    print("[完成] 结构感知分块保留了标题路径,适合技术文档。")
    print("       可对比 LangChain MarkdownHeaderTextSplitter(逻辑一致)。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
