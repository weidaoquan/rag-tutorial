"""第 2 章 示例:从零加载 Markdown / 纯文本。

运行:uv run python chapters/ch02_document_loading/load_markdown_txt.py
依赖:无(仅标准库)。

建立贯穿全教程的「文档」数据结构:
    {"source": 文件名, "content": 纯文本, "metadata": {"headers": [...], "chars": int}}
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from rag_tutorial import load_sample_docs, settings, setup_console


def load_markdown(path: Path) -> dict:
    """从零加载单个 Markdown/文本文件,提取标题层级到 metadata。"""
    content = path.read_text(encoding="utf-8")
    # 提取各级标题(# ~ ######)作为结构信息
    headers = [
        {"level": len(m.group(1)), "text": m.group(2).strip()}
        for m in re.finditer(r"^(#{1,6})\s+(.+)$", content, re.MULTILINE)
    ]
    return {
        "source": path.name,
        "content": content,
        "metadata": {
            "headers": headers,
            "chars": len(content),
            "suffix": path.suffix.lower(),
        },
    }


def load_directory(directory: Path | None = None) -> list[dict]:
    """批量加载目录下所有 .md/.txt。"""
    directory = directory or settings.sample_docs_dir
    if not directory.exists():
        print(f"[警告] 目录不存在:{directory}")
        return []
    docs = []
    for path in sorted(directory.glob("*")):
        if path.suffix.lower() in {".md", ".txt"}:
            docs.append(load_markdown(path))
    return docs


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 2 章 · 从零加载 Markdown / 纯文本")
    print("=" * 60)

    docs = load_directory()
    print(f"\n加载 {len(docs)} 篇文档:\n")
    for d in docs:
        h = d["metadata"]["headers"]
        h1 = [x["text"] for x in h if x["level"] == 1]
        print(f"  [文档] {d['source']}")
        print(f"     字符数: {d['metadata']['chars']}")
        print(f"     一级标题: {h1 or '(无)'}")
        print(f"     各级标题数: {len(h)}")
        # 预览前 80 字
        preview = d["content"].replace("\n", " ")[:80]
        print(f"     预览: {preview}...")
        print()

    # 顺便验证与共享工具一致
    shared = load_sample_docs()
    assert len(shared) == len(docs), "与 load_sample_docs 结果数量不一致"
    print("[完成] 加载成功,数据结构与共享 load_sample_docs 一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
