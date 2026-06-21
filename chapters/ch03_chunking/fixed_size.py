"""第 3 章 示例:定长分块(从零实现)。

运行:uv run python chapters/ch03_chunking/fixed_size.py
依赖:核心依赖(tiktoken)。

支持按字符数和按 token 数切分,带 overlap(重叠)以防边界语义断裂。
"""
from __future__ import annotations

import sys

import tiktoken

from rag_tutorial import load_sample_docs, setup_console


def split_by_chars(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """按字符数定长切分,带 overlap。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正")
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("overlap 不能 >= chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += step
    return chunks


def split_by_tokens(
    text: str,
    chunk_size: int = 256,
    overlap: int = 32,
    encoding_name: str = "cl100k_base",
) -> list[str]:
    """按 token 数切分(用 tiktoken),带 overlap。返回解码后的文本块。"""
    enc = tiktoken.get_encoding(encoding_name)
    tokens = enc.encode(text)
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("overlap 不能 >= chunk_size")
    chunks = []
    for i in range(0, len(tokens), step):
        chunk_tokens = tokens[i : i + chunk_size]
        chunks.append(enc.decode(chunk_tokens))
        if i + chunk_size >= len(tokens):
            break
    return chunks


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 3 章 · 定长分块(字符 / token + overlap)")
    print("=" * 60)

    docs = load_sample_docs()
    text = docs[0]["content"]
    print(f"\n源文档:{docs[0]['source']}({len(text)} 字符)\n")

    print("[1] 按字符:chunk_size=120, overlap=20")
    char_chunks = split_by_chars(text, chunk_size=120, overlap=20)
    print(f"    共 {len(char_chunks)} 块")
    for i, c in enumerate(char_chunks[:3]):
        print(f"    块{i}: {c[:60]!r}...")
    print(f"    ...(共 {len(char_chunks)} 块)")

    print("\n[2] 按 token:chunk_size=64, overlap=8")
    tok_chunks = split_by_tokens(text, chunk_size=64, overlap=8)
    print(f"    共 {len(tok_chunks)} 块")
    for i, c in enumerate(tok_chunks[:3]):
        print(f"    块{i}: {c[:60]!r}...")

    # 演示 overlap 的作用:相邻块共享一部分文本
    print("\n[3] overlap 演示(chunk_size=40, overlap=15):")
    demo = "这是一段用于演示重叠分块的中文文本,边界处的句子不应被生硬切断。"
    chunks = split_by_chars(demo, chunk_size=40, overlap=15)
    for i, c in enumerate(chunks):
        print(f"    块{i}: {c!r}")

    print("\n[完成] 定长分块演示完毕。注意硬切可能切碎句子,递归分块(下一文件)更优。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
