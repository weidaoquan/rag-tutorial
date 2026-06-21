"""第 2 章 示例:文本清洗与规范化(从零实现)。

运行:uv run python chapters/ch02_document_loading/clean_normalize.py
依赖:无(仅标准库)。

提供一组可组合的纯函数,演示如何把加载出的原始文本清理成干净纯文本。
原则:去噪不去信息——有用的结构(标题)应保留,噪声(多余空白、HTML、残留标记)才清理。
"""
from __future__ import annotations

import re
import sys

from rag_tutorial import load_sample_docs, setup_console


def normalize_newlines(text: str) -> str:
    """统一换行符:\r\n / \r → \n。"""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def collapse_whitespace(text: str) -> str:
    """折叠空白:行内多个空格/制表符压成一个;3 个以上换行压成 2 个;去首尾。"""
    text = re.sub(r"[ \t]+", " ", text)          # 行内空白
    text = re.sub(r"\n{3,}", "\n\n", text)        # 多空行
    return text.strip()


def strip_html_tags(text: str) -> str:
    """去除 HTML 标签,保留文本内容。"""
    text = re.sub(r"<script[^>]*>.*?</script>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)           # 其余标签
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"&lt;", "<", text)
    text = re.sub(r"&gt;", ">", text)
    return text


def strip_markdown_noise(text: str) -> str:
    """轻度清理 Markdown 噪声(保留标题层级,只去行内强调/链接标记)。

    注意:标题(#)是有用结构,这里故意保留;若下游不需要可再处理。
    """
    text = re.sub(r"`{1,3}([^`]+)`{1,3}", r"\1", text)        # 行内代码
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)            # 加粗
    text = re.sub(r"\*([^*]+)\*", r"\1", text)                # 斜体
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)      # 链接 [text](url) -> text
    text = re.sub(r"^[-*+]\s+", "", text, flags=re.MULTILINE)  # 列表符号
    return text


def remove_boilerplate(text: str) -> str:
    """剔除「连续重复出现的行」(模拟去页眉页脚/重复模板)。"""
    lines = text.split("\n")
    # 统计每行出现次数,出现 ≥3 次视为模板噪声
    from collections import Counter
    counts = Counter(line.strip() for line in lines if line.strip())
    boilerplate = {line for line, c in counts.items() if c >= 3}
    kept = [line for line in lines if line.strip() not in boilerplate]
    return "\n".join(kept)


def clean(text: str) -> str:
    """组合:完整清洗流水线。"""
    text = normalize_newlines(text)
    text = strip_html_tags(text)
    text = strip_markdown_noise(text)
    text = collapse_whitespace(text)
    return text


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 2 章 · 文本清洗与规范化")
    print("=" * 60)

    # 1) 演示各函数
    print("\n[1] HTML 清洗:")
    html = "<p>RAG 是 <b>检索增强生成</b>。</p><script>bad()</script>"
    print(f"    输入: {html}")
    print(f"    输出: {strip_html_tags(html)!r}")

    print("\n[2] Markdown 噪声清理(保留标题):")
    md = "## 标题\n这是 **加粗** 和 `代码` 与 [链接](http://x)。\n- 列表项"
    print(f"    输入: {md!r}")
    print(f"    输出: {strip_markdown_noise(md)!r}")

    print("\n[3] 去重复模板行:")
    noisy = "页眉\n正文第一段\n页眉\n正文第二段\n页眉\n页脚\n页脚\n页脚"
    print(f"    输入: {noisy!r}")
    print(f"    输出: {remove_boilerplate(noisy)!r}")

    # 2) 对真实语料应用完整清洗
    print("\n[4] 对示例语料应用完整清洗 clean():")
    docs = load_sample_docs()
    for d in docs[:2]:
        before = len(d["content"])
        after_text = clean(d["content"])
        after = len(after_text)
        print(f"    {d['source']}: {before} -> {after} 字符 (精简 {before - after})")

    print("\n[完成] 清洗函数演示完毕,均为纯函数可单独测试。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
