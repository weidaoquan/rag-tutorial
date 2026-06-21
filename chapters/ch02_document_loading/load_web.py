"""第 2 章 示例:从零抓取网页正文(httpx + beautifulsoup4)。

运行:uv run python chapters/ch02_document_loading/load_web.py
依赖:需先 `uv sync --group ch02`(安装 httpx、beautifulsoup4)。

网络不可用时,回退到本地 HTML 字符串演示正文提取与清洗逻辑,
确保脚本无网也能跑通核心部分。
"""
from __future__ import annotations

import sys

from rag_tutorial import setup_console

# 演示用本地 HTML(模拟一个带噪声的网页)
SAMPLE_HTML = """
<html><head><title>RAG 简介</title>
<style>body{font:sans-serif}</style>
<script>console.log('ad')</script></head>
<body>
<nav>首页 | 文档 | 关于</nav>
<div class="ad">点此购买高级版!</div>
<main>
  <h1>什么是 RAG</h1>
  <p>检索增强生成(RAG)把信息检索与大语言模型生成相结合。</p>
  <p>它先检索相关文档片段,再把这些片段作为上下文喂给 LLM 生成答案。</p>
</main>
<footer>© 2026 RAG 教程</footer>
</body></html>
"""


def extract_main_text(html: str) -> dict:
    """从 HTML 提取正文:优先 main/article,去 script/style/nav/footer,取文本。"""
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        print("[错误] 未安装 beautifulsoup4。请先运行:uv sync --group ch02")
        raise

    soup = BeautifulSoup(html, "html.parser")
    # 移除噪声标签
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    # 优先取语义化正文容器
    main = soup.find("main") or soup.find("article") or soup.body or soup
    title = (soup.title.string.strip() if soup.title else "") or ""
    text = main.get_text(separator="\n")
    # 折叠空白
    import re
    text = re.sub(r"\n{2,}", "\n", text).strip()
    return {"title": title, "content": text}


def fetch(url: str, timeout: float = 10.0) -> str:
    """用 httpx 抓取网页 HTML。"""
    try:
        import httpx
    except ImportError:
        print("[错误] 未安装 httpx(核心依赖)。请运行:uv sync")
        raise
    resp = httpx.get(url, timeout=timeout, follow_redirects=True,
                     headers={"User-Agent": "rag-tutorial/0.1"})
    resp.raise_for_status()
    return resp.text


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 2 章 · 从零抓取网页正文")
    print("=" * 60)

    try:
        from bs4 import BeautifulSoup  # noqa: F401
    except ImportError:
        print("\n[跳过] 未安装 beautifulsoup4。请先运行:uv sync --group ch02")
        return 0

    # 1) 先用本地 HTML 演示正文提取(离线可跑)
    print("\n[1] 本地 HTML 正文提取(离线演示):")
    result = extract_main_text(SAMPLE_HTML)
    print(f"  标题: {result['title']}")
    print(f"  正文:\n{result['content']}")

    # 2) 尝试真实抓取(需网络);失败则优雅回退
    url = "https://example.com"
    print(f"\n[2] 尝试抓取真实网页:{url}")
    try:
        import httpx  # noqa: F401
        html = fetch(url)
        real = extract_main_text(html)
        print(f"  标题: {real['title']}")
        preview = real["content"].replace("\n", " ")[:120]
        print(f"  正文预览: {preview}...")
    except Exception as e:  # noqa: BLE001
        print(f"  [网络不可用,回退] {type(e).__name__}: {e}")
        print("  已用本地 HTML 演示正文提取逻辑,核心部分已验证。")

    print("\n[完成] 网页加载演示完毕。生产中可加 Readability 算法提升正文提取质量。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
