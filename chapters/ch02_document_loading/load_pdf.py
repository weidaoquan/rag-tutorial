"""第 2 章 示例:用 pypdf 从零加载 PDF。

运行:uv run python chapters/ch02_document_loading/load_pdf.py
依赖:需先 `uv sync --group ch02`(安装 pypdf)。

为支持离线演示,脚本在「data 下无 PDF」时会运行时生成一个最小 PDF
(纯 Python 构造 PDF 字节流,顺带理解 PDF 结构),再用 pypdf 读回。
"""
from __future__ import annotations

import sys
from pathlib import Path

from rag_tutorial import settings, setup_console


def _escape_pdf_string(s: str) -> str:
    """转义 PDF 文本字符串中的特殊字符。"""
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def make_minimal_pdf(text: str = "Hello RAG. This is a sample PDF for the tutorial.") -> bytes:
    """构造一个最小可读 PDF(单页,一行文本),无需任何依赖。

    PDF 结构:header + 若干 obj + xref(交叉引用表) + trailer。
    关键是 xref 中每个对象的字节偏移要算对,阅读器据此定位。

    注意:这里用标准字体 Helvetica(仅 Latin),故示例文本用英文。
    真实 PDF 含中文需嵌入 CJK 字体(如用 reportlab),否则提取会乱码——
    这是 PDF 文本提取的常见坑。
    """
    content_stream = (
        "BT /F1 24 Tf 72 700 Td ("
        + _escape_pdf_string(text)
        + ") Tj ET"
    ).encode("latin-1", errors="replace")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(content_stream)).encode() + b" >>\nstream\n"
        + content_stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    pdf = b"%PDF-1.4\n"
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"

    xref_pos = len(pdf)
    n = len(objects) + 1
    pdf += b"xref\n" + f"0 {n}\n".encode()
    pdf += b"0000000000 65535 f \r\n"
    for off in offsets:
        pdf += f"{off:010d} 00000 n \r\n".encode()
    pdf += (
        b"trailer\n<< /Size " + str(n).encode() + b" /Root 1 0 R >>\n"
        b"startxref\n" + str(xref_pos).encode() + b"\n%%EOF"
    )
    return pdf


def load_pdf(path: Path) -> list[dict]:
    """用 pypdf 逐页提取文本,返回 [{source, content, metadata:{page}}]。"""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("[错误] 未安装 pypdf。请先运行:uv sync --group ch02")
        raise

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append({
            "source": path.name,
            "content": text,
            "metadata": {"page": i},
        })
    return pages


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 2 章 · 用 pypdf 加载 PDF")
    print("=" * 60)

    try:
        from pypdf import PdfReader  # noqa: F401  提前探测依赖
    except ImportError:
        print("\n[跳过] 未安装 pypdf。请先运行:uv sync --group ch02")
        return 0

    # 找一个 PDF;没有就运行时生成一个
    sample = next(settings.data_dir.rglob("*.pdf"), None)
    if sample is None:
        sample = settings.data_dir / "local" / "sample.pdf"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_bytes(make_minimal_pdf())
        print(f"\n[提示] data 下无 PDF,已运行时生成示例:{sample}")
        print("        (示例 PDF 用 Latin 字体,故文本为英文;中文需嵌入 CJK 字体)")

    print(f"\n加载 PDF:{sample}")
    pages = load_pdf(sample)
    print(f"共 {len(pages)} 页\n")
    for p in pages:
        text = p["content"].strip()
        print(f"--- 第 {p['metadata']['page']} 页 ---")
        print(text if text else "(空页 / 无可提取文本)")
        print()

    print("[完成] PDF 加载演示完毕。真实 PDF 的表格/双栏/扫描件需更复杂处理。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
