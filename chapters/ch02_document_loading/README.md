# 第 2 章 文档加载与预处理

## 本章学习目标

- 理解文档加载为什么是 RAG 流水线的第一道关
- 掌握从零加载 Markdown / 纯文本 / PDF / 网页的方法
- 能编写清洗与规范化逻辑,去除噪声、保留语义
- 理解元数据(来源、页码、标题路径)的价值
- 对比「从零实现」与 LangChain 的 DocumentLoader

---

## 2.1 为什么加载是第一道关

RAG 的质量上限由「喂进去的原文质量」决定。垃圾进,垃圾出(garbage in, garbage out)。在分块、嵌入之前,必须先把异构文档**统一成干净的纯文本 + 结构化元数据**,否则:

- PDF 的页眉页脚、双栏、表格会污染文本;
- 网页的导航栏、广告、脚本标签会混入正文;
- Markdown 的标记符号会干扰分块边界;
- 没有元数据,就无法做来源溯源和过滤。

```
异构文档                统一中间表示
PDF ─┐
HTML ─┼──► 加载 ──► 清洗/规范化 ──► [{content, source, metadata}, ...]
MD  ─┤                              ↑ 这一步的输出,喂给第 3 章分块
TXT ─┘
```

我们把每篇文档统一表示成一个字典:`{"content": 纯文本, "source": 来源标识, "metadata": {...}}`。这是贯穿后续所有章节的「文档」数据结构。

## 2.2 文档类型与加载难点

| 类型 | 工具(从零) | 主要难点 |
|---|---|---|
| 纯文本/Markdown | 标准库 `pathlib` + `re` | 标记符号、编码 |
| PDF | `pypdf` | 双栏、表格、页眉页脚、扫描件(需 OCR) |
| 网页 HTML | `httpx` + `beautifulsoup4` | 去噪(导航/广告/脚本)、正文提取 |
| Office | `python-docx`/`openpyxl` | 格式信息丢失、表格结构 |

> 本教程的示例语料是 Markdown(见 `data/sample_docs/`),便于离线练习;本章也演示 PDF 与网页的从零加载。

## 2.3 清洗与规范化

加载出来的原始文本通常需要规范化,常见操作:

1. **折叠空白**:多个连续空格/换行压成一个,去首尾空白。
2. **统一换行**:`\r\n` / `\r` → `\n`。
3. **去除 HTML 标签**:把 `<p>...</p>` 还原成纯文本(网页加载场景)。
4. **去除 Markdown 残留**(可选):按需去掉 `#`、`*`、`` ` `` 等标记——但注意,标题层级是有用的结构信息,分块时会用到,所以**不要无脑全删**,应区分「要保留的结构」与「要清理的噪声」。
5. **去除页眉页脚**(PDF):按页剔除重复出现的页眉页脚行。

关键原则:**清洗是「去噪」而非「去信息」**。任何对下游检索有用的结构(标题、列表、表格)都应保留或转存到 metadata,而非粗暴删除。

## 2.4 元数据:可溯源与可过滤

每个 chunk 至少应带上:

- `source`:来源文件名 / URL;
- `page`:页码(PDF)或章节;
- `header_path`:标题路径(如 `["基础篇", "分块"]`),用于结构感知分块与过滤。

有了元数据,才能回答「这个结论出自哪份文件第几页」,也才能做「只搜 2024 年后的文档」这类过滤检索(第 6 章)。

## 2.5 懒加载 vs 批量加载

- **批量加载**:一次性把所有文档读进内存,简单,适合语料不大。
- **懒加载/流式**:逐篇或分批加载,适合海量语料,降低内存峰值。LangChain 的 loader 多支持 `lazy_load()` 与 `aload()`。

本教程语料小,用批量加载即可;生产环境应考虑流式与增量。

---

## 2.6 动手实现

本章代码:

| 文件 | 内容 | 依赖 |
|---|---|---|
| `load_markdown_txt.py` | 从零加载 .md/.txt | 无(标准库) |
| `clean_normalize.py` | 从零清洗规范化 | 无(标准库) |
| `load_pdf.py` | 用 pypdf 加载 PDF(含运行时生成示例 PDF) | `uv sync --group ch02` |
| `load_web.py` | 用 httpx+bs4 抓取网页正文(离线回退) | `uv sync --group ch02` |

**从零加载 Markdown**(`load_markdown_txt.py`):用 `pathlib` 遍历目录,`read_text(encoding="utf-8")` 读文件,`re` 提取标题层级存入 metadata。核心就十几行,但建立了统一的文档数据结构。

**清洗规范化**(`clean_normalize.py`):一组纯函数 `collapse_whitespace`、`strip_html_tags`、`normalize_newlines`、`strip_markdown_noise`,可单独测试、可组合。

**加载 PDF**(`load_pdf.py`):用 `pypdf.PdfReader` 逐页提取文本。为支持离线演示,脚本在无 PDF 文件时会**运行时生成一个最小 PDF**(纯 Python 构造 PDF 字节,理解 PDF 结构),再用 pypdf 读回——既演示读取,也顺带理解 PDF 格式。

**加载网页**(`load_web.py`):`httpx.get` 抓 HTML,`BeautifulSoup` 解析,用启发式(取文本最密集的标签、去 `script`/`style`/`nav`)提取正文。网络不可用时回退到本地 HTML 字符串演示清洗逻辑。

### 与 LangChain 对比

LangChain 提供 `TextLoader`、`PyPDFLoader`、`WebBaseLoader` 等,封装了上述逻辑。工程中直接用它们省事;但理解从零实现,才能在加载出错(乱码、表格丢失、正文提取不准)时定位与定制。本教程先从零,再点出对应 LangChain 组件。

```python
# LangChain 等价写法(对比用,本章脚本为从零实现)
# from langchain_community.document_loaders import PyPDFLoader
# docs = PyPDFLoader("x.pdf").load()
```

---

## 实践练习

1. 用 `load_markdown_txt.py` 加载 `data/sample_docs/` 全部文档,打印每篇的字符数与一级标题。
2. 给 `clean_normalize.py` 增加一个 `remove_boilerplate(text)` 函数:剔除连续重复出现的行(模拟去页眉页脚)。
3. 找一份真实 PDF 放入 `data/`,跑 `load_pdf.py`,观察提取效果,思考扫描件(图片型 PDF)为何提取不到文本、该如何处理(提示:OCR)。

## 小结

- 加载是把异构文档统一成 `{content, source, metadata}` 的过程,是 RAG 质量的地基。
- 清洗是去噪不是去信息,有用的结构要保留到 metadata。
- 元数据支撑溯源与过滤,是生产 RAG 的必备。
- 从零实现理解原理,LangChain loader 是工程快捷方式。

## 延伸阅读

- [pypdf 文档](https://pypdf.readthedocs.io/)
- [Beautiful Soup 文档](https://www.crummy.com/software/BeautifulSoup/bs4/doc/)
- [LangChain Document Loaders](https://python.langchain.com/docs/how_to/document_loader/)

下一章:[第 3 章 文本分块策略](../ch03_chunking/README.md)
