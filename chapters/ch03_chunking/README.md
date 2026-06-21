# 第 3 章 文本分块策略

## 本章学习目标

- 理解为什么必须分块,以及分块质量如何决定 RAG 上限
- 掌握定长、递归字符、语义、结构感知四种分块方法
- 理解 `chunk_size` 与 `overlap` 的取舍
- 能从零实现各类分块器,并与 `langchain-text-splitters` 对比
- 知道如何为不同文档类型选择分块策略

---

## 3.1 为什么必须分块

加载得到的往往是整篇长文档,但不能直接整篇塞进 RAG,原因有三:

1. **上下文窗口有限**:LLM 输入有上限,且越长越贵越慢。
2. **相关性稀释**:整篇文档里只有一小段与问题相关,混入大量无关内容会稀释信号,甚至触发「中间迷失」(lost in the middle)——模型对上下文中间的信息注意力下降。
3. **嵌入精度**:嵌入模型对短文本的语义表征更聚焦;整篇长文档向量化后语义被「平均」,检索区分度下降。

因此要把文档切成粒度合适的 **chunk**,只检索最相关的几块。**分块是 RAG 检索质量的源头:检索再好,也救不回被错误切散的语义。**

```
整篇文档 ──► 分块 ──► [chunk1, chunk2, ...] ──► 各自嵌入入库
              │
              └─ 切得好:每块语义内聚、边界自然、粒度适中
                 切得差:语义断裂、碎片化、噪声多
```

## 3.2 关键参数:chunk_size 与 overlap

| 参数 | 作用 | 取小 | 取大 |
|---|---|---|---|
| `chunk_size` | 每块大小(字符/token) | 语义碎片化、检索噪声多 | 相关性稀释、上下文浪费 |
| `overlap` | 相邻块重叠量 | 边界语义易断裂 | 冗余、存储/检索成本升 |

经验值:`chunk_size` 常取 **256–1024 token**;`overlap` 取 `chunk_size` 的 **10%–20%**。具体值需结合语料与任务实验——没有万能值。

> chunk_size 还受嵌入模型输入上限约束,不能超过该上限(如 BGE 上限 512 token)。

## 3.3 四种分块方法

### 1) 定长分块(Fixed-size)
按固定字符数或 token 数切分,带 overlap。实现最简单,但对句子/段落边界不敏感,可能把一句完整的话切成两半。适合快速原型。

### 2) 递归字符分块(Recursive Character Splitter)
按分隔符**优先级**递归切分(`\n\n` → `\n` → `。` → 空格 → 字符),尽量在自然边界断开,同时控制每块大小。是工程中最常用的折中方案,LangChain 的 `RecursiveCharacterTextSplitter` 即此思路。

```
文本过长?
  ├─ 按 "\n\n"(段落)切 → 每块仍超长?
  │    ├─ 按 "\n"(换行)切 → 仍超长?
  │    │    ├─ 按 "。"(句号)切 → 仍超长?
  │    │    │    └─ 按字符硬切(带 overlap)
```

### 3) 语义分块(Semantic Chunking)
用嵌入模型计算**相邻句子**的语义相似度,在相似度**骤降**处切分。得到的块语义更内聚(一个块讲一个主题),但需要嵌入计算,成本更高。适合对质量要求高、语料不太大的场景。

### 4) 结构感知分块
利用文档结构切分:Markdown 按标题层级、代码按函数、HTML 按标签。能保留结构语义到 metadata,但依赖文档有清晰结构。

## 3.4 元数据保留

每个 chunk 应继承文档级元数据(来源、标题路径),并增加自身定位信息(chunk 索引、字符偏移)。这对溯源、过滤、以及「合并相邻 chunk」等高级检索很有用。

---

## 3.5 动手实现

| 文件 | 方法 | 依赖 |
|---|---|---|
| `fixed_size.py` | 定长分块(字符/token + overlap) | 核心依赖(tiktoken) |
| `recursive_splitter.py` | 递归字符分块(从零 + LangChain 对比) | `uv sync --group ch03` |
| `semantic_chunking.py` | 语义分块(相邻句相似度) | 需 embedding(无 Key 跳过) |
| `markdown_header_split.py` | Markdown 标题分块(从零 + 对比) | 核心依赖 |

**定长分块**(`fixed_size.py`):提供按字符与按 token(tiktoken)两种模式,带 overlap。核心是一个滑动窗口切片循环。

**递归字符分块**(`recursive_splitter.py`):从零实现 `RecursiveSplitter`,按分隔符优先级递归;再调用 `langchain_text_splitters.RecursiveCharacterTextSplitter` 对比同样输入的分块结果,理解差异。

**语义分块**(`semantic_chunking.py`):句子切分 → 用 `get_embedder` 嵌入相邻句 → 余弦相似度 → 低于阈值(或跌幅超阈值)处切分。需 embedding,无 API Key 时优雅跳过。

**Markdown 标题分块**(`markdown_header_split.py`):从零解析 `#`/`##`/`###`,按标题切分,每块带上标题路径 metadata。可对比 LangChain `MarkdownHeaderTextSplitter`。

### 分块方法选择

- 快速原型 / 通用文本 → 递归字符分块(默认选择)
- 高质量、语料不大 → 语义分块
- 结构化文档(Markdown/代码) → 结构感知分块
- 对延迟敏感 → 定长分块(最快,无需模型)

---

## 实践练习

1. 用 `fixed_size.py` 对同一篇文档分别用 `chunk_size=256` 和 `1024` 分块,观察块数量与边界质量差异。
2. 调整 `recursive_splitter.py` 的分隔符优先级(如加入 `;`、`!`),观察对中文文本分块的影响。
3. 思考:对一段包含代码块的 Markdown,纯递归分块会把代码切碎吗?如何用结构感知分块避免?

## 小结

- 分块是 RAG 检索质量的源头,切不好则全盘皆输。
- `chunk_size` 256–1024、`overlap` 10%–20% 是经验起点,需实验调优。
- 四种方法各有取舍:递归字符是默认,语义求质量,结构感知利用文档结构。
- chunk 要带元数据,支撑溯源与高级检索。

## 延伸阅读

- [LangChain Text Splitters](https://python.langchain.com/docs/how_to/#text-splitters)
- Kamradt, *Semantic Chunking* (2023)
- Liu et al., 2023. *Lost in the Middle: How Language Models Use Long Contexts*

下一章:[第 4 章 Embedding 原理与实践](../ch04_embeddings/README.md)
