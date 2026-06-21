# 第 1 章 RAG 概述与环境搭建

## 本章学习目标

- 理解 RAG 是什么、解决了大模型的哪些固有局限
- 能画出 RAG 的完整流程图,区分索引阶段与查询阶段
- 说清 RAG 与微调的适用场景差异
- 用 `uv` 完成项目环境搭建与依赖管理
- 理解本教程共享抽象层的设计,跑通第一个示例

---

## 1.1 什么是 RAG

**检索增强生成(Retrieval-Augmented Generation, RAG)** 把「信息检索」与「大语言模型生成」串联起来:在回答问题前,先从一个外部知识库检索出相关文档片段,再把这些片段作为上下文交给 LLM 生成答案。

一句话概括:**给 LLM 一个「开卷考试」的机会,让它基于检索到的资料作答,而非仅凭记忆。**

### 完整流程

```
┌─────────────────────────── 离线索引阶段(一次性 / 增量)───────────────────────────┐
│                                                                            │
│   原始文档 ──► 分块(Chunking)──► 嵌入(Embedding)──► 存入向量数据库      │
│   PDF/MD/Web     切成片段       向量化                {向量, 文本, 元数据}  │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────── 在线查询阶段(每次提问)─────────────────────────────┐
│                                                                            │
│   用户提问 ──► 嵌入 ──► 向量检索 ──► 取 top-k ──► 拼 Prompt ──► LLM ──► 回答 │
│      q         q_vec     相似度排序   相关片段    上下文+问题      生成       │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

- **索引阶段**:把知识「预处理」成可检索的形态。分块是为了粒度合适,嵌入是为了语义可比,入库是为了快速检索。
- **查询阶段**:把用户问题用同样的方式向量化,在库里找最相似的片段,拼进 prompt 让 LLM 作答。

后续每一章,都是对这条流水线某个环节的深化。

## 1.2 为什么需要 RAG

大语言模型有三个固有局限,RAG 正是针对它们:

| 局限 | 表现 | RAG 如何缓解 |
|---|---|---|
| 知识截止 | 模型只懂训练截止前的世界 | 实时检索外部库补充新知识 |
| 幻觉 | 一本正经编造不存在的事实 | 回答锚定在真实检索文档上 |
| 私有知识缺失 | 没见过企业/个人内部数据 | 接入私有库,无需重新训练 |

附带好处:知识更新只需更新外部库(改文档),不必重新训练模型(改参数),成本低、响应快;且回答可溯源到具体文档,满足审计需求。

## 1.3 RAG vs 微调

让模型掌握新知识有两条路:**RAG(外挂知识)**与**微调(内化知识)**。二者互补而非对立。

| 维度 | RAG | 微调 |
|---|---|---|
| 改变的是 | 模型「说什么」(知识) | 模型「怎么说」(风格/行为) |
| 知识更新 | 改外部库,秒级 | 重新训练,小时~天级 |
| 可溯源 | 是,可引用来源 | 否 |
| 成本 | 低(检索 + 推理) | 高(训练 + 部署) |
| 适合 | 事实问答、知识频繁变 | 风格调性、领域推理范式 |

工程中常见组合:**微调教风格 + RAG 补知识**。

## 1.4 朴素 RAG 的局限(本教程后续解决什么)

最朴素的 RAG(检索 top-k → 拼 prompt → 生成)在简单场景够用,但会撞上这些墙:

- 检索召回了不相关内容 → 污染上下文(第 7 章重排序解决)
- 用户提问表述与文档不一致 → 漏检(第 8 章查询改写解决)
- 需要多跳推理 → 单次检索不够(第 10、11 章进阶架构解决)
- 不知道检索得对不对 → 无法定位瓶颈(第 12 章评估解决)

本教程的章节顺序,就是一条「从朴素 RAG 走向生产级 RAG」的升级路径。

---

## 1.5 环境搭建:用 uv 管理依赖

本教程用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境与依赖——它比 pip+venv 快十几倍,且原生支持依赖分组。

### 核心概念

- `pyproject.toml`:项目元数据与依赖声明。`[project.dependencies]` 是核心依赖,`[dependency-groups]` 是可选分组(按章安装)。
- `uv sync`:根据 `pyproject.toml` 创建/更新 `.venv` 并安装依赖,生成 `uv.lock` 锁定版本。
- `uv run python xxx.py`:在项目环境里运行脚本,无需手动激活虚拟环境。
- `uv sync --group ch05`:额外安装第 5 章所需的依赖组。

### 本教程的依赖组织

```toml
[project]
dependencies = ["openai", "numpy", "python-dotenv", "tiktoken", "httpx", "rich"]

[dependency-groups]
ch02 = ["pypdf", "beautifulsoup4", "markdown"]
ch05 = ["faiss-cpu", "chromadb"]
ch11 = ["langgraph", "langchain", "langchain-openai"]
# ...各章按需
```

核心依赖(`openai` 等)贯穿全教程;重依赖(向量库、框架)放进各章分组,按需安装,避免一次性下载几百 MB。

### 安装步骤

```bash
uv sync                       # 核心依赖 + dev 组
uv sync --group ch02          # 第 2 章依赖
```

### 配置提供方

```bash
cp .env.example .env          # 然后编辑填入密钥
```

本教程的关键设计:**所有提供方通过 OpenAI 兼容接口接入**,只改 `.env` 四个变量即可切换 OpenAI / Ollama / 智谱 / DeepSeek。下面解释这套抽象。

---

## 1.6 共享抽象层设计

这是本教程的「地基」,后续 12 章全部复用。理解它,后面章节的代码就只剩「RAG 业务逻辑」,不再纠缠提供方细节。

### 设计动机

OpenAI、Ollama、智谱 GLM、DeepSeek 都提供**完全兼容 OpenAI 的 HTTP 接口**——同样的请求格式、同样的响应结构,只是 `base_url`、`api_key`、`model` 不同。因此我们**不需要为每个提供方写一套代码**,只需一个实现,通过参数切换:

```
                 ┌─────────────────────────────────┐
   各章节代码 ──► │  get_llm() / get_embedder()      │ ──► 统一接口
                 │  (provider 参数 + .env 配置)      │     .chat() / .embed()
                 └──────────────┬──────────────────┘
                                │
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
       OpenAI SDK          OpenAI SDK          OpenAI SDK
       (官方 base_url)    (Ollama base_url)  (智谱 base_url)
```

### 三个核心模块(位于 `src/rag_tutorial/`)

**`config.py`** — 从 `.env` 读取配置,封装为 `settings` 单例:

```python
from rag_tutorial import settings
settings.llm_provider   # 'openai'
settings.llm_model      # 'gpt-4o-mini'
```

**`llm.py`** — LLM 抽象。`BaseLLM` 定义接口,`OpenAICompatibleLLM` 是唯一实现,`get_llm(provider)` 是工厂:

```python
from rag_tutorial import get_llm

llm = get_llm()                          # 用 .env 中的提供方
llm = get_llm("ollama")                  # 强制用 ollama
answer = llm.chat([
    {"role": "system", "content": "你是 RAG 助手"},
    {"role": "user", "content": "什么是 RAG?"},
])
for token in llm.stream([{"role":"user","content":"讲个笑话"}]):
    print(token, end="", flush=True)     # 流式
```

**`embeddings.py`** — Embedding 抽象,结构与 LLM 对称:

```python
from rag_tutorial import get_embedder
import numpy as np

emb = get_embedder()
vec = emb.embed("什么是 RAG")            # → np.ndarray, shape=(dim,)
mat = emb.embed(["文本1", "文本2"])       # → shape=(2, dim)
print(emb.dim)                           # 维度,如 1536
```

**`utils.py`** — 相似度计算、来源格式化、语料加载等通用工具。

### 为什么这样设计

- **解耦**:章节代码只依赖抽象接口,不直接 `import openai`。换 SDK、换提供方,章节代码零改动。
- **可切换**:`.env` 改一行,全教程从 OpenAI 切到本地 Ollama,适合离线/成本敏感场景。
- **可教学**:抽象层本身的代码就是「依赖反转」的好范例。

---

## 1.7 动手:验证环境

运行本章示例,确认抽象层可用:

```bash
uv run python chapters/ch01_overview/demo_env.py
```

> 若未配置真实 API Key,示例会跳过实际调用 LLM,只验证「对象构造 + 配置切换 + 相似度计算」——这部分不联网。要跑通完整 LLM 调用,请在 `.env` 填入可用密钥。

---

## 实践练习

1. **切换提供方**:把 `.env` 中 `LLM_PROVIDER` 改为 `ollama`,运行 `demo_env.py`,观察 `get_llm()` 返回的模型名变化。(若未安装 Ollama,构造对象也会成功,只是实际调用会失败。)
2. **理解优先级**:阅读 `llm.py` 的 `get_llm()`,梳理「调用参数 > .env > PROVIDERS 默认值」三级覆盖逻辑,思考为什么这样设计。
3. **画流程图**:用你自己的话,把 1.1 节的 RAG 流程图重画一遍,标注每一步对应后续哪一章。

## 小结

- RAG = 检索 + 生成,给 LLM「开卷考试」,缓解知识截止、幻觉、私有知识缺失。
- RAG 补知识、微调改风格,二者互补。
- 本教程用 uv 管理依赖,核心依赖 + 各章分组;所有提供方走 OpenAI 兼容接口,`.env` 一行切换。
- 共享抽象层 `get_llm()` / `get_embedder()` 是全教程的地基,后续章节只写 RAG 业务逻辑。

## 延伸阅读

- Lewis et al., 2020. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*(RAG 原始论文)
- [uv 官方文档](https://docs.astral.sh/uv/)
- [OpenAI 兼容接口规范](https://platform.openai.com/docs/api-reference)

下一章:[第 2 章 文档加载与预处理](../ch02_document_loading/README.md)
