# 第 12 章 RAG 评估

## 本章学习目标

- 理解为什么 RAG 需要专门的复合评估
- 掌握 RAGAS 核心指标:忠实度、答案相关性、上下文精确率/召回率
- 理解 LLM-as-judge 评估方法
- 能从零实现 faithfulness 与 answer relevance 评估
- 能用 LLM 自动构建评估测试集

---

## 12.1 为什么需要专门评估 RAG

RAG 是「检索 + 生成」的复合系统,只看「回答是否流畅」远远不够。一个看似通顺的回答可能:

1. 检索没召回到正确内容;
2. 召回了,但模型没用上;
3. 模型编造了检索中没有的内容(幻觉)。

若不把**检索质量**与**生成质量**分开评估,就无法定位瓶颈:是检索该优化,还是生成该优化?因此需要一组正交指标,分别衡量两个阶段。

## 12.2 RAGAS 指标体系

RAGAS(RAG Assessment)把评估拆成检索与生成两维:

### 检索质量
- **上下文精确率(Context Precision)**:检索到的上下文中,与回答真正相关的占比。衡量「召回的准不准」。
- **上下文召回率(Context Recall)**:回答所需信息是否都被检索到。衡量「该召回的有没有漏」。

### 生成质量
- **忠实度(Faithfulness)**:回答是否**完全基于**检索上下文,没有幻觉。**RAG 最重要的指标**——不忠实则溯源意义丧失。
- **答案相关性(Answer Relevancy)**:回答是否切题、是否冗余跑题。

```
检索:  Context Precision(准) + Context Recall(全)
生成:  Faithfulness(不幻觉) + Answer Relevancy(切题)
```

## 12.3 LLM-as-judge

RAGAS 用一个**评估模型(LLM)**自动打分,无需人工标注全部样本:

- **faithfulness**:把回答拆成原子陈述,逐一判断是否被上下文支持,支持比例即分数;
- **answer relevancy**:从回答反向生成可能的问题,与原问题算相似度,越相似越切题;
- **context recall**:用标准答案判断所需信息是否在上下文中。

需要一个**带标准答案的测试集**。可以用 LLM 从文档自动生成问答对,再人工抽检。

## 12.4 端到端指标

除组件指标外,还应跟踪:
- **回答正确性**:与标准答案的语义一致度;
- **延迟与成本**:首 token 延迟、总延迟、token 消耗;
- **拒答率**:该答却拒答 / 不该答却乱答的比例。

## 12.5 评估驱动的迭代

RAG 开发应是**评估驱动**:建立测试集 → 跑基线 → 改一个组件(换分块、加 rerank、换嵌入)→ 重新评估 → 看指标变化。**没有评估闭环,所有「优化」都是盲调。**

```
测试集 ─► 基线指标 ─► 改组件 A ─► 再评 ─► 对比 ─► 决策
                              └─► 改组件 B ─► 再评 ─► 对比
```

---

## 12.6 动手实现

| 文件 | 内容 | 依赖 |
|---|---|---|
| `build_testset.py` | LLM 从文档生成问答测试集 | 核心(需 LLM) |
| `custom_metrics.py` | 从零实现 faithfulness / answer relevance | 核心(需 LLM) |
| `ragas_eval.py` | 用 RAGAS 库评估 | `uv sync --group ch12` |

**构建测试集**(`build_testset.py`):用 `get_llm()` 从文档段落生成 `{question, answer, context}` 三元组,作为评估测试集。无 Key 时展示生成 prompt 与示例结构。

**自定义指标**(`custom_metrics.py`):从零实现两个核心指标:
- `faithfulness(answer, context)`:LLM 拆答案为原子陈述,逐一验证是否被上下文支持,返回支持比例;
- `answer_relevance(answer, question)`:LLM 从答案反推问题,与原问题相似度。

无 Key 时展示评估 prompt 与一个完整的评估流程示例。

**RAGAS 库**(`ragas_eval.py`):用 `ragas` 库对一组 `(question, answer, contexts, ground_truth)` 跑全套指标。需 ch12 组,未装则友好跳过。

---

## 实践练习

1. 用 `build_testset.py` 生成 10 条测试集,人工抽检质量,修正明显错误的问题。
2. 用 `custom_metrics.py` 评估一个「故意带幻觉」的回答,观察 faithfulness 是否下降。
3. 对比「加 rerank 前后」同一测试集的 context precision,量化 rerank 收益。

## 小结

- RAG 是检索+生成复合系统,需分阶段评估才能定位瓶颈。
- RAGAS 四指标:context precision/recall 衡量检索,faithfulness/relevancy 衡量生成。
- faithfulness(不幻觉)是 RAG 最重要的指标。
- LLM-as-judge 使大规模自动评估可行;评估驱动迭代是工程化关键。

## 延伸阅读

- [RAGAS 文档](https://docs.ragas.io/)
- Es et al., 2023. *RAGAS: Automated Evaluation of Retrieval Augmented Generation*
- [LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)

下一章:[第 13 章 生产部署与优化](../ch13_production/README.md)
