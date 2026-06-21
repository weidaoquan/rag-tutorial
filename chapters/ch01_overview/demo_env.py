"""第 1 章 示例:验证环境与共享抽象层。

运行:uv run python chapters/ch01_overview/demo_env.py

本脚本不强制要求真实 API Key:
- 无 Key 时,只验证「配置读取 / 提供方切换 / 相似度计算」(不联网)。
- 有 Key 时,额外做一次真实 LLM 调用,确认端到端可用。
"""
from __future__ import annotations

import sys

import numpy as np

from rag_tutorial import (
    PROVIDERS,
    settings,
    get_llm,
    get_embedder,
    cosine_similarity,
    load_sample_docs,
    pretty_print,
    setup_console,
)


def step(title: str) -> None:
    print(f"\n{'─' * 50}\n{title}\n{'─' * 50}")


def check_env() -> None:
    step("1. 配置读取(来自 .env)")
    print(f"  project_root    = {settings.project_root}")
    print(f"  llm_provider    = {settings.llm_provider}")
    print(f"  llm_model       = {settings.llm_model}")
    print(f"  embed_provider  = {settings.embed_provider}")
    print(f"  embed_model     = {settings.embed_model}")


def check_provider_switch() -> None:
    step("2. 提供方切换(只构造对象,不联网)")
    for provider in PROVIDERS:
        llm = get_llm(provider)
        print(f"  {provider:8s} -> {llm}")
    # 同理 embedder
    emb = get_embedder("ollama")
    print(f"  embedder(ollama) -> {emb}")


def check_similarity() -> None:
    step("3. 余弦相似度(纯数值,不联网)")
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    docs = np.array(
        [[1.0, 0.0, 0.0],   # 完全相关
         [0.0, 1.0, 0.0],   # 无关
         [0.7, 0.7, 0.0]],  # 部分相关
        dtype=np.float32,
    )
    sims = cosine_similarity(query, docs)
    labels = ["完全相关", "无关", "部分相关"]
    for label, sim in zip(labels, sims):
        print(f"  {label}: cosine = {sim:.3f}")


def check_corpus() -> None:
    step("4. 示例语料加载")
    docs = load_sample_docs()
    print(f"  共加载 {len(docs)} 篇文档:")
    for d in docs:
        print(f"    - {d['source']}: {len(d['content'])} 字符")


def check_llm_call() -> None:
    step("5. 真实 LLM 调用(需要可用 API Key,无则跳过)")
    # 简单判断:openai/deepseek/zhipu 这类远程提供方需要 key;ollama 本地不需要
    needs_key = settings.llm_provider in {"openai", "deepseek", "zhipu"}
    if needs_key and not settings.llm_api_key:
        print("  [跳过] 未检测到 LLM_API_KEY。请在 .env 中配置后重试。")
        return
    try:
        llm = get_llm()
        answer = llm.chat(
            [
                {"role": "system", "content": "你是一名简洁的 RAG 讲师。"},
                {"role": "user", "content": "用一句话解释什么是 RAG。"},
            ],
            temperature=0.3,
        )
        pretty_print(f"LLM 回答({settings.llm_provider}/{settings.llm_model})", answer)
    except Exception as e:  # noqa: BLE001
        print(f"  [调用失败] {type(e).__name__}: {e}")
        print("  请检查 .env 中的密钥与 base_url 配置。")


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 1 章 环境验证:RAG 教程共享抽象层")
    print("=" * 60)
    check_env()
    check_provider_switch()
    check_similarity()
    check_corpus()
    check_llm_call()
    print("\n[完成] 环境验证通过。后续章节代码都基于这套抽象层。\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
