"""第 9 章 示例:流式生成。

运行:uv run python chapters/ch09_prompt_generation/streaming_generation.py
依赖:核心(需 LLM;无 Key 跳过)。

用 get_llm().stream() 逐 token 输出,演示流式体验。
"""
from __future__ import annotations

import sys

from rag_tutorial import get_llm, settings, setup_console


def has_llm() -> bool:
    if settings.llm_provider == "ollama":
        return True
    return bool(settings.llm_api_key)


def main() -> int:
    setup_console()
    print("=" * 60)
    print(" 第 9 章 · 流式生成")
    print("=" * 60)

    if not has_llm():
        print("\n[跳过] 需要 LLM。请在 .env 配置 LLM_API_KEY,或用本地 ollama。")
        return 0

    llm = get_llm()
    print(f"\n模型:{llm}\n流式输出:\n")

    messages = [
        {"role": "system", "content": "你是简洁的 RAG 讲师。"},
        {"role": "user", "content": "用三句话解释 RAG 如何降低幻觉。"},
    ]
    for token in llm.stream(messages):
        print(token, end="", flush=True)
    print("\n\n[完成] 流式生成让用户更早看到内容,改善体验。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
