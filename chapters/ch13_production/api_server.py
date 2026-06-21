"""第 13 章 示例:用 FastAPI 把 RAG 封装为 HTTP 服务。

运行:
  uv sync --group ch13
  uv run uvicorn api_server:app --app-dir chapters/ch13_production --reload
  # 另开终端:
  curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
       -d '{"question": "RAG 如何缓解幻觉"}'

依赖:需先 `uv sync --group ch13`(fastapi、uvicorn)。

端点:
  GET  /health  健康检查
  POST /ask     问答:{question} -> {answer, sources}

注意:请求体模型 AskRequest 必须定义在模块级(而非 create_app 闭包内),
否则 FastAPI 的 get_type_hints 无法解析注解,会把它误当 query 参数导致 422。
"""
from __future__ import annotations

from typing import Any

from rag_tutorial import (
    cosine_similarity,
    get_embedder,
    get_llm,
    hashing_embed,
    load_sample_docs,
    settings,
)

# ---- 延迟导入 FastAPI / Pydantic(缺依赖时友好降级)----
try:
    from fastapi import FastAPI
    from pydantic import BaseModel
    _HAS_FASTAPI = True
except ImportError:
    FastAPI = None  # type: ignore[assignment]
    BaseModel = None  # type: ignore[assignment]
    _HAS_FASTAPI = False


# ---- 请求体模型(模块级,供 FastAPI 解析)----
if _HAS_FASTAPI:
    class AskRequest(BaseModel):  # type: ignore[misc]
        question: str
else:
    AskRequest = None  # type: ignore[assignment]


# ---- 启动时构建索引(进程级,复用)----
TEXTS, METAS = [], []
for _d in load_sample_docs():
    for _para in _d["content"].split("\n\n"):
        _para = _para.strip()
        if len(_para) > 20:
            TEXTS.append(_para)
            METAS.append({"source": _d["source"]})

_EMBED_FN = (get_embedder().embed
             if (settings.embed_provider == "ollama" or settings.embed_api_key)
             else lambda t: hashing_embed(t, 256))
_MATRIX = _EMBED_FN(TEXTS)


def retrieve(question: str, top_k: int = 4) -> list[dict[str, Any]]:
    sims = cosine_similarity(_EMBED_FN(question), _MATRIX)
    order = sims.argsort()[::-1][:top_k]
    return [
        {"source": METAS[i]["source"], "content": TEXTS[i], "score": float(sims[i])}
        for i in order
    ]


SYSTEM = ("你是一名严谨的助手。仅基于【检索上下文】回答,用 [1][2] 标注引用,"
          "上下文不足则说明。不要编造。")


def answer_question(question: str) -> dict[str, Any]:
    sources = retrieve(question)
    context = "\n\n".join(f"[{i}] {s['content']}" for i, s in enumerate(sources, 1))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"【检索上下文】\n{context}\n\n【问题】{question}"},
    ]
    if settings.llm_provider != "ollama" and not settings.llm_api_key:
        answer = "[未配置 LLM_API_KEY,跳过生成] 已检索到上下文,见 sources。"
    else:
        answer = get_llm().chat(messages, temperature=0.3)
    return {"answer": answer, "sources": [{"source": s["source"], "score": s["score"]} for s in sources]}


def create_app():
    """构造 FastAPI app。"""
    app = FastAPI(title="RAG Tutorial API", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(TEXTS)}

    @app.post("/ask")
    def ask(req: AskRequest):  # type: ignore[valid-type]
        return answer_question(req.question)

    return app


# 模块级 app,供 uvicorn api_server:app 加载
app = create_app() if _HAS_FASTAPI else None


if __name__ == "__main__":
    import sys
    from rag_tutorial import setup_console
    setup_console()
    if app is None:
        print("[跳过] 未安装 fastapi/uvicorn。请先运行:uv sync --group ch13")
        print("       然后用:uv run uvicorn api_server:app --app-dir chapters/ch13_production --reload")
        sys.exit(0)
    print("FastAPI app 已就绪。请用 uvicorn 启动:")
    print("  uv run uvicorn api_server:app --app-dir chapters/ch13_production --reload")
