from __future__ import annotations

from typing import List, Optional

import ollama
from dotenv import load_dotenv

from .schemas import RetrievedChunk


class AnswerGenerator:
    def __init__(self, model: Optional[str] = None) -> None:
        load_dotenv()
        self.model = model

    def _build_context(self, retrieved: List[RetrievedChunk]) -> str:
        blocks = []
        for item in retrieved:
            blocks.append(
                f"[{item.chunk.chunk_id} | {item.chunk.source} | score={item.score:.4f}]\n"
                f"{item.chunk.text}"
            )
        return "\n\n".join(blocks)

    def _fallback_answer(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        context = self._build_context(retrieved)
        return (
            "当前 Ollama 不可用或请求失败，返回离线演示答案。\n\n"
            f"问题：{question}\n\n"
            "基于检索到的内容，建议回答如下：\n"
            "RAG 通过先检索知识片段再生成答案，从而降低幻觉并提高可解释性。\n\n"
            "检索证据：\n"
            f"{context}"
        )

    def generate(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        if not retrieved:
            return "没有检索到任何相关内容，无法生成可靠答案。"

        context = self._build_context(retrieved)
        model = self.model or self._get_env("OLLAMA_MODEL", "qwen2.5:7b")
        host = self._get_env("OLLAMA_HOST", "http://127.0.0.1:11434")
        options = {
            "temperature": 0.1,
            "top_p": 0.7,
            "top_k": 10,
            "num_predict": -1,
            "repeat_penalty": 1.0,
            "mirostat": 0,
            "num_ctx": 512,
            "num_thread": -1,
        }

        try:
            client = ollama.Client(host=host)
            resp = client.chat(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "你是一个严谨的 RAG 助手。必须只根据提供的检索上下文作答，"
                            "如果上下文不足，请明确说明。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"问题：{question}\n\n检索上下文：\n{context}",
                    },
                ],
                options=options,
            )
            message = resp.get("message", {}).get("content")
            if message:
                return message
            return self._fallback_answer(question, retrieved)
        except Exception:
            # 本地服务未启动、模型未拉取等情况都降级，保证演示可持续
            return self._fallback_answer(question, retrieved)

    @staticmethod
    def _get_env(name: str, default: str) -> str:
        import os

        value = os.getenv(name)
        if value is None:
            return default
        value = value.strip()
        return value or default
