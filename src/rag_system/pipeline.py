from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from .generator import AnswerGenerator
from .ingestion import load_markdown_chunks
from .retriever import TfidfRetriever
from .schemas import RetrievedChunk


@dataclass
class RagResponse:
    answer: str
    retrieved: List[RetrievedChunk]


class RagPipeline:
    def __init__(self, kb_dir: str | Path, model: str | None = None) -> None:
        self.kb_dir = Path(kb_dir)
        self.retriever = TfidfRetriever()
        self.generator = AnswerGenerator(model=model)

    def build_index(self) -> int:
        chunks = load_markdown_chunks(self.kb_dir)
        self.retriever.fit(chunks)
        return len(chunks)

    def ask(self, question: str, top_k: int = 3) -> RagResponse:
        retrieved = self.retriever.search(question, top_k=top_k)
        answer = self.generator.generate(question, retrieved)
        return RagResponse(answer=answer, retrieved=retrieved)
