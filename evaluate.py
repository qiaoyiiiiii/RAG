from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

from src.rag_system.pipeline import RagPipeline


@dataclass
class EvalCase:
    question: str
    expected_keyword: str


def run_retrieval_eval() -> None:
    cases: List[EvalCase] = [
        EvalCase("RAG 的核心优势是什么？", "hallucination"),
        EvalCase("向量库在生产中怎么优化？", "HNSW"),
        EvalCase("面试里怎么展示一个 RAG Demo？", "retrieved"),
    ]

    pipeline = RagPipeline(Path("data/kb"))
    pipeline.build_index()

    hit = 0
    for case in cases:
        result = pipeline.ask(case.question, top_k=3)
        combined = " ".join([r.chunk.text for r in result.retrieved]).lower()
        ok = case.expected_keyword.lower() in combined
        hit += int(ok)
        print(
            f"Q: {case.question}\n"
            f"Expected keyword: {case.expected_keyword}\n"
            f"Hit: {'YES' if ok else 'NO'}\n"
            f"{'-' * 50}"
        )

    print(f"Recall-like hit rate: {hit}/{len(cases)} = {hit / len(cases):.2%}")


if __name__ == "__main__":
    run_retrieval_eval()
