from __future__ import annotations

import argparse
from pathlib import Path

from src.rag_system.pipeline import RagPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interview-ready Python RAG demo")
    parser.add_argument("--kb-dir", default="data/kb", help="Knowledge base directory")
    parser.add_argument("--question", required=True, help="Question for the RAG system")
    parser.add_argument("--top-k", type=int, default=3, help="Number of retrieved chunks")
    parser.add_argument("--model", default=None, help="OpenAI model name")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = RagPipeline(Path(args.kb_dir), model=args.model)
    chunk_count = pipeline.build_index()
    response = pipeline.ask(args.question, top_k=args.top_k)

    print("=" * 70)
    print(f"Indexed chunks: {chunk_count}")
    print(f"Question: {args.question}")
    print("-" * 70)
    print("Retrieved chunks:")
    for item in response.retrieved:
        print(
            f"- {item.chunk.chunk_id} ({item.chunk.source}) | score={item.score:.4f}"
        )
    print("-" * 70)
    print("Answer:")
    print(response.answer)
    print("=" * 70)


if __name__ == "__main__":
    main()
