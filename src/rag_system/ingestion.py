from __future__ import annotations

from pathlib import Path
from typing import List

from .schemas import DocumentChunk


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    text = " ".join(text.split())
    if len(text) <= chunk_size:
        return [text]

    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def load_markdown_chunks(kb_dir: str | Path) -> List[DocumentChunk]:
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base path does not exist: {kb_path}")

    chunks: List[DocumentChunk] = []
    for md_file in sorted(kb_path.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        for idx, text_chunk in enumerate(chunk_text(content), start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{md_file.stem}-{idx}",
                    source=md_file.name,
                    text=text_chunk,
                )
            )
    return chunks
