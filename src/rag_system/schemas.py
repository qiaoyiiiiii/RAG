from dataclasses import dataclass


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
