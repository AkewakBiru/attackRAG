"""Shared data contracts between AttackRAG pipeline modules.

Member 1 (src/ingest.py) writes JSONL to `res/processed_chunks.json`.
Member 2 (src/indexer.py, src/retriever.py) indexes `Chunk` objects and returns `SearchResult`.
Member 3 (src/guardrails.py) and Member 4 (src/evaluate.py, main.py) consume `SearchResult`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CHUNKS_PATH = "res/processed_chunks.json"


@dataclass
class Chunk:
    """A single indexed text unit produced by ingestion."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        metadata = dict(data.get("metadata", {}))
        if not metadata.get("source_file") and metadata.get("source"):
            metadata["source_file"] = Path(metadata["source"]).name
        headers = metadata.get("headers")
        if isinstance(headers, dict) and not metadata.get("section_header"):
            for level in range(6, 0, -1):
                header = headers.get(f"Header {level}") or headers.get(f"h{level}")
                if header:
                    metadata["section_header"] = header
                    break
        return cls(
            chunk_id=str(data["chunk_id"]),
            text=str(data["text"] if "text" in data else data["data"]),
            metadata=metadata,
        )


@dataclass
class RetrievedChunk:
    """A retrieved chunk with per-stage scores for inspection and benchmarking."""

    chunk_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchResult:
    """Structured retrieval output passed to Member 3 (guardrails) and Member 4 (eval)."""

    query: str
    mode: str
    index_type: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    top_score: float
    low_confidence: bool

    @property
    def retrieved_chunk_ids(self) -> list[str]:
        return [c.chunk_id for c in self.chunks]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "index_type": self.index_type,
            "retrieved_chunk_ids": self.retrieved_chunk_ids,
            "latency_ms": self.latency_ms,
            "top_score": self.top_score,
            "low_confidence": self.low_confidence,
            "chunks": [c.to_dict() for c in self.chunks],
        }


def save_chunks_json(chunks: list[Chunk], path: str | Path) -> None:
    """Persist chunks as a standard JSON array."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [c.to_dict() for c in chunks]
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def save_chunks_jsonl(chunks: list[Chunk], path: str | Path) -> None:
    """Persist chunks as newline-delimited JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: str | Path) -> list[Chunk]:
    """Load chunks from a newline-delimited JSON file."""
    chunks: list[Chunk] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(Chunk.from_dict(json.loads(line)))
    return chunks


def load_chunks(path: str | Path) -> list[Chunk]:
    """Load chunks transparently from either Member 1's JSON array or JSONL."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Chunk file not found: {src}")

    with src.open(encoding="utf-8") as fh:
        first = next((line.lstrip() for line in fh if line.strip()), "")
        if first.startswith("["):
            fh.seek(0)
            return [Chunk.from_dict(item) for item in json.load(fh)]

    return load_chunks_jsonl(src)
