"""Module 2 (Part B): Hybrid Retrieval & Cross-Encoder Re-ranking for AttackRAG.

Supports four retrieval modes for clean ablation studies:
- `dense`: FAISS vector similarity search only.
- `bm25`: BM25Okapi lexical search with CTI-aware tokenization only.
- `hybrid`: Reciprocal Rank Fusion (RRF) combining Dense + BM25 candidate lists.
- `hybrid_rerank`: Hybrid RRF candidates re-ranked by a local Cross-Encoder.

Automatically loads the matching query embedding backend (`ollama` or
`sentence-transformers`) recorded in `manifest.json`. Cross-encoder re-ranking
uses a local SentenceTransformers CrossEncoder because Ollama does not provide
a native cross-encoder sequence-classification endpoint.

CLI usage:
    python -m src.retriever "How did TeamPCP compromise Cisco?" --index-dir indexes/hnsw_default
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.embedder import (
    EmbeddingBackend,
    TextEmbedder,
    create_embedder,
    select_device,
)
from src.models import Chunk, RetrievedChunk, SearchResult, load_chunks
from src.tokenizer import tokenize_cti

RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]

# Metadata keys where Member 1 stores comma-separated strings (e.g., "t1660, cve.2026").
_CSV_LIST_KEYS = frozenset({"tactic", "tags"})


@dataclass
class RetrieverConfig:
    """Runtime retrieval, fusion, re-ranking, and trap-confidence settings."""

    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rrf_k: int = 60
    dense_weight: float = 1.0
    bm25_weight: float = 1.0
    candidate_k: int = 30
    rerank_threshold: float = 1.5
    dense_threshold: float = 0.45
    device: str | None = None
    ollama_base_url: str | None = None


def _extract_values(value: Any, *, split_csv: bool = False) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip().lower() for v in value if str(v).strip()]
    text = str(value).strip().lower()
    if not text:
        return []
    if split_csv and "," in text:
        return [part.strip() for part in text.split(",") if part.strip()]
    return [text]


_FORMAT_ALIASES = {"md": "markdown", "nvd_json": "nvd_cve", "stix_json": "stix2.1"}


def _matches_filters(chunk: Chunk, filters: dict[str, Any] | None) -> bool:
    """Return True if a chunk satisfies all requested metadata filter predicates.

    Supports Member 1's canonical keys (`format`, `attack_category`, `cve_id`,
    `mitre_id`, `tactic`, `tags`, `severity`, `section_header`, `source_file`)
    plus convenience aliases (`source_format`, `category`, `cve`, `date_from`, `date_to`).
    """
    if not filters:
        return True
    meta = chunk.metadata
    for key, expected in filters.items():
        if expected is None:
            continue
        exp_low = str(expected).strip().lower()
        if not exp_low:
            continue

        if key == "date_from":
            val = str(meta.get("date", ""))
            if not val or val < str(expected):
                return False
            continue
        if key == "date_to":
            val = str(meta.get("date", ""))
            if not val or val > str(expected):
                return False
            continue
        if key in ("cve", "cve_id"):
            cves = _extract_values(meta.get("cve_id")) + _extract_values(meta.get("cves"))
            if exp_low not in cves:
                return False
            continue
        if key in ("format", "source_format"):
            actual_fmt = str(meta.get("format", meta.get("source_format")) or "").strip().lower()
            if _FORMAT_ALIASES.get(actual_fmt, actual_fmt) != _FORMAT_ALIASES.get(exp_low, exp_low):
                return False
            continue
        if key in ("attack_category", "category"):
            actual_cat = meta.get("attack_category", meta.get("category"))
            if str(actual_cat or "").strip().lower() != exp_low:
                return False
            continue

        actual = meta.get(key)
        values = _extract_values(actual, split_csv=(key in _CSV_LIST_KEYS))
        if exp_low not in values:
            return False
    return True


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[list[int], float]],
    rrf_k: int = 60,
) -> list[tuple[int, float]]:
    """Fuse multiple ranked doc-index lists using weighted Reciprocal Rank Fusion.

    Args:
        ranked_lists: Sequence of (ordered_doc_indices, branch_weight).
        rrf_k: Rank smoothing constant (standard default: 60).

    Returns:
        List of (doc_idx, rrf_score) sorted descending by rrf_score.
    """
    scores: dict[int, float] = {}
    for doc_indices, weight in ranked_lists:
        for rank, doc_idx in enumerate(doc_indices, start=1):
            scores[doc_idx] = scores.get(doc_idx, 0.0) + weight / (rrf_k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class AttackRAGRetriever:
    """Online retriever supporting dense, BM25, RRF hybrid, and cross-encoder modes."""

    def __init__(
        self,
        index_dir: str | Path,
        config: RetrieverConfig | None = None,
        *,
        embedder: TextEmbedder | None = None,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.config = config or RetrieverConfig()
        self.device = select_device(self.config.device)

        self.manifest: dict = json.loads(
            (self.index_dir / "manifest.json").read_text(encoding="utf-8")
        )
        self.faiss_index: faiss.Index = faiss.read_index(
            str(self.index_dir / "index.faiss")
        )
        with (self.index_dir / "bm25.pkl").open("rb") as fh:
            self.bm25: BM25Okapi = pickle.load(fh)
        self.chunks: list[Chunk] = load_chunks(self.index_dir / "chunks.jsonl")

        # Older manifests built before dual-backend support used sentence-transformers.
        self.embedding_backend: EmbeddingBackend = self.manifest.get(
            "embedding_backend", "sentence-transformers"
        )
        self.embedding_model_name: str = self.manifest["embedding_model"]
        self.ollama_base_url: str = (
            self.config.ollama_base_url
            or self.manifest.get("ollama_base_url")
            or "http://localhost:11434"
        )
        self.index_type: str = self.manifest["index_type"]
        self.metric: str = self.manifest.get("metric", "ip")
        self.normalize_embeddings: bool = self.manifest.get("normalize_embeddings", True)

        self._embedder: TextEmbedder | None = embedder
        self._reranker: CrossEncoder | None = reranker

    @property
    def embedder(self) -> TextEmbedder:
        if self._embedder is None:
            self._embedder = create_embedder(
                self.embedding_backend,
                self.embedding_model_name,
                ollama_base_url=self.ollama_base_url,
                normalize_embeddings=self.normalize_embeddings,
                device=self.device,
            )
        return self._embedder

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(
                self.config.reranker_model,
                device=self.device,
            )
        return self._reranker

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query into a (1, D) float32 vector."""
        return self.embedder.embed_query(query)

    def _set_runtime_search_params(
        self,
        ef_search: int | None = None,
        nprobe: int | None = None,
    ) -> None:
        if ef_search is not None and hasattr(self.faiss_index, "hnsw"):
            self.faiss_index.hnsw.efSearch = ef_search
        if nprobe is not None and hasattr(self.faiss_index, "nprobe"):
            self.faiss_index.nprobe = nprobe

    def search_dense_raw(
        self,
        query_vec: np.ndarray,
        top_k: int,
        *,
        ef_search: int | None = None,
        nprobe: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run raw FAISS search using a precomputed (1, D) vector.

        Useful for isolating pure index latency and Recall@k vs exact Flat.
        """
        self._set_runtime_search_params(ef_search=ef_search, nprobe=nprobe)
        k = min(top_k, len(self.chunks))
        scores, indices = self.faiss_index.search(query_vec, k)
        return scores[0], indices[0]

    def _dense_candidates(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
        ef_search: int | None,
        nprobe: int | None,
    ) -> list[tuple[int, float]]:
        query_vec = self.encode_query(query)
        fetch_k = min(len(self.chunks), limit * 5 if filters else limit)
        raw_scores, raw_indices = self.search_dense_raw(
            query_vec,
            fetch_k,
            ef_search=ef_search,
            nprobe=nprobe,
        )

        results: list[tuple[int, float]] = []
        for idx, score in zip(raw_indices.tolist(), raw_scores.tolist()):
            if idx < 0:
                continue
            if not _matches_filters(self.chunks[idx], filters):
                continue
            sim = -float(score) if self.metric == "l2" else float(score)
            results.append((idx, sim))
            if len(results) >= limit:
                break
        return results

    def _bm25_candidates(
        self,
        query: str,
        limit: int,
        filters: dict[str, Any] | None,
    ) -> list[tuple[int, float]]:
        tokens = tokenize_cti(query)
        if not tokens:
            return []
        scores = np.asarray(self.bm25.get_scores(tokens), dtype=np.float64)
        nonzero = np.flatnonzero(scores > 0.0)
        if nonzero.size == 0:
            return []

        order = nonzero[np.argsort(scores[nonzero])[::-1]]
        results: list[tuple[int, float]] = []
        for idx in order.tolist():
            if not _matches_filters(self.chunks[idx], filters):
                continue
            results.append((idx, float(scores[idx])))
            if len(results) >= limit:
                break
        return results

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        filters: dict[str, Any] | None = None,
        candidate_k: int | None = None,
        ef_search: int | None = None,
        nprobe: int | None = None,
    ) -> SearchResult:
        """Retrieve the top-k chunks for `query` under the selected retrieval mode."""
        t0 = time.perf_counter()
        pool_k = max(top_k, candidate_k or self.config.candidate_k)

        dense_map: dict[int, float] = {}
        bm25_map: dict[int, float] = {}
        rrf_map: dict[int, float] = {}
        rerank_map: dict[int, float] = {}

        if mode == "dense":
            dense_hits = self._dense_candidates(query, top_k, filters, ef_search, nprobe)
            dense_map = dict(dense_hits)
            selected = [(idx, score) for idx, score in dense_hits[:top_k]]

        elif mode == "bm25":
            bm25_hits = self._bm25_candidates(query, top_k, filters)
            bm25_map = dict(bm25_hits)
            selected = [(idx, score) for idx, score in bm25_hits[:top_k]]

        elif mode in ("hybrid", "hybrid_rerank"):
            dense_hits = self._dense_candidates(query, pool_k, filters, ef_search, nprobe)
            bm25_hits = self._bm25_candidates(query, pool_k, filters)
            dense_map = dict(dense_hits)
            bm25_map = dict(bm25_hits)

            fused = reciprocal_rank_fusion(
                [
                    ([idx for idx, _ in dense_hits], self.config.dense_weight),
                    ([idx for idx, _ in bm25_hits], self.config.bm25_weight),
                ],
                rrf_k=self.config.rrf_k,
            )
            rrf_map = dict(fused)

            if mode == "hybrid":
                selected = fused[:top_k]
            else:
                rerank_pool = [idx for idx, _ in fused[:pool_k]]
                if rerank_pool:
                    pairs = [(query, self.chunks[idx].text) for idx in rerank_pool]
                    ce_scores = self.reranker.predict(pairs, show_progress_bar=False)
                    scored = sorted(
                        zip(rerank_pool, [float(s) for s in ce_scores]),
                        key=lambda kv: kv[1],
                        reverse=True,
                    )
                    rerank_map = dict(scored)
                    selected = scored[:top_k]
                else:
                    selected = []
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        retrieved: list[RetrievedChunk] = []
        for idx, final_score in selected:
            chunk = self.chunks[idx]
            retrieved.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                    dense_score=dense_map.get(idx),
                    bm25_score=bm25_map.get(idx),
                    rrf_score=rrf_map.get(idx),
                    rerank_score=rerank_map.get(idx),
                    final_score=float(final_score),
                )
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        top_score = retrieved[0].final_score if retrieved else float("-inf")

        if not retrieved:
            low_confidence = True
        elif mode == "hybrid_rerank":
            low_confidence = top_score < self.config.rerank_threshold
        elif mode == "dense":
            low_confidence = top_score < self.config.dense_threshold
        elif mode == "hybrid":
            top_dense = retrieved[0].dense_score
            low_confidence = (
                top_dense is not None and top_dense < self.config.dense_threshold
            )
        else:
            low_confidence = top_score <= 0.0

        return SearchResult(
            query=query,
            mode=mode,
            index_type=self.index_type,
            chunks=retrieved,
            latency_ms=round(latency_ms, 2),
            top_score=round(top_score, 4) if np.isfinite(top_score) else top_score,
            low_confidence=low_confidence,
        )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Query an AttackRAG FAISS + BM25 hybrid index."
    )
    parser.add_argument("query", type=str, help="Natural language or CVE/IOC query.")
    parser.add_argument("--index-dir", type=Path, default=Path("indexes/hnsw_default"))
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
        default="hybrid_rerank",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=30)
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    parser.add_argument("--rerank-threshold", type=float, default=1.5)
    parser.add_argument("--ollama-url", type=str, default=None)
    parser.add_argument("--format", dest="source_format", type=str, default=None)
    parser.add_argument("--attack-category", type=str, default=None)
    parser.add_argument("--cve", type=str, default=None)
    parser.add_argument("--json", dest="as_json", action="store_true")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    try:
        retriever = AttackRAGRetriever(
            args.index_dir,
            config=RetrieverConfig(
                reranker_model=args.reranker_model,
                candidate_k=args.candidate_k,
                rerank_threshold=args.rerank_threshold,
                ollama_base_url=args.ollama_url,
            ),
        )
        filters = {
            "format": args.source_format,
            "attack_category": args.attack_category,
            "cve": args.cve,
        }
        active_filters = {k: v for k, v in filters.items() if v is not None} or None
        result = retriever.search(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            filters=active_filters,
        )

        if args.as_json:
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
            return

        print(
            f"Query: {result.query}\n"
            f"Backend: {retriever.embedding_backend}:{retriever.embedding_model_name} | "
            f"Mode: {result.mode} | Index: {result.index_type} | "
            f"Latency: {result.latency_ms:.1f} ms | Top score: {result.top_score} | "
            f"Low confidence: {result.low_confidence}\n"
        )
        for rank, chunk in enumerate(result.chunks, start=1):
            src = chunk.metadata.get("source_file", "unknown")
            fmt = chunk.metadata.get("format", chunk.metadata.get("source_format", "?"))
            snippet = chunk.text[:220].replace("\n", " ")
            print(f"[{rank}] {chunk.chunk_id} ({fmt} | {src}) score={chunk.final_score:.4f}")
            print(f"    {snippet}...\n")
    except Exception as exc:
        print(f"[ERROR] Retrieval failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
