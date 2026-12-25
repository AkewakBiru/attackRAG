"""Module 2 (Part A): Vector & Lexical Indexing for AttackRAG.

Builds and persists:
1. Dense embeddings via a local SentenceTransformer model (default: BAAI/bge-base-en-v1.5).
2. A configurable FAISS index (`flat`, `hnsw`, `ivf`, or `ivfpq`) using inner product
   on L2-normalized vectors (equivalent to cosine similarity) or L2 distance.
3. A BM25 lexical index (`BM25Okapi`) backed by the cybersecurity-aware tokenizer.
4. Chunk metadata, token-length truncation audit, and an index manifest.

CLI usage:
    python -m src.indexer --chunks res/processed_chunks.json --index-dir indexes/hnsw_default
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.models import Chunk, load_chunks, save_chunks_jsonl
from src.tokenizer import tokenize_cti

if sys.platform == "darwin":
    faiss.omp_set_num_threads(1)

IndexType = Literal["flat", "hnsw", "ivf", "ivfpq"]
MetricType = Literal["ip", "l2"]


def select_device(preferred: str | None = None) -> str:
    """Pick the fastest available local PyTorch device."""
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class IndexConfig:
    """Configuration for embedding generation and FAISS index construction."""

    embedding_model: str = "BAAI/bge-base-en-v1.5"
    index_type: IndexType = "hnsw"
    metric: MetricType = "ip"
    normalize_embeddings: bool = True

    # HNSW parameters
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    # IVF / IVF-PQ parameters
    ivf_nlist: int | None = None
    ivf_nprobe: int = 10
    pq_m: int = 16
    pq_nbits: int = 8

    # Encoding settings
    batch_size: int = 64
    device: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _faiss_metric(metric: MetricType) -> int:
    if metric == "ip":
        return faiss.METRIC_INNER_PRODUCT
    if metric == "l2":
        return faiss.METRIC_L2
    raise ValueError(f"Unsupported metric: {metric}")


def _resolve_nlist(num_vectors: int, requested: int | None) -> int:
    """Choose a valid IVF cluster count for the corpus size."""
    if num_vectors < 4:
        return 1
    if requested is not None:
        return max(1, min(requested, num_vectors // 2))
    auto = int(math.sqrt(num_vectors))
    return max(4, min(auto, num_vectors // 4))


def _resolve_pq_nbits(num_vectors: int, requested: int) -> int:
    """Ensure FAISS PQ has enough training vectors for 2**nbits centroids."""
    nbits = requested
    while nbits > 4 and num_vectors < (1 << nbits):
        nbits -= 1
    return max(4, nbits)


def build_faiss_index(
    embeddings: np.ndarray,
    config: IndexConfig,
) -> tuple[faiss.Index, float, dict]:
    """Construct and populate a FAISS index from a (N, D) float32 matrix.

    Returns:
        (faiss_index, build_time_ms, resolved_params)
    """
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D float32 array.")

    num_vectors, dim = vectors.shape
    metric_id = _faiss_metric(config.metric)
    resolved: dict = {"index_type": config.index_type, "metric": config.metric}

    t0 = time.perf_counter()

    if config.index_type == "flat":
        index = faiss.IndexFlatIP(dim) if config.metric == "ip" else faiss.IndexFlatL2(dim)
        index.add(vectors)

    elif config.index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, config.hnsw_m, metric_id)
        index.hnsw.efConstruction = config.hnsw_ef_construction
        index.hnsw.efSearch = config.hnsw_ef_search
        index.add(vectors)
        resolved.update(
            {
                "hnsw_m": config.hnsw_m,
                "hnsw_ef_construction": config.hnsw_ef_construction,
                "hnsw_ef_search": config.hnsw_ef_search,
            }
        )

    elif config.index_type == "ivf":
        nlist = _resolve_nlist(num_vectors, config.ivf_nlist)
        quantizer = faiss.IndexFlatIP(dim) if config.metric == "ip" else faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFFlat(quantizer, dim, nlist, metric_id)
        index.train(vectors)
        index.add(vectors)
        nprobe = min(config.ivf_nprobe, nlist)
        index.nprobe = nprobe
        resolved.update({"ivf_nlist": nlist, "ivf_nprobe": nprobe})

    elif config.index_type == "ivfpq":
        if dim % config.pq_m != 0:
            raise ValueError(
                f"Embedding dim ({dim}) must be divisible by pq_m ({config.pq_m})."
            )
        nlist = _resolve_nlist(num_vectors, config.ivf_nlist)
        nbits = _resolve_pq_nbits(num_vectors, config.pq_nbits)
        quantizer = faiss.IndexFlatIP(dim) if config.metric == "ip" else faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, config.pq_m, nbits, metric_id)
        index.train(vectors)
        index.add(vectors)
        nprobe = min(config.ivf_nprobe, nlist)
        index.nprobe = nprobe
        resolved.update(
            {
                "ivf_nlist": nlist,
                "ivf_nprobe": nprobe,
                "pq_m": config.pq_m,
                "pq_nbits": nbits,
            }
        )

    else:
        raise ValueError(f"Unsupported index_type: {config.index_type}")

    build_time_ms = (time.perf_counter() - t0) * 1000.0
    return index, build_time_ms, resolved


class AttackRAGIndexer:
    """Offline indexer producing dense FAISS and sparse BM25 artifacts."""

    def __init__(self, config: IndexConfig | None = None) -> None:
        self.config = config or IndexConfig()
        self.device = select_device(self.config.device)
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(
                self.config.embedding_model,
                device=self.device,
            )
        return self._model

    def audit_chunk_lengths(self, chunks: list[Chunk]) -> dict:
        """Check how many chunks exceed the embedding model's max token window."""
        if self._model is None or not hasattr(self._model, "tokenizer"):
            char_lengths = [len(c.text) for c in chunks]
            return {
                "max_seq_length": None,
                "max_chunk_chars": max(char_lengths, default=0),
                "mean_chunk_chars": round(float(np.mean(char_lengths)), 1) if char_lengths else 0.0,
                "oversized_chunks": 0,
            }

        max_seq = int(getattr(self._model, "max_seq_length", 512) or 512)
        tokenizer = self._model.tokenizer
        token_counts = [
            len(tokenizer.encode(c.text, add_special_tokens=True, truncation=False))
            for c in chunks
        ]
        oversized = [
            (chunks[i].chunk_id, count)
            for i, count in enumerate(token_counts)
            if count > max_seq
        ]
        if oversized:
            sample = ", ".join(f"{cid} ({cnt} tok)" for cid, cnt in oversized[:3])
            print(
                f"[WARN] {len(oversized)}/{len(chunks)} chunks exceed {max_seq}-token limit "
                f"and will be truncated by {self.config.embedding_model} (e.g. {sample}).",
                file=sys.stderr,
            )
        return {
            "max_seq_length": max_seq,
            "max_chunk_tokens": max(token_counts, default=0),
            "mean_chunk_tokens": round(float(np.mean(token_counts)), 1) if token_counts else 0.0,
            "oversized_chunks": len(oversized),
        }

    def embed_texts(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        """Encode passage texts into float32 embeddings."""
        embeddings = self.model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(embeddings, dtype=np.float32)

    def build_bm25(self, chunks: list[Chunk]) -> tuple[BM25Okapi, float]:
        """Build BM25Okapi lexical index with the CTI-aware tokenizer."""
        t0 = time.perf_counter()
        tokenized_corpus = [tokenize_cti(chunk.text) for chunk in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        build_time_ms = (time.perf_counter() - t0) * 1000.0
        return bm25, build_time_ms

    def build_and_save(
        self,
        chunks: list[Chunk],
        index_dir: str | Path,
        *,
        cached_embeddings: np.ndarray | None = None,
        save_embeddings: bool = True,
        show_progress: bool = True,
    ) -> dict:
        """Build FAISS + BM25 indexes from `chunks` and persist to `index_dir`.

        If `cached_embeddings` is provided, skips model inference so you can
        rapidly compare Flat, HNSW, IVF, and IVF-PQ on identical embeddings.
        """
        if not chunks:
            raise ValueError("Cannot build index from an empty chunk list.")

        out_dir = Path(index_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        if cached_embeddings is not None:
            embeddings = np.ascontiguousarray(cached_embeddings, dtype=np.float32)
            if embeddings.shape[0] != len(chunks):
                raise ValueError(
                    f"Embeddings count ({embeddings.shape[0]}) != chunks count ({len(chunks)})."
                )
            embed_time_ms = 0.0
        else:
            t_emb = time.perf_counter()
            embeddings = self.embed_texts(
                [c.text for c in chunks],
                show_progress=show_progress,
            )
            embed_time_ms = (time.perf_counter() - t_emb) * 1000.0

        token_stats = self.audit_chunk_lengths(chunks)
        faiss_index, faiss_build_ms, resolved_params = build_faiss_index(
            embeddings,
            self.config,
        )
        bm25_index, bm25_build_ms = self.build_bm25(chunks)

        faiss_path = out_dir / "index.faiss"
        bm25_path = out_dir / "bm25.pkl"
        chunks_path = out_dir / "chunks.jsonl"
        embeddings_path = out_dir / "embeddings.npy"
        manifest_path = out_dir / "manifest.json"

        faiss.write_index(faiss_index, str(faiss_path))
        with bm25_path.open("wb") as fh:
            pickle.dump(bm25_index, fh, protocol=pickle.HIGHEST_PROTOCOL)
        save_chunks_jsonl(chunks, chunks_path)

        if save_embeddings:
            np.save(embeddings_path, embeddings)

        manifest = {
            "embedding_model": self.config.embedding_model,
            "embedding_dim": int(embeddings.shape[1]),
            "num_chunks": len(chunks),
            "normalize_embeddings": self.config.normalize_embeddings,
            "index_type": self.config.index_type,
            "metric": self.config.metric,
            "resolved_index_params": resolved_params,
            "token_stats": token_stats,
            "config": self.config.to_dict(),
            "timings_ms": {
                "embed_ms": round(embed_time_ms, 2),
                "faiss_build_ms": round(faiss_build_ms, 2),
                "bm25_build_ms": round(bm25_build_ms, 2),
            },
            "artifact_bytes": {
                "faiss_bytes": faiss_path.stat().st_size,
                "bm25_bytes": bm25_path.stat().st_size,
                "chunks_bytes": chunks_path.stat().st_size,
            },
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest


def rebuild_vector_index(
    source_dir: str | Path,
    target_dir: str | Path,
    new_config: IndexConfig,
) -> dict:
    """Build a different FAISS index type reusing cached embeddings and BM25.

    Allows fair, fast apples-to-apples benchmarks across Flat, HNSW, IVF, and IVF-PQ.
    """
    src = Path(source_dir)
    dst = Path(target_dir)
    dst.mkdir(parents=True, exist_ok=True)

    embeddings = np.load(src / "embeddings.npy")
    chunks = load_chunks(src / "chunks.jsonl")
    src_manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))

    faiss_index, faiss_build_ms, resolved_params = build_faiss_index(
        embeddings,
        new_config,
    )

    faiss_path = dst / "index.faiss"
    faiss.write_index(faiss_index, str(faiss_path))

    for filename in ("bm25.pkl", "chunks.jsonl"):
        src_file = src / filename
        dst_file = dst / filename
        if src_file.resolve() != dst_file.resolve():
            shutil.copy2(src_file, dst_file)

    manifest = {
        "embedding_model": new_config.embedding_model,
        "embedding_dim": int(embeddings.shape[1]),
        "num_chunks": len(chunks),
        "normalize_embeddings": new_config.normalize_embeddings,
        "index_type": new_config.index_type,
        "metric": new_config.metric,
        "resolved_index_params": resolved_params,
        "token_stats": src_manifest.get("token_stats", {}),
        "config": new_config.to_dict(),
        "timings_ms": {
            "embed_ms": 0.0,
            "faiss_build_ms": round(faiss_build_ms, 2),
            "bm25_build_ms": 0.0,
        },
        "artifact_bytes": {
            "faiss_bytes": faiss_path.stat().st_size,
            "bm25_bytes": (dst / "bm25.pkl").stat().st_size,
            "chunks_bytes": (dst / "chunks.jsonl").stat().st_size,
        },
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build AttackRAG FAISS + BM25 indexes from ingested chunks."
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("res/processed_chunks.json"),
        help="Path to Member 1's processed_chunks.json (or .jsonl).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=Path("indexes/hnsw_default"),
        help="Output directory for index artifacts.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="BAAI/bge-base-en-v1.5",
        help="HuggingFace SentenceTransformer model name.",
    )
    parser.add_argument(
        "--index-type",
        choices=["flat", "hnsw", "ivf", "ivfpq"],
        default="hnsw",
        help="FAISS index structure to construct.",
    )
    parser.add_argument(
        "--metric",
        choices=["ip", "l2"],
        default="ip",
        help="Vector similarity metric (ip on L2-normalized vectors = cosine).",
    )
    parser.add_argument("--hnsw-m", type=int, default=32)
    parser.add_argument("--hnsw-ef-construction", type=int, default=200)
    parser.add_argument("--hnsw-ef-search", type=int, default=64)
    parser.add_argument("--ivf-nlist", type=int, default=None)
    parser.add_argument("--ivf-nprobe", type=int, default=10)
    parser.add_argument("--pq-m", type=int, default=16)
    parser.add_argument("--pq-nbits", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-save-embeddings", action="store_true")
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    try:
        chunks = load_chunks(args.chunks)
        if not chunks:
            raise ValueError(
                f"Chunk file '{args.chunks}' is empty. Run src/ingest.py first."
            )
        config = IndexConfig(
            embedding_model=args.embedding_model,
            index_type=args.index_type,
            metric=args.metric,
            hnsw_m=args.hnsw_m,
            hnsw_ef_construction=args.hnsw_ef_construction,
            hnsw_ef_search=args.hnsw_ef_search,
            ivf_nlist=args.ivf_nlist,
            ivf_nprobe=args.ivf_nprobe,
            pq_m=args.pq_m,
            pq_nbits=args.pq_nbits,
            batch_size=args.batch_size,
        )
        indexer = AttackRAGIndexer(config)
        manifest = indexer.build_and_save(
            chunks,
            args.index_dir,
            save_embeddings=not args.no_save_embeddings,
        )
        print(
            f"[DONE] Indexed {manifest['num_chunks']} chunks ({manifest['index_type']}, "
            f"dim={manifest['embedding_dim']}) -> {args.index_dir}"
        )
    except Exception as exc:
        print(f"[ERROR] Indexing failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
