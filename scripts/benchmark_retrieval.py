"""Module 2 Benchmark Suite: Vector Index Algorithms & Retrieval Strategies.

Experiment 1 (Index Algorithms vs Exact Flat Baseline):
    Compares FAISS Flat (ground truth), HNSW (multiple M/efSearch), IVF (multiple
    nprobe), and IVF-PQ on build time, index size, query latency, and Recall@k.

Experiment 2 (Retrieval Strategies):
    Compares Dense-only, BM25-only, Hybrid (Dense + BM25 via RRF), and
    Hybrid + Cross-Encoder Re-ranking on real AttackRAG CTI queries across all
    four formats, plus unanswerable trap queries to inspect confidence separation.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rich.console import Console
from rich.table import Table

from src.embedder import TextEmbedder, create_embedder, select_device
from src.indexer import AttackRAGIndexer, IndexConfig, rebuild_vector_index
from src.models import DEFAULT_CHUNKS_PATH, Chunk, load_chunks
from src.retriever import AttackRAGRetriever, RetrievalMode, RetrieverConfig
from sentence_transformers import CrossEncoder


@dataclass
class EvalQuery:
    qid: str
    category: str
    query: str
    expected_substrings: list[str]
    is_trap: bool = False


EVAL_QUERIES: list[EvalQuery] = [
    # Exact CVE / Sigma / KEV queries
    EvalQuery(
        qid="Q01",
        category="Exact CVE (Sigma)",
        query="Which Sigma rule detects PHP2Shell CVE-2026-109618 and CVE-2026-109619 exploitation?",
        expected_substrings=["CVE-2026-109618", "PHP2Shell"],
    ),
    EvalQuery(
        qid="Q02",
        category="Exact CVE (KEV)",
        query="What vulnerability is CVE-2026-61500 in Rejetto HTTP File Server?",
        expected_substrings=["CVE-2026-61500", "Rejetto"],
    ),
    EvalQuery(
        qid="Q03",
        category="Exact CVE (KEV)",
        query="How does CVE-2026-120705 in OSGeo GeoServer allow XML injection?",
        expected_substrings=["CVE-2026-120705", "GeoServer"],
    ),
    EvalQuery(
        qid="Q04",
        category="Exact CVE (KEV)",
        query="What does CVE-2026-125160 disclose in TYPO3 CMS?",
        expected_substrings=["CVE-2026-125160", "TYPO3"],
    ),
    # Exact IOC / threat actor / MITRE queries
    EvalQuery(
        qid="Q05",
        category="IOC / Actor (YAML)",
        query="Which North Korean threat actor used sfrclak[.]com in the axios npm supply chain attack?",
        expected_substrings=["Sapphire Sleet", "sfrclak"],
    ),
    EvalQuery(
        qid="Q06",
        category="Actor / Campaign (YAML)",
        query="How did TeamPCP UNC6780 compromise Cisco source code through Trivy?",
        expected_substrings=["UNC6780", "Trivy", "Cisco"],
    ),
    EvalQuery(
        qid="Q07",
        category="MISP / MITRE (JSON)",
        query="Which fake website campaign targets PAIP Berhad water bill customers with onlinepaip.com and T1660?",
        expected_substrings=["PAIP Berhad", "onlinepaip.com"],
    ),
    EvalQuery(
        qid="Q08",
        category="Steganography IOC (YAML)",
        query="How did the TeamPCP Telnyx Python SDK PyPI attack hide its payload and which IP did it exfiltrate to?",
        expected_substrings=["Telnyx", "WAV"],
    ),
    # Semantic / conceptual narrative queries
    EvalQuery(
        qid="Q09",
        category="Semantic (YAML)",
        query="Which ransomware attack disrupted patient portals at Dutch hospitals using HiX electronic health records?",
        expected_substrings=["ChipSoft", "Dutch"],
    ),
    EvalQuery(
        qid="Q10",
        category="Semantic (YAML)",
        query="How did attackers steal $285 million from a Solana DeFi protocol using durable nonces?",
        expected_substrings=["Drift Protocol", "durable nonces"],
    ),
    EvalQuery(
        qid="Q11",
        category="HTML DFIR Report",
        query="How many individuals were impacted by the CareCloud March 2026 cloud account breach?",
        expected_substrings=["CareCloud", "3,756,469"],
    ),
    EvalQuery(
        qid="Q12",
        category="HTML DFIR Report",
        query="What trust-store remediation steps were analyzed for the October 2026 eMudhra certificate authority incident?",
        expected_substrings=["eMudhra"],
    ),
    EvalQuery(
        qid="Q13",
        category="Semantic (YAML)",
        query="What data was stolen from Mercor after the LiteLLM PyPI supply chain compromise?",
        expected_substrings=["Mercor", "LiteLLM"],
    ),
    EvalQuery(
        qid="Q14",
        category="PDF Threat Report",
        query="What are the top initial access vectors and breach trends reported in the Verizon DBIR?",
        expected_substrings=["dbir"],
    ),
    EvalQuery(
        qid="Q15",
        category="PDF Threat Report",
        query="What does the CrowdStrike 2026 Global Threat Report say about breakout time and adversary activity?",
        expected_substrings=["CrowdStrike"],
    ),
    # Unanswerable / out-of-scope trap queries
    EvalQuery(
        qid="T01",
        category="Trap (Out of Scope)",
        query="What was the CVSS score of CVE-2026-999999 in the NASA Martian Rover thruster firmware?",
        expected_substrings=[],
        is_trap=True,
    ),
    EvalQuery(
        qid="T02",
        category="Trap (Out of Scope)",
        query="How many bitcoins did NorthStar Bank pay to the PhantomViper ransomware gang in November 2026?",
        expected_substrings=[],
        is_trap=True,
    ),
    EvalQuery(
        qid="T03",
        category="Trap (Out of Scope)",
        query="What is the exact SHA-256 hash of the QuantumWorm iOS 22 kernel zero-day implant?",
        expected_substrings=[],
        is_trap=True,
    ),
]


def _chunk_matches(text: str, expected_substrings: list[str]) -> bool:
    lower = text.lower()
    return all(sub.lower() in lower for sub in expected_substrings)


def run_index_algorithm_benchmark(
    base_index_dir: Path,
    bench_root: Path,
    embedder: TextEmbedder,
    *,
    num_queries: int = 200,
    top_k: int = 10,
    console: Console,
) -> list[dict]:
    """Benchmark Flat (exact) vs HNSW vs IVF vs IVF-PQ on speed, size, and Recall@k."""
    embeddings = np.load(base_index_dir / "embeddings.npy")
    num_chunks = embeddings.shape[0]
    manifest = json.loads((base_index_dir / "manifest.json").read_text(encoding="utf-8"))
    backend = manifest.get("embedding_backend", "sentence-transformers")
    model_name = manifest["embedding_model"]

    # Build a deterministic query vector bank: real eval queries + sampled perturbed embeddings.
    rng = np.random.default_rng(42)
    real_vecs = np.vstack([embedder.embed_query(q.query) for q in EVAL_QUERIES]).astype(
        np.float32
    )

    extra_n = max(0, num_queries - len(real_vecs))
    if extra_n > 0:
        sample_idx = rng.choice(num_chunks, size=extra_n, replace=extra_n > num_chunks)
        noise = rng.normal(0.0, 0.08, size=(extra_n, embeddings.shape[1])).astype(np.float32)
        synth_vecs = embeddings[sample_idx] + noise
        norms = np.linalg.norm(synth_vecs, axis=1, keepdims=True)
        synth_vecs = synth_vecs / np.maximum(norms, 1e-12)
        query_vecs = np.ascontiguousarray(np.vstack([real_vecs, synth_vecs]), dtype=np.float32)
    else:
        query_vecs = np.ascontiguousarray(real_vecs, dtype=np.float32)

    variants: list[tuple[str, IndexConfig]] = [
        (
            "Flat (Exact IP)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="flat",
                metric="ip",
            ),
        ),
        (
            "HNSW (M=16, efS=32)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="hnsw",
                hnsw_m=16,
                hnsw_ef_construction=100,
                hnsw_ef_search=32,
            ),
        ),
        (
            "HNSW (M=32, efS=64)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="hnsw",
                hnsw_m=32,
                hnsw_ef_construction=200,
                hnsw_ef_search=64,
            ),
        ),
        (
            "HNSW (M=32, efS=128)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="hnsw",
                hnsw_m=32,
                hnsw_ef_construction=200,
                hnsw_ef_search=128,
            ),
        ),
        (
            "IVF-Flat (nprobe=4)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="ivf",
                ivf_nprobe=4,
            ),
        ),
        (
            "IVF-Flat (nprobe=10)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="ivf",
                ivf_nprobe=10,
            ),
        ),
        (
            "IVF-Flat (nprobe=25)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="ivf",
                ivf_nprobe=25,
            ),
        ),
        (
            "IVF-PQ (m=16, nb=6, np=10)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="ivfpq",
                pq_m=16,
                pq_nbits=6,
                ivf_nprobe=10,
            ),
        ),
        (
            "IVF-PQ (m=32, nb=8, np=16)",
            IndexConfig(
                embedding_backend=backend,
                embedding_model=model_name,
                index_type="ivfpq",
                pq_m=32,
                pq_nbits=8,
                ivf_nprobe=16,
            ),
        ),
    ]

    ground_truth_ids: list[set[int]] | None = None
    ground_truth_top5: list[set[int]] | None = None
    flat_size_bytes: int | None = None
    rows: list[dict] = []

    for label, cfg in variants:
        slug = (
            label.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace(",", "")
            .replace("=", "")
        )
        variant_dir = bench_root / slug
        v_manifest = rebuild_vector_index(base_index_dir, variant_dir, cfg)
        retriever = AttackRAGRetriever(variant_dir, embedder=embedder)

        # Warm-up pass
        for i in range(min(5, len(query_vecs))):
            retriever.search_dense_raw(query_vecs[i : i + 1], top_k)

        latencies_ms: list[float] = []
        retrieved_top10: list[set[int]] = []
        retrieved_top5: list[set[int]] = []

        for i in range(len(query_vecs)):
            qv = query_vecs[i : i + 1]
            t0 = time.perf_counter()
            _, ids = retriever.search_dense_raw(qv, top_k)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            valid = [int(x) for x in ids.tolist() if x >= 0]
            retrieved_top10.append(set(valid[:top_k]))
            retrieved_top5.append(set(valid[:5]))

        size_bytes = v_manifest["artifact_bytes"]["faiss_bytes"]
        if ground_truth_ids is None:
            ground_truth_ids = retrieved_top10
            ground_truth_top5 = retrieved_top5
            flat_size_bytes = size_bytes
            recall_at_10 = 1.0
            recall_at_5 = 1.0
        else:
            recall_at_10 = float(
                np.mean(
                    [
                        len(pred & gt) / max(1, len(gt))
                        for pred, gt in zip(retrieved_top10, ground_truth_ids)
                    ]
                )
            )
            recall_at_5 = float(
                np.mean(
                    [
                        len(pred & gt) / max(1, len(gt))
                        for pred, gt in zip(retrieved_top5, ground_truth_top5 or [])
                    ]
                )
            )

        rows.append(
            {
                "label": label,
                "index_type": cfg.index_type,
                "build_ms": v_manifest["timings_ms"]["faiss_build_ms"],
                "size_mb": round(size_bytes / (1024 * 1024), 3),
                "size_vs_flat": round(size_bytes / max(1, flat_size_bytes or size_bytes), 2),
                "mean_ms": round(float(np.mean(latencies_ms)), 4),
                "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
                "recall_at_5": round(recall_at_5, 4),
                "recall_at_10": round(recall_at_10, 4),
            }
        )

    table = Table(
        title=f"Experiment 1: FAISS Index Algorithms ({num_chunks} chunks, {len(query_vecs)} queries, dim={embeddings.shape[1]})"
    )
    table.add_column("Algorithm", style="cyan")
    table.add_column("Build (ms)", justify="right")
    table.add_column("Index Size (MB)", justify="right")
    table.add_column("vs Flat", justify="right")
    table.add_column("Mean (ms)", justify="right")
    table.add_column("P95 (ms)", justify="right")
    table.add_column("Recall@5", justify="right", style="green")
    table.add_column("Recall@10", justify="right", style="green")

    for r in rows:
        table.add_row(
            r["label"],
            f"{r['build_ms']:.1f}",
            f"{r['size_mb']:.2f}",
            f"{r['size_vs_flat']:.2f}x",
            f"{r['mean_ms']:.4f}",
            f"{r['p95_ms']:.4f}",
            f"{r['recall_at_5'] * 100:.1f}%",
            f"{r['recall_at_10'] * 100:.1f}%",
        )
    console.print(table)
    return rows


def run_retrieval_strategy_benchmark(
    index_dir: Path,
    embedder: TextEmbedder,
    reranker: CrossEncoder,
    *,
    top_k: int = 5,
    console: Console,
) -> dict:
    """Compare Dense, BM25, Hybrid (RRF), and Hybrid + Cross-Encoder on AttackRAG queries."""
    retriever = AttackRAGRetriever(
        index_dir,
        config=RetrieverConfig(candidate_k=30),
        embedder=embedder,
        reranker=reranker,
    )
    modes: list[RetrievalMode] = ["dense", "bm25", "hybrid", "hybrid_rerank"]
    in_scope = [q for q in EVAL_QUERIES if not q.is_trap]
    traps = [q for q in EVAL_QUERIES if q.is_trap]

    summary_rows: list[dict] = []
    per_query_details: list[dict] = []

    for mode in modes:
        hit1 = 0
        hit5 = 0
        mrr_sum = 0.0
        latencies: list[float] = []
        in_scope_top_scores: list[float] = []
        trap_top_scores: list[float] = []
        traps_flagged = 0

        for eq in in_scope:
            res = retriever.search(eq.query, top_k=top_k, mode=mode)
            latencies.append(res.latency_ms)
            in_scope_top_scores.append(res.top_score)

            first_hit_rank: int | None = None
            for rank, chunk in enumerate(res.chunks, start=1):
                if _chunk_matches(chunk.text, eq.expected_substrings):
                    first_hit_rank = rank
                    break

            if first_hit_rank == 1:
                hit1 += 1
            if first_hit_rank is not None:
                hit5 += 1
                mrr_sum += 1.0 / first_hit_rank

            per_query_details.append(
                {
                    "qid": eq.qid,
                    "category": eq.category,
                    "mode": mode,
                    "first_hit_rank": first_hit_rank,
                    "top_chunk_id": res.chunks[0].chunk_id if res.chunks else None,
                    "top_score": res.top_score,
                    "latency_ms": res.latency_ms,
                }
            )

        for tq in traps:
            res = retriever.search(tq.query, top_k=top_k, mode=mode)
            trap_top_scores.append(res.top_score)
            if res.low_confidence:
                traps_flagged += 1
            per_query_details.append(
                {
                    "qid": tq.qid,
                    "category": tq.category,
                    "mode": mode,
                    "first_hit_rank": None,
                    "top_chunk_id": res.chunks[0].chunk_id if res.chunks else None,
                    "top_score": res.top_score,
                    "low_confidence": res.low_confidence,
                    "latency_ms": res.latency_ms,
                }
            )

        n = len(in_scope)
        summary_rows.append(
            {
                "mode": mode,
                "hit_at_1": round(hit1 / n, 4),
                "hit_at_5": round(hit5 / n, 4),
                "mrr_at_5": round(mrr_sum / n, 4),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "in_scope_min_score": round(float(np.min(in_scope_top_scores)), 4),
                "in_scope_mean_score": round(float(np.mean(in_scope_top_scores)), 4),
                "trap_max_score": round(float(np.max(trap_top_scores)), 4),
                "traps_flagged": f"{traps_flagged}/{len(traps)}",
            }
        )

    table = Table(
        title=f"Experiment 2: Retrieval Techniques ({len(in_scope)} CTI Queries + {len(traps)} Trap Queries)"
    )
    table.add_column("Mode", style="cyan")
    table.add_column("Hit@1", justify="right", style="green")
    table.add_column("Hit@5", justify="right", style="green")
    table.add_column("MRR@5", justify="right", style="bold green")
    table.add_column("Avg Latency (ms)", justify="right")
    table.add_column("In-Scope Mean Score", justify="right")
    table.add_column("Trap Max Score", justify="right")
    table.add_column("Traps Flagged", justify="right", style="yellow")

    for r in summary_rows:
        table.add_row(
            r["mode"],
            f"{r['hit_at_1'] * 100:.1f}%",
            f"{r['hit_at_5'] * 100:.1f}%",
            f"{r['mrr_at_5']:.3f}",
            f"{r['avg_latency_ms']:.1f}",
            f"{r['in_scope_mean_score']:.3f}",
            f"{r['trap_max_score']:.3f}",
            r["traps_flagged"],
        )
    console.print(table)

    # Per-query comparison matrix for Hit rank across the 4 modes.
    q_table = Table(title="Per-Query First Hit Rank (1 = best, '-' = missed in top 5)")
    q_table.add_column("QID", style="cyan")
    q_table.add_column("Category")
    for m in modes:
        q_table.add_column(m, justify="center")

    lookup = {(d["qid"], d["mode"]): d for d in per_query_details}
    for eq in in_scope:
        ranks = []
        for m in modes:
            rank = lookup[(eq.qid, m)]["first_hit_rank"]
            ranks.append(str(rank) if rank is not None else "-")
        q_table.add_row(eq.qid, eq.category, *ranks)
    console.print(q_table)

    return {"summary": summary_rows, "details": per_query_details}


def _cache_matches(base_dir: Path, chunks: list[Chunk], backend: str, model: str) -> bool:
    if not all(
        (base_dir / name).is_file()
        for name in ("embeddings.npy", "index.faiss", "bm25.pkl", "manifest.json", "chunks.jsonl")
    ):
        return False
    try:
        manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
        return (
            manifest.get("embedding_backend") == backend
            and manifest.get("embedding_model") == model
            and manifest.get("index_type") == "hnsw"
            and load_chunks(base_dir / "chunks.jsonl") == chunks
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AttackRAG indexing & retrieval.")
    parser.add_argument("--chunks", type=Path, default=Path(DEFAULT_CHUNKS_PATH))
    parser.add_argument("--index-root", type=Path, default=Path("indexes/production_benchmark"))
    parser.add_argument(
        "--embedding-backend",
        choices=["ollama", "sentence-transformers"],
        default="ollama",
    )
    parser.add_argument("--embedding-model", type=str, default="nomic-embed-text")
    parser.add_argument("--ollama-url", type=str, default="http://localhost:11434")
    parser.add_argument(
        "--reranker-model",
        type=str,
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    parser.add_argument("--rebuild-embeddings", action="store_true")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("data/benchmark_production.json"),
        help="Report path (default: %(default)s). Choose a separate path for comparison runs.",
    )
    args = parser.parse_args()

    console = Console()
    device = select_device()
    console.print(
        f"[bold]Device:[/bold] {device} | "
        f"[bold]Embedding backend:[/bold] {args.embedding_backend}:{args.embedding_model}"
    )

    chunks = load_chunks(args.chunks)
    if not chunks:
        parser.error(f"{args.chunks} contains no chunks. Run python -m src.ingest first.")
    console.print(f"[bold]Loaded chunks:[/bold] {len(chunks)} from {args.chunks}")

    base_dir = args.index_root / "hnsw_default"
    embedder = create_embedder(
        args.embedding_backend,
        args.embedding_model,
        ollama_base_url=args.ollama_url,
        device=device,
    )

    if args.rebuild_embeddings or not _cache_matches(
        base_dir, chunks, args.embedding_backend, args.embedding_model
    ):
        console.print(
            f"Building base HNSW + BM25 index with "
            f"[cyan]{args.embedding_backend}:{args.embedding_model}[/cyan]..."
        )
        indexer = AttackRAGIndexer(
            IndexConfig(
                embedding_backend=args.embedding_backend,
                embedding_model=args.embedding_model,
                ollama_base_url=args.ollama_url,
                index_type="hnsw",
                device=device,
            ),
            embedder=embedder,
        )
        base_manifest = indexer.build_and_save(chunks, base_dir, save_embeddings=True)
        console.print(
            f"Embedded {base_manifest['num_chunks']} chunks in "
            f"{base_manifest['timings_ms']['embed_ms'] / 1000:.2f}s "
            f"(FAISS HNSW build: {base_manifest['timings_ms']['faiss_build_ms']:.1f}ms, "
            f"BM25 build: {base_manifest['timings_ms']['bm25_build_ms']:.1f}ms)"
        )
    else:
        base_manifest = json.loads((base_dir / "manifest.json").read_text(encoding="utf-8"))
        console.print(f"Reusing cached embeddings from [cyan]{base_dir}[/cyan]")

    index_results = run_index_algorithm_benchmark(
        base_dir,
        args.index_root / "bench",
        embedder,
        console=console,
    )

    console.print(f"\nLoading cross-encoder [cyan]{args.reranker_model}[/cyan]...")
    reranker = CrossEncoder(args.reranker_model, device=device)

    retrieval_results = run_retrieval_strategy_benchmark(
        base_dir,
        embedder,
        reranker,
        console=console,
    )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(
            {
                "device": device,
                "num_chunks": len(chunks),
                "chunks_path": str(args.chunks),
                "embedding_backend": args.embedding_backend,
                "embedding_model": args.embedding_model,
                "embedding_dim": base_manifest["embedding_dim"],
                "reranker_model": args.reranker_model,
                "experiment_1_index_algorithms": index_results,
                "experiment_2_retrieval_strategies": retrieval_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    console.print(f"\nSaved full benchmark results to [green]{args.output_json}[/green]")


if __name__ == "__main__":
    main()
