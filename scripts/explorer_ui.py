"""Optional Streamlit Explorer for AttackRAG Module 2.

Provides a local browser UI for:
1. Searching indexes across Dense, BM25, Hybrid (RRF), and Hybrid + Cross-Encoder modes
   with metadata filters, per-stage scores, and trap low-confidence indicators.
2. Processing raw corpus files under `data/` into chunks and building FAISS + BM25 indexes.
3. Inspecting saved FAISS algorithm and embedding model benchmarks.

Launch from `attackRAG/`:
    PYTHONPATH=. uv run streamlit run scripts/explorer_ui.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

# Import src first so macOS OpenMP guards activate before torch/faiss load.
import src  # noqa: F401
import streamlit as st

from src.indexer import AttackRAGIndexer, IndexConfig
from src.ingest import (
    DEFAULT_CHUNKS_PATH,
    DEFAULT_CHUNKS_REQUESTED,
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_OVERLAP_RATIO,
    calculate_chunk_size,
    ingest_directory,
)
from src.models import load_chunks
from src.retriever import AttackRAGRetriever, RetrievalMode, RetrieverConfig

st.set_page_config(
    page_title="AttackRAG — Module 2 Explorer",
    layout="wide",
)


def _discover_indexes(root: Path = Path("indexes")) -> list[Path]:
    """Find every directory under `indexes/` containing a valid manifest.json."""
    if not root.exists():
        return []
    found = sorted(p.parent for p in root.rglob("manifest.json"))
    # Prefer top-level default indexes over bench sub-variants at the top of the list.
    primary = [p for p in found if "bench" not in p.parts]
    secondary = [p for p in found if "bench" in p.parts]
    return primary + secondary


def _discover_chunk_files(recent_output: str | None = None) -> list[Path]:
    candidates = [Path(DEFAULT_CHUNKS_PATH)]
    if recent_output:
        candidates.insert(0, Path(recent_output))
    return [p for p in dict.fromkeys(candidates) if p.is_file()]


@st.cache_resource(show_spinner="Loading FAISS + BM25 index and models...")
def _load_retriever(
    index_dir: str,
    reranker_model: str,
    rerank_threshold: float,
    candidate_k: int,
) -> AttackRAGRetriever:
    return AttackRAGRetriever(
        Path(index_dir),
        config=RetrieverConfig(
            reranker_model=reranker_model,
            rerank_threshold=rerank_threshold,
            candidate_k=candidate_k,
        ),
    )


def _render_result_cards(result) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latency", f"{result.latency_ms:.1f} ms")
    c2.metric("Top Score", f"{result.top_score:.4f}" if result.chunks else "N/A")
    c3.metric("Returned", f"{len(result.chunks)} chunks")
    if result.low_confidence:
        c4.error("Low Confidence (Trap Signal)")
    else:
        c4.success("Grounded (High Confidence)")

    if not result.chunks:
        st.warning("No matching chunks found for this query and filter combination.")
        return

    st.caption(
        "Retrieved chunk IDs (for Member 4 benchmark log): "
        + ", ".join(f"`{cid}`" for cid in result.retrieved_chunk_ids)
    )

    for rank, chunk in enumerate(result.chunks, start=1):
        meta = chunk.metadata
        src_file = meta.get("source_file", "unknown")
        fmt = meta.get("format", meta.get("source_format", "?"))
        cat = meta.get("attack_category", meta.get("category", "general"))

        header = (
            f"#{rank} | `{chunk.chunk_id}` | {fmt.upper()} | {src_file} "
            f"| category: {cat} | score: **{chunk.final_score:.4f}**"
        )
        with st.expander(header, expanded=(rank <= 2)):
            score_parts = []
            if chunk.dense_score is not None:
                score_parts.append(f"Dense: `{chunk.dense_score:.4f}`")
            if chunk.bm25_score is not None:
                score_parts.append(f"BM25: `{chunk.bm25_score:.2f}`")
            if chunk.rrf_score is not None:
                score_parts.append(f"RRF: `{chunk.rrf_score:.4f}`")
            if chunk.rerank_score is not None:
                score_parts.append(f"Cross-Encoder: `{chunk.rerank_score:.4f}`")
            if score_parts:
                st.markdown(" &nbsp;|&nbsp; ".join(score_parts))
            st.write(chunk.text)
            with st.popover("Raw Metadata"):
                st.json(meta)


def _tab_search() -> None:
    st.subheader("Interactive Hybrid Retrieval Explorer")

    indexes = _discover_indexes()
    if not indexes:
        st.warning(
            "No built indexes found under `indexes/`. Open the **Process Chunks & Build Index** "
            "tab first to create one."
        )
        return

    with st.sidebar:
        st.header("Retrieval Controls")
        index_labels = [str(p) for p in indexes]
        selected_idx = st.selectbox("Index directory", index_labels, index=0)

        manifest = json.loads((Path(selected_idx) / "manifest.json").read_text(encoding="utf-8"))
        st.caption(
            f"Backend: `{manifest.get('embedding_backend', 'sentence-transformers')}`  \n"
            f"Model: `{manifest['embedding_model']}`  \n"
            f"Index: `{manifest['index_type']}` | Chunks: `{manifest['num_chunks']}` | "
            f"Dim: `{manifest['embedding_dim']}`"
        )

        mode: RetrievalMode = st.selectbox(
            "Retrieval mode",
            ["hybrid_rerank", "hybrid", "dense", "bm25"],
            index=0,
        )
        compare_all = st.checkbox("Compare all 4 modes side by side", value=False)
        top_k = st.slider("Top-K results", min_value=1, max_value=15, value=5)
        candidate_k = st.slider("RRF candidate pool (candidate_k)", min_value=10, max_value=60, value=30)
        rerank_threshold = st.number_input(
            "Trap confidence threshold (cross-encoder)",
            value=1.5,
            step=0.25,
            format="%.2f",
        )
        reranker_model = st.text_input(
            "Cross-encoder model",
            value="cross-encoder/ms-marco-MiniLM-L-6-v2",
        )

        st.divider()
        st.subheader("Metadata Filters (optional)")
        fmt_filter = st.selectbox(
            "Source format",
            ["(all)", "pdf", "json", "nvd_cve", "stix2.1", "cisa_kev", "misp", "yaml", "html", "markdown", "code"],
            index=0,
        )
        cat_filter = st.selectbox(
            "Attack category",
            [
                "(all)",
                "general",
                "01_edge_zeroday",
                "02_ransomware",
                "03_phishing_bec",
                "04_supply_chain",
                "05_credential_theft",
                "06_ddos_botnets",
                "07_cloud_identity",
                "08_web_api",
                "09_insider_fraud",
                "10_ai_llm_attacks",
            ],
            index=0,
        )
        cve_filter = st.text_input("Exact CVE ID (e.g. CVE-2026-109618)", value="").strip()

    preset_queries = [
        "",
        "Which Sigma rule detects PHP2Shell CVE-2026-109618 and CVE-2026-109619 exploitation?",
        "How did TeamPCP UNC6780 compromise Cisco source code through Trivy?",
        "Which North Korean threat actor used sfrclak[.]com in the axios npm supply chain attack?",
        "How many individuals were impacted by the CareCloud March 2026 cloud account breach?",
        "What was the CVSS score of CVE-2026-999999 in the NASA Martian Rover thruster firmware?",
    ]
    picked = st.selectbox("Sample queries (including an out-of-scope trap)", preset_queries)
    query = st.text_input(
        "Ask a threat intelligence question",
        value=picked,
        placeholder="e.g. What vulnerability is CVE-2026-61500 in Rejetto HTTP File Server?",
    )

    filters = {
        "format": None if fmt_filter == "(all)" else fmt_filter,
        "attack_category": None if cat_filter == "(all)" else cat_filter,
        "cve": cve_filter or None,
    }
    active_filters = {k: v for k, v in filters.items() if v is not None} or None

    if st.button("Search", type="primary") and query.strip():
        try:
            retriever = _load_retriever(
                selected_idx,
                reranker_model,
                float(rerank_threshold),
                int(candidate_k),
            )
            if compare_all:
                modes: list[RetrievalMode] = ["dense", "bm25", "hybrid", "hybrid_rerank"]
                tabs = st.tabs(modes)
                for tab, m in zip(tabs, modes):
                    with tab:
                        res = retriever.search(
                            query.strip(),
                            top_k=top_k,
                            mode=m,
                            filters=active_filters,
                        )
                        _render_result_cards(res)
            else:
                res = retriever.search(
                    query.strip(),
                    top_k=top_k,
                    mode=mode,
                    filters=active_filters,
                )
                _render_result_cards(res)
        except Exception as exc:
            st.error(f"Retrieval error: {exc}")


def _tab_chunks_and_index() -> None:
    st.subheader("Process Corpus Chunks & Build FAISS + BM25 Index")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 1. Process raw files into chunks")
        st.caption(
            "Uses the same ingester as the CLI for PDF, HTML, Markdown, JSON, YAML, and source files."
        )
        data_dir = st.text_input("Corpus directory", value="data")
        chunk_out = st.text_input("Output chunk file (JSONL)", value=DEFAULT_CHUNKS_PATH)
        c_size, c_overlap = st.columns(2)
        default_size = calculate_chunk_size(DEFAULT_CONTEXT_WINDOW, DEFAULT_CHUNKS_REQUESTED)
        chunk_size = c_size.number_input("Target chunk size (characters)", min_value=1, value=default_size)
        overlap = c_overlap.number_input("Overlap (characters)", min_value=0, value=int(default_size * DEFAULT_OVERLAP_RATIO))
        include_pdfs = st.checkbox("Include PDF reports", value=True)

        if st.button("Build Chunks from data/"):
            with st.spinner(f"Parsing and chunking files under {data_dir}..."):
                try:
                    result = ingest_directory(
                        data_dir,
                        chunk_out,
                        chunk_size=int(chunk_size),
                        overlap=int(overlap),
                        include_pdfs=include_pdfs,
                    )
                    if result.count:
                        st.session_state["latest_chunk_output"] = chunk_out
                        st.session_state["index_input_chunks"] = chunk_out
                        st.success(f"Saved {result.count} chunks to `{chunk_out}`.")
                    else:
                        st.warning("No chunks produced. The existing output was not changed.")
                    if result.errors:
                        st.warning(f"{len(result.errors)} files could not be parsed.")
                        with st.expander("Ingestion errors"):
                            for error in result.errors:
                                st.text(error)
                    if result.empty_files:
                        st.warning(f"{len(result.empty_files)} files produced no chunks.")
                        with st.expander("Files with no chunks"):
                            for path in result.empty_files:
                                st.text(path)
                except Exception as exc:
                    st.error(f"Chunking failed: {exc}")

        chunk_files = _discover_chunk_files(st.session_state.get("latest_chunk_output"))
        if chunk_files:
            st.markdown("#### Current chunk inventory")
            inspect_file = st.selectbox("Inspect chunk file", [str(p) for p in chunk_files])
            try:
                loaded = load_chunks(inspect_file)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                st.error(f"Cannot read `{inspect_file}`: {exc}")
                loaded = []
            st.write(f"Total chunks in `{inspect_file}`: **{len(loaded)}**")
            if loaded:
                fmt_counts = Counter(
                    c.metadata.get("format", c.metadata.get("source_format", "unknown"))
                    for c in loaded
                )
                cat_counts = Counter(
                    c.metadata.get("attack_category", c.metadata.get("category", "general"))
                    for c in loaded
                )
                st.bar_chart(dict(sorted(cat_counts.items())))
                st.caption("Formats: " + ", ".join(f"`{k}`: {v}" for k, v in sorted(fmt_counts.items())))

    with col_right:
        st.markdown("### 2. Build FAISS + BM25 index")
        if "index_input_chunks" not in st.session_state:
            st.session_state["index_input_chunks"] = DEFAULT_CHUNKS_PATH
        chunks_in = st.text_input("Input chunks (.json or .jsonl)", key="index_input_chunks")

        backend = st.selectbox("Embedding backend", ["ollama", "sentence-transformers"], index=0)
        default_model = "nomic-embed-text" if backend == "ollama" else "BAAI/bge-small-en-v1.5"
        embed_model = st.text_input("Embedding model", value=default_model)
        ollama_url = st.text_input("Ollama URL", value="http://localhost:11434")

        index_type = st.selectbox("FAISS index type", ["hnsw", "flat", "ivf", "ivfpq"], index=0)
        metric = st.selectbox("Similarity metric", ["ip", "l2"], index=0)
        target_dir = st.text_input(
            "Output index directory",
            value=f"indexes/{backend}_{index_type}",
        )

        if st.button("Build Index", type="primary"):
            with st.spinner(f"Embedding chunks with {backend}:{embed_model} and building {index_type}..."):
                try:
                    chunks = load_chunks(chunks_in)
                    if not chunks:
                        st.error(f"`{chunks_in}` has 0 chunks.")
                    else:
                        cfg = IndexConfig(
                            embedding_backend=backend,  # type: ignore[arg-type]
                            embedding_model=embed_model,
                            ollama_base_url=ollama_url,
                            index_type=index_type,  # type: ignore[arg-type]
                            metric=metric,  # type: ignore[arg-type]
                        )
                        indexer = AttackRAGIndexer(cfg)
                        manifest = indexer.build_and_save(
                            chunks,
                            Path(target_dir),
                            show_progress=False,
                        )
                        _load_retriever.clear()
                        st.success(
                            f"Built `{index_type}` index with {manifest['num_chunks']} chunks "
                            f"(dim={manifest['embedding_dim']}) -> `{target_dir}`"
                        )
                        st.json(manifest["timings_ms"])
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")


def _tab_benchmarks() -> None:
    st.subheader("Saved Module 2 Benchmarks")
    bench_files = sorted(
        Path("data").glob("benchmark_*.json"),
        key=lambda path: (path.name != "benchmark_production.json", path.name),
    )
    if not bench_files:
        st.info(
            "No benchmark reports found in `data/`. Run "
            "`uv run python -m scripts.benchmark_retrieval` to benchmark Ollama Nomic."
        )
        return

    selected = st.selectbox("Select benchmark report", [str(p) for p in bench_files])
    report = json.loads(Path(selected).read_text(encoding="utf-8"))

    st.caption(
        f"Backend: `{report.get('embedding_backend', 'sentence-transformers')}` | "
        f"Model: `{report['embedding_model']}` | Re-ranker: `{report['reranker_model']}` | "
        f"Chunks: `{report['num_chunks']}`"
    )
    if "chunks_path" in report and "embedding_dim" in report:
        st.caption(
            f"Chunk file: `{report['chunks_path']}` | Embedding dimensions: `{report['embedding_dim']}`"
        )

    st.markdown("### Experiment 1: FAISS Index Algorithms (vs. Exact Flat)")
    exp1 = report["experiment_1_index_algorithms"]
    st.dataframe(exp1, width="stretch")

    st.markdown("### Experiment 2: Retrieval Techniques (15 CTI + 3 Trap Queries)")
    exp2 = report["experiment_2_retrieval_strategies"]["summary"]
    st.dataframe(exp2, width="stretch")


def main() -> None:
    st.title("AttackRAG — Module 2 Indexing & Retrieval Explorer")
    tab1, tab2, tab3 = st.tabs(
        ["Search & Inspect", "Process Chunks & Build Index", "Benchmarks"]
    )
    with tab1:
        _tab_search()
    with tab2:
        _tab_chunks_and_index()
    with tab3:
        _tab_benchmarks()


if __name__ == "__main__":
    main()
