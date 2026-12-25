"""Fast deterministic unit tests for Module 2 (no HuggingFace downloads needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.indexer import AttackRAGIndexer, IndexConfig, rebuild_vector_index
from src.models import Chunk, load_chunks, save_chunks_json, save_chunks_jsonl
from src.retriever import AttackRAGRetriever, RetrieverConfig, reciprocal_rank_fusion
from src.tokenizer import tokenize_cti


class _FakeEmbedModel:
    """Deterministic bag-of-hash embedding stub for offline unit testing."""

    def __init__(self, dim: int = 32) -> None:
        self.dim = dim

    def encode(
        self,
        texts: list[str],
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize_cti(text):
                bucket = hash(tok) % self.dim
                vecs[row, bucket] += 1.0
        if normalize_embeddings:
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-12)
        return vecs


class _FakeReranker:
    """Scores chunks higher when query tokens appear verbatim."""

    def predict(
        self,
        pairs: list[tuple[str, str]],
        show_progress_bar: bool = False,
    ) -> list[float]:
        scores: list[float] = []
        for query, doc in pairs:
            q_toks = set(tokenize_cti(query))
            d_toks = set(tokenize_cti(doc))
            overlap = len(q_toks & d_toks)
            scores.append(float(overlap) - 1.5)
        return scores


def _sample_chunks(count: int = 80) -> list[Chunk]:
    """Mix of Member 1's canonical metadata keys and legacy aliases."""
    base = [
        Chunk(
            chunk_id="CISA_SIGMA_0_a1b2c3d4",
            text="Sigma rule detecting PHP2Shell CVE-2026-109618 and CVE-2026-109619 RCE.",
            metadata={
                "source_file": "php2shell.yaml",
                "format": "yaml",
                "attack_category": "01_edge_zeroday",
                "tags": "cve.2026.109618, cve.2026.109619",
                "cves": ["CVE-2026-109618"],
            },
        ),
        Chunk(
            chunk_id="axios_npm_0_b2c3d4e5",
            text="Sapphire Sleet published malicious axios npm packages connecting to sfrclak[.]com.",
            metadata={
                "source_file": "recent-breaches.yaml",
                "format": "yaml",
                "attack_category": "04_supply_chain",
                "tactic": "initial-access, execution",
            },
        ),
        Chunk(
            chunk_id="nvd_geoserver_0_c3d4e5f6",
            text="OSGeo GeoServer CVE-2026-120705 XML injection vulnerability CWE-918.",
            metadata={
                "source_file": "kev.json",
                "format": "nvd_json",
                "cve_id": "CVE-2026-120705",
                "cvss": "9.8",
                "attack_category": "08_web_api",
            },
        ),
        Chunk(
            chunk_id="carecloud_0_d4e5f6a7",
            text="CareCloud March 2026 cloud breach impacted 3,756,469 healthcare patients.",
            metadata={
                "source_file": "carecloud-incident-analysis.html",
                "format": "html",
                "section_header": "Executive Overview",
                "attack_category": "07_cloud_identity",
            },
        ),
    ]
    for i in range(len(base), count):
        base.append(
            Chunk(
                chunk_id=f"filler_{i:03d}_00000000",
                text=f"Generic security log record number {i} covering routine network telemetry.",
                metadata={
                    "source_file": "report.pdf",
                    "format": "pdf",
                    "page": i,
                    "attack_category": "general",
                },
            )
        )
    return base


def test_load_chunks_reads_member1_json_and_jsonl(tmp_path: Path) -> None:
    chunks = _sample_chunks(4)
    json_path = tmp_path / "processed_chunks.json"
    jsonl_path = tmp_path / "dev_chunks.jsonl"

    save_chunks_json(chunks, json_path)
    save_chunks_jsonl(chunks, jsonl_path)

    loaded_json = load_chunks(json_path)
    loaded_jsonl = load_chunks(jsonl_path)

    assert [c.chunk_id for c in loaded_json] == [c.chunk_id for c in chunks]
    assert [c.chunk_id for c in loaded_jsonl] == [c.chunk_id for c in chunks]


def test_cti_tokenizer_preserves_identifiers() -> None:
    tokens = tokenize_cti(
        "Detect CVE-2026-109618, CWE-918, T1059.001, UNC6780, and C2 sfrclak[.]com"
    )
    assert "cve-2026-109618" in tokens
    assert "cwe-918" in tokens
    assert "t1059.001" in tokens
    assert "unc6780" in tokens
    assert "sfrclak[.]com" in tokens
    assert "sfrclak.com" in tokens


def test_rrf_fusion_boosts_consensus_docs() -> None:
    fused = reciprocal_rank_fusion([([10, 20, 30], 1.0), ([20, 40, 10], 1.0)], rrf_k=60)
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {10, 20}


@pytest.mark.parametrize("index_type", ["flat", "hnsw", "ivf", "ivfpq"])
def test_all_faiss_index_types_build_and_search(tmp_path: Path, index_type: str) -> None:
    chunks = _sample_chunks(80)
    embedder = _FakeEmbedModel(dim=32)
    embeddings = embedder.encode([c.text for c in chunks])

    cfg = IndexConfig(
        embedding_model="fake-model",
        index_type=index_type,  # type: ignore[arg-type]
        pq_m=8,
        pq_nbits=4,
    )
    indexer = AttackRAGIndexer(cfg)
    index_dir = tmp_path / index_type
    manifest = indexer.build_and_save(chunks, index_dir, cached_embeddings=embeddings)
    assert manifest["num_chunks"] == 80
    assert manifest["index_type"] == index_type
    assert "token_stats" in manifest

    retriever = AttackRAGRetriever(
        index_dir,
        config=RetrieverConfig(rerank_threshold=0.0),
        embed_model=embedder,  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        res = retriever.search("PHP2Shell CVE-2026-109618", top_k=3, mode=mode)  # type: ignore[arg-type]
        assert len(res.chunks) >= 1
        assert res.chunks[0].chunk_id == "CISA_SIGMA_0_a1b2c3d4"


def test_member1_metadata_filtering_and_trap_flag(tmp_path: Path) -> None:
    chunks = _sample_chunks(40)
    embedder = _FakeEmbedModel(dim=32)
    embeddings = embedder.encode([c.text for c in chunks])

    indexer = AttackRAGIndexer(IndexConfig(embedding_model="fake", index_type="hnsw"))
    index_dir = tmp_path / "idx"
    indexer.build_and_save(chunks, index_dir, cached_embeddings=embeddings)

    retriever = AttackRAGRetriever(
        index_dir,
        config=RetrieverConfig(rerank_threshold=0.0),
        embed_model=embedder,  # type: ignore[arg-type]
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    # Filter using Member 1's canonical metadata keys
    by_format = retriever.search(
        "CareCloud breach",
        top_k=5,
        mode="hybrid",
        filters={"format": "html", "attack_category": "07_cloud_identity"},
    )
    assert by_format.retrieved_chunk_ids == ["carecloud_0_d4e5f6a7"]

    # Filter by single-string cve_id from Member 1's NVD/KEV schema
    by_cve = retriever.search(
        "GeoServer XML injection",
        top_k=5,
        mode="hybrid",
        filters={"cve": "CVE-2026-120705"},
    )
    assert by_cve.retrieved_chunk_ids == ["nvd_geoserver_0_c3d4e5f6"]

    # Filter by comma-separated tactic string
    by_tactic = retriever.search(
        "axios npm supply chain",
        top_k=5,
        mode="hybrid",
        filters={"tactic": "execution"},
    )
    assert by_tactic.retrieved_chunk_ids == ["axios_npm_0_b2c3d4e5"]

    trap = retriever.search(
        "Martian lunar rover quantum flux capacitor",
        top_k=3,
        mode="hybrid_rerank",
    )
    assert trap.low_confidence is True


def test_rebuild_vector_index_reuses_embeddings(tmp_path: Path) -> None:
    chunks = _sample_chunks(40)
    embedder = _FakeEmbedModel(dim=32)
    embeddings = embedder.encode([c.text for c in chunks])

    flat_dir = tmp_path / "flat"
    AttackRAGIndexer(IndexConfig(embedding_model="fake", index_type="flat")).build_and_save(
        chunks, flat_dir, cached_embeddings=embeddings
    )

    hnsw_dir = tmp_path / "hnsw"
    manifest = rebuild_vector_index(
        flat_dir,
        hnsw_dir,
        IndexConfig(embedding_model="fake", index_type="hnsw", hnsw_m=16),
    )
    assert manifest["index_type"] == "hnsw"
    assert (hnsw_dir / "index.faiss").exists()
    assert (hnsw_dir / "bm25.pkl").exists()
