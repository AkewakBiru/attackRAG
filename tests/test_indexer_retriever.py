"""Fast deterministic unit tests for Module 2 (no live Ollama or HF downloads needed)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from src.embedder import OllamaEmbedder, format_passage, format_query
from src.indexer import AttackRAGIndexer, IndexConfig, rebuild_vector_index
from src.ingest import ingest_directory
from src.models import Chunk, load_chunks, save_chunks_json, save_chunks_jsonl
from src.retriever import AttackRAGRetriever, RetrieverConfig, reciprocal_rank_fusion
from src.tokenizer import tokenize_cti


class _FakeEmbedder:
    """Deterministic bag-of-hash embedder stub implementing TextEmbedder."""

    backend: str = "ollama"
    model_name: str = "nomic-embed-text"

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize_cti(text):
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "little") % self.dim
                vecs[row, bucket] += 1.0
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return np.ascontiguousarray(vecs / np.maximum(norms, 1e-12), dtype=np.float32)

    def embed_passages(self, texts: list[str], *, show_progress: bool = True) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, query: str) -> np.ndarray:
        return self._encode([query])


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

    assert loaded_json == loaded_jsonl == chunks


def test_production_ingest_to_index_and_search(tmp_path: Path) -> None:
    from scripts.benchmark_retrieval import _cache_matches

    data = tmp_path / "data"
    category = data / "06_ddos_botnets"
    category.mkdir(parents=True)
    (category / "response.md").write_text(
        "# Network availability\n\n## Response\n\nContact the upstream provider during a traffic flood.",
        encoding="utf-8",
    )
    (category / "checklist.yaml").write_text("- Review alerts\n- Notify provider\n", encoding="utf-8")
    (category / "sample.py").write_text("print('report ready')\n", encoding="utf-8")
    (category / "benchmark_old.json").write_text('{"ignored": true}', encoding="utf-8")
    out = data / "processed_chunks.json"
    out.write_text('{"previous_output": true}', encoding="utf-8")

    result = ingest_directory(data, out, chunk_size=800, overlap=80)
    assert not result.errors
    assert result.count == 4
    chunks = load_chunks(out)
    assert len(chunks) == result.count
    assert {chunk.metadata["source_file"] for chunk in chunks} == {"response.md", "checklist.yaml", "sample.py"}
    assert [c.text for c in chunks if c.metadata["format"] == "code"] == ["print('report ready')"]
    assert all(c.metadata["attack_category"] == category.name for c in chunks)

    embedder = _FakeEmbedder()
    index = tmp_path / "index"
    AttackRAGIndexer(IndexConfig(), embedder=embedder).build_and_save(chunks, index, show_progress=False)
    assert _cache_matches(index, chunks, "ollama", "nomic-embed-text")
    assert not _cache_matches(index, list(reversed(chunks)), "ollama", "nomic-embed-text")
    assert not _cache_matches(index, chunks, "ollama", "another-model")
    retriever = AttackRAGRetriever(index, embedder=embedder)
    search = retriever.search(
        "upstream provider traffic flood",
        mode="hybrid",
        filters={"format": "md", "attack_category": category.name},
    )
    assert search.chunks[0].metadata["source_file"] == "response.md"
    assert search.chunks[0].metadata["section_header"] == "Response"


def test_empty_ingestion_preserves_last_output(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    (data / "broken.json").write_text("{", encoding="utf-8")
    (data / "blank.md").touch()
    out = tmp_path / "processed_chunks.json"
    out.write_text("existing output", encoding="utf-8")

    result = ingest_directory(data, out, chunk_size=800, overlap=80)
    assert result.count == 0
    assert "broken.json" in result.errors[0]
    assert result.empty_files == (str(data / "blank.md"),)
    assert out.read_text(encoding="utf-8") == "existing output"


def test_ingestion_keeps_repeated_source_ids_distinct(tmp_path: Path) -> None:
    data = tmp_path / "data"
    for folder in ("first", "second"):
        category = data / folder
        category.mkdir(parents=True)
        (category / "guide.md").write_text("# Response\n\nContact the service provider.", encoding="utf-8")
    out = tmp_path / "chunks.jsonl"

    ingest_directory(data, out, chunk_size=800, overlap=80)
    first = load_chunks(out)
    assert len({chunk.chunk_id for chunk in first}) == 2
    assert {chunk.metadata["attack_category"] for chunk in first} == {"first", "second"}
    ingest_directory(data, out, chunk_size=800, overlap=80)
    assert load_chunks(out) == first


def test_ollama_embedder_prefixes_batches_and_normalizes() -> None:
    assert format_passage("CVE-2026-109618", "nomic-embed-text") == "search_document: CVE-2026-109618"
    assert format_query("PHP2Shell", "nomic-embed-text") == "search_query: PHP2Shell"
    assert format_query("PHP2Shell", "BAAI/bge-base-en-v1.5").startswith(
        "Represent this sentence for searching relevant passages:"
    )

    seen_payloads: list[dict] = []

    class _FakeHTTPResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=120.0):
        body = json.loads(req.data.decode("utf-8"))
        seen_payloads.append(body)
        embs = [[3.0, 4.0] for _ in body["input"]]
        return _FakeHTTPResp(json.dumps({"embeddings": embs}).encode("utf-8"))

    embedder = OllamaEmbedder(model_name="nomic-embed-text", batch_size=2)
    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        vecs = embedder.embed_passages(["doc 1", "doc 2", "doc 3"], show_progress=False)
        qvec = embedder.embed_query("find doc 1")

    assert len(seen_payloads) == 3  # 2 passage batches + 1 query call
    assert seen_payloads[0]["input"] == ["search_document: doc 1", "search_document: doc 2"]
    assert seen_payloads[2]["input"] == ["search_query: find doc 1"]
    assert vecs.shape == (3, 2)
    assert qvec.shape == (1, 2)
    # (3, 4) L2-normalized -> (0.6, 0.8)
    assert np.allclose(vecs[0], [0.6, 0.8], atol=1e-5)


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
    embedder = _FakeEmbedder(dim=64)
    embeddings = embedder.embed_passages([c.text for c in chunks], show_progress=False)

    cfg = IndexConfig(
        embedding_backend="ollama",
        embedding_model="nomic-embed-text",
        index_type=index_type,  # type: ignore[arg-type]
        pq_m=8,
        pq_nbits=4,
    )
    indexer = AttackRAGIndexer(cfg, embedder=embedder)
    index_dir = tmp_path / index_type
    manifest = indexer.build_and_save(chunks, index_dir, cached_embeddings=embeddings)
    assert manifest["num_chunks"] == 80
    assert manifest["index_type"] == index_type
    assert manifest["embedding_backend"] == "ollama"
    assert "token_stats" in manifest

    retriever = AttackRAGRetriever(
        index_dir,
        config=RetrieverConfig(rerank_threshold=0.0),
        embedder=embedder,
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    for mode in ("dense", "bm25", "hybrid", "hybrid_rerank"):
        res = retriever.search("PHP2Shell CVE-2026-109618", top_k=3, mode=mode)  # type: ignore[arg-type]
        assert len(res.chunks) >= 1
        assert res.chunks[0].chunk_id == "CISA_SIGMA_0_a1b2c3d4"


def test_member1_metadata_filtering_and_trap_flag(tmp_path: Path) -> None:
    chunks = _sample_chunks(40)
    embedder = _FakeEmbedder(dim=32)
    embeddings = embedder.embed_passages([c.text for c in chunks], show_progress=False)

    indexer = AttackRAGIndexer(
        IndexConfig(embedding_backend="ollama", embedding_model="nomic-embed-text", index_type="hnsw"),
        embedder=embedder,
    )
    index_dir = tmp_path / "idx"
    indexer.build_and_save(chunks, index_dir, cached_embeddings=embeddings)

    retriever = AttackRAGRetriever(
        index_dir,
        config=RetrieverConfig(rerank_threshold=0.0),
        embedder=embedder,
        reranker=_FakeReranker(),  # type: ignore[arg-type]
    )

    by_format = retriever.search(
        "CareCloud breach",
        top_k=5,
        mode="hybrid",
        filters={"format": "html", "attack_category": "07_cloud_identity"},
    )
    assert by_format.retrieved_chunk_ids == ["carecloud_0_d4e5f6a7"]

    by_cve = retriever.search(
        "GeoServer XML injection",
        top_k=5,
        mode="hybrid",
        filters={"cve": "CVE-2026-120705"},
    )
    assert by_cve.retrieved_chunk_ids == ["nvd_geoserver_0_c3d4e5f6"]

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
    embedder = _FakeEmbedder(dim=32)
    embeddings = embedder.embed_passages([c.text for c in chunks], show_progress=False)

    flat_dir = tmp_path / "flat"
    AttackRAGIndexer(
        IndexConfig(embedding_backend="ollama", embedding_model="nomic-embed-text", index_type="flat"),
        embedder=embedder,
    ).build_and_save(chunks, flat_dir, cached_embeddings=embeddings)

    hnsw_dir = tmp_path / "hnsw"
    manifest = rebuild_vector_index(
        flat_dir,
        hnsw_dir,
        IndexConfig(embedding_backend="ollama", embedding_model="nomic-embed-text", index_type="hnsw", hnsw_m=16),
    )
    assert manifest["index_type"] == "hnsw"
    assert manifest["embedding_backend"] == "ollama"
    assert (hnsw_dir / "index.faiss").exists()
    assert (hnsw_dir / "bm25.pkl").exists()
