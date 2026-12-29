# AttackRAG

Modular Cyber Threat Intelligence (CTI) Retrieval-Augmented Generation system for **DSE501 (Fall 2026)**.

Grounded in 55 real 2025/2026 threat intelligence files across 4 formats (PDF, JSON, YAML, HTML) organized by attack category under `data/` (see `legend.yaml`).

---

## Project layout

```text
attackRAG/
├── data/                         # 55 corpus files grouped by the 10 attack vectors (see legend.yaml)
│   ├── 01_edge_zeroday/ ... 10_ai_llm_attacks/
│   └── *.pdf, recent-breaches.yaml  # Broad multi-category reports (tagged "general")
├── src/
│   ├── ingest.py                 # Member 1: multi-format parsing & chunking -> res/processed_chunks.json
│   ├── models.py                 # Shared Chunk, RetrievedChunk, and SearchResult dataclasses
│   ├── embedder.py               # Member 2: Ollama (nomic-embed-text) + SentenceTransformers backends
│   ├── tokenizer.py              # Member 2: CTI-aware BM25 tokenizer (CVEs, CWEs, MITRE T-IDs, IOCs)
│   ├── indexer.py                # Member 2: FAISS (Flat, HNSW, IVF, IVF-PQ) + BM25Okapi persistence
│   └── retriever.py              # Member 2: Dense, BM25, Hybrid RRF, and Cross-Encoder re-ranking
├── scripts/
│   └── benchmark_retrieval.py    # FAISS algorithm + embedding model + retrieval strategy benchmarks
├── tests/
│   └── test_indexer_retriever.py # Fast offline unit tests for Module 2
├── docs/
│   └── module2_benchmarks.md     # Empirical comparison: Ollama nomic vs BGE-small & FAISS indexes
├── legend.yaml                   # Directory legend for the 10 core attack vectors
├── pyproject.toml                # uv / Python 3.12 project config
└── requirements.txt              # Pip-compatible dependency list
```

---

## Setup

### 1. Python environment (Python 3.11 or 3.12)

Using `uv` (recommended):

```bash
cd attackRAG
uv sync --python 3.12
```

Or with standard `venv` + `pip`:

```bash
cd attackRAG
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Local Ollama (default embedding backend)

Install Ollama from [ollama.com](https://ollama.com) or via Homebrew, start the local daemon, and pull the default embedding model (`nomic-embed-text`, 274 MB, 768 dims, 8,192-token context window):

```bash
brew install ollama
ollama serve                 # leave running in a separate terminal
ollama pull nomic-embed-text
```

If you prefer not to run Ollama, every indexing command accepts `--embedding-backend sentence-transformers --embedding-model BAAI/bge-small-en-v1.5`.

---

## How to run the pipeline right now

Run the commands below from `attackRAG/`. If you've activated `.venv`, you can omit `uv run`.

### Step 1: Process raw files into chunks

Run the production ingester from the CLI or the Streamlit explorer:

```bash
uv run python -m src.ingest
uv run python -m src.ingest --help
```

The default output is `res/processed_chunks.json`. It contains one JSON record per line despite the extension. Use `--output` for another path. The indexer also accepts older JSON arrays and previously generated chunk files.

PDF ingestion uses RapidOCR on pages that need it. Text-based PDFs can produce chunks without OCR, but scanned PDFs may produce none. If you see `RapidOCR is missing`, run `uv sync --locked`, then rerun ingestion and rebuild any index that should include the recovered text. Scanned reports can take longer. Use `--skip-pdfs` if you only need the other formats.

### Step 2: Build the FAISS + BM25 index

With **Ollama (`nomic-embed-text`, default)**:

```bash
uv run python -m src.indexer \
  --index-dir indexes/ollama_nomic/hnsw_default \
  --embedding-backend ollama \
  --embedding-model nomic-embed-text \
  --index-type hnsw
```

The indexer reads `res/processed_chunks.json` by default. Pass `--chunks` if you used a different output path in Step 1.

Supported `--index-type` options: `flat`, `hnsw` (default: `M=32`, `efConstruction=200`, `efSearch=64`), `ivf`, and `ivfpq`.

Without Ollama (using HuggingFace SentenceTransformers):

```bash
uv run python -m src.indexer \
  --index-dir indexes/bge_small/hnsw_default \
  --embedding-backend sentence-transformers \
  --embedding-model BAAI/bge-small-en-v1.5 \
  --index-type hnsw
```

### Step 3: Query the index

`src/retriever.py` automatically detects the embedding backend and model from the index's `manifest.json`.

```bash
# Full two-stage pipeline: Dense (FAISS) + BM25 -> RRF -> Cross-Encoder re-ranking
PYTHONPATH=. uv run python -m src.retriever \
  "How did TeamPCP UNC6780 compromise Cisco source code through Trivy?" \
  --index-dir indexes/ollama_nomic/hnsw_default \
  --mode hybrid_rerank \
  --top-k 5
```

Useful flags:
- `--mode dense | bm25 | hybrid | hybrid_rerank`: switch retrieval strategy for ablations.
- `--format pdf | yaml | html | markdown | code | json | cisa_kev | misp | nvd_cve | stix2.1`: filter by source format. Older `md`, `nvd_json`, and `stix_json` labels still work.
- `--attack-category 04_supply_chain`: filter by folder category from `legend.yaml`.
- `--cve CVE-2026-109618`: filter by exact CVE ID.
- `--json`: emit structured JSON (`retrieved_chunk_ids`, per-stage scores, `low_confidence` flag) for Member 3 and Member 4.

### Step 4: Run benchmarks and unit tests

```bash
# Unit tests (offline, ~5 seconds, no Ollama or HuggingFace downloads required)
uv run pytest -v

# Full FAISS algorithm + retrieval strategy benchmark on the production chunks
uv run python -m scripts.benchmark_retrieval \
  --chunks res/processed_chunks.json \
  --embedding-backend ollama \
  --embedding-model nomic-embed-text \
  --index-root indexes/production_benchmark \
  --rebuild-embeddings \
  --output-json data/benchmark_production.json
```

See `docs/module2_benchmarks.md` for full benchmark tables comparing `nomic-embed-text` vs. `BAAI/bge-small-en-v1.5` and `Flat` vs. `HNSW` vs. `IVF-Flat` vs. `IVF-PQ`.

### Optional interactive Streamlit UI

To process chunks, rebuild FAISS indexes, compare all 4 retrieval modes side by side, and inspect benchmark tables in the browser instead of typing CLI flags:

```bash
PYTHONPATH=. uv run streamlit run scripts/explorer_ui.py
```

In **Process Chunks & Build Index**, run **Build Chunks from data/**, then **Build Index**. The first step fills in the second step's input path, including when you choose a custom output file.

(This is an optional local explorer and does not replace Member 4's required `main.py` CLI.)

---

## Python API for Members 3 and 4

```python
from src.retriever import AttackRAGRetriever, RetrieverConfig

retriever = AttackRAGRetriever(
    "indexes/ollama_nomic/hnsw_default",
    config=RetrieverConfig(rerank_threshold=1.5),
)
result = retriever.search("What is CVE-2026-61500 in Rejetto HFS?", top_k=5, mode="hybrid_rerank")

result.retrieved_chunk_ids  # list[str] -> log directly in benchmark_results.csv
result.low_confidence       # bool -> True when top cross-encoder score < 1.5 (trap signal)
result.chunks               # list[RetrievedChunk] with text, metadata, dense/bm25/rrf/rerank scores
```
