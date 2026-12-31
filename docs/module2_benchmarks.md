# Module 2 benchmarks: Ollama Nomic, FAISS, and retrieval

The December 31, 2026 run uses the 3,418 chunks in the checked-in [`res/processed_chunks.json`](../res/processed_chunks.json) snapshot from `f2449da`. Ollama `nomic-embed-text` produced 768-dimensional, L2-normalized embeddings. A fresh embedding build took 127.41 s on an Apple M3 Pro with Ollama 0.40.25. FAISS 1.16.1 ran with one CPU thread; the separate MiniLM cross-encoder ran on MPS. Timings are from one run and will vary by machine.

## FAISS indexes

The benchmark compares each index with exact `IndexFlatIP` over 200 query vectors: 18 evaluation queries and 182 perturbed corpus vectors. Recall measures overlap with exact neighbors, not relevance to the questions. Search timings exclude query embedding and document lookup. Build timings include FAISS training where needed, but exclude embeddings and BM25.

| Algorithm | Build (ms) | Size (MiB) | Mean (ms) | P95 (ms) | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| Flat (exact) | 1.81 | 10.014 | 0.2508 | 0.5124 | 100.0% | 100.0% |
| HNSW (`M=16`, `efSearch=32`) | 225.30 | 10.483 | 0.0287 | 0.0391 | 89.9% | 88.8% |
| HNSW (`M=32`, `efSearch=64`, default) | 386.61 | 10.899 | 0.0527 | 0.0680 | 95.5% | 96.2% |
| HNSW (`M=32`, `efSearch=128`) | 407.55 | 10.899 | 0.1080 | 0.1600 | 96.0% | 97.4% |
| IVF-Flat (`nprobe=4`) | 15.38 | 10.210 | 0.0292 | 0.0496 | 86.6% | 83.6% |
| IVF-Flat (`nprobe=10`) | 10.72 | 10.210 | 0.0498 | 0.0658 | 97.7% | 96.9% |
| IVF-Flat (`nprobe=25`) | 9.85 | 10.210 | 0.0937 | 0.1192 | 99.6% | 99.3% |
| IVF-PQ (`m=16`, 6 bits, `nprobe=10`) | 86.44 | 0.423 | 0.0297 | 0.0345 | 30.2% | 34.5% |
| IVF-PQ (`m=32`, 8 bits, `nprobe=16`) | 2,296.86 | 1.051 | 0.0503 | 0.0570 | 48.6% | 51.4% |

Default HNSW was 4.8× faster than Flat on mean search latency, with 95.5% Recall@5. IVF-Flat at `nprobe=25` reached 99.6% Recall@5 at 0.0937 ms. IVF-PQ saved disk space but lost about half or more of the exact neighbors. FAISS warned that the corpus was below its recommended training size for the 8-bit PQ variant.

## Retrieval strategies

The benchmark uses 15 in-scope questions and 3 out-of-scope traps. A hit means a returned chunk contains all expected substrings; it does not grade the generated answer. The run uses default HNSW, BM25, reciprocal rank fusion (`rrf_k=60`, `candidate_k=30`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` for re-ranking. Latency averages cover in-scope searches, including Ollama query embedding for dense and hybrid modes.

| Mode | Hit@1 | Hit@5 | MRR@5 | Mean latency (ms) | Traps flagged |
|---|---:|---:|---:|---:|---:|
| Dense (Nomic) | 80.0% | 93.3% | 0.850 | 15.81 | 0/3 |
| BM25 | 93.3% | 100.0% | 0.967 | 5.83 | 0/3 |
| Hybrid (Nomic + BM25) | 80.0% | 100.0% | 0.883 | 21.58 | 0/3 |
| Hybrid + cross-encoder | 86.7% | 86.7% | 0.867 | 209.53 | 3/3 |

BM25 had the best ranking on this small, keyword-heavy question set. Re-ranking flagged all three traps at the default score threshold of 1.5, but it also flagged two in-scope questions (`Q08` and `Q10`) and missed both in the top five. These results don't support treating re-ranking as a ranking improvement or its threshold as a reliable out-of-scope detector.

## Reproduce the run

From the repository root, with Ollama running:

```bash
ollama pull nomic-embed-text
uv run --locked python -m scripts.benchmark_retrieval --rebuild-embeddings
```

Omit `--rebuild-embeddings` to reuse a matching cached index. The first run may download the MiniLM cross-encoder from Hugging Face even though Ollama handles all embeddings. The script saves the full results, including per-question ranks, to `data/benchmark_production.json`. Open the **Benchmarks** tab in the [Streamlit explorer](../README.md#optional-interactive-streamlit-ui) to view it.

To compare BGE-small on the same chunks, give it its own cache and report:

```bash
uv run --locked python -m scripts.benchmark_retrieval \
  --embedding-backend sentence-transformers \
  --embedding-model BAAI/bge-small-en-v1.5 \
  --index-root indexes/bge_benchmark \
  --output-json data/benchmark_bge_comparison.json \
  --rebuild-embeddings
```

<details>
<summary>Historical comparison: BGE-small and Nomic on 2,934 chunks</summary>

These earlier runs used a different corpus snapshot. Changes between these results and the 3,418-chunk run cannot be attributed to the embedding model alone.

### Historical embedding model comparison

Both models were tested on the exact same `2,934` chunks using L2-normalized vectors (inner product = cosine similarity), HNSW (`M=32`, `efConstruction=200`, `efSearch=64`), `BM25Okapi` with the CTI-aware tokenizer (`src/tokenizer.py`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` (`candidate_k=30`, `rrf_k=60`).

| Dimension / Metric | `BAAI/bge-small-en-v1.5` (SentenceTransformers) | `nomic-embed-text` (Ollama) | Takeaway |
|---|---:|---:|---|
| Embedding dimensions | 384 | 768 | 2x vector size for Nomic |
| Max context window | 512 tokens | 8,192 tokens | Nomic avoids truncation on long Sigma/YAML chunks |
| Corpus embed time (`2,934` chunks) | 21.5 s (MPS) | 63.7 s (Ollama HTTP) | ~3x slower offline build, still ~1 min |
| Flat index size on disk | 4.30 MB | 8.60 MB | Linear in dimension |
| HNSW (`M=32`) index size | 5.06 MB | 9.36 MB | Small footprint on both |
| Dense-only `Hit@1` / `Hit@5` / `MRR@5` | 86.7% / 93.3% / 0.889 | **86.7% / 100.0% / 0.917** | Nomic lifts dense recall to 100% |
| Dense-only trap separation (`in-scope min` vs. `trap max`) | 0.626 vs. 0.716 (overlap) | **0.713 vs. 0.690 (clean)** | Nomic separates traps even before re-ranking |
| Hybrid RRF (no re-ranker) `Hit@1` / `Hit@5` / `MRR@5` | 80.0% / 93.3% / 0.856 | **93.3% / 100.0% / 0.967** | Big gain (+13.3 pts Hit@1, +0.111 MRR) |
| Hybrid + Cross-Encoder `Hit@1` / `Hit@5` / `MRR@5` | **100.0% / 100.0% / 1.000** | **100.0% / 100.0% / 1.000** | Both hit perfect ranking after re-ranking |
| Hybrid + Cross-Encoder traps flagged (`threshold=1.5`) | 3/3 (0 false refusals) | **3/3 (0 false refusals)** | Clean margin: min in-scope `1.936` vs. max trap `1.216` |

### Observations from the earlier corpus

1. **Better first-stage recall before re-ranking.** On `Q05` (`sfrclak[.]com` Sapphire Sleet axios npm supply chain), `bge-small` missed the target chunk completely in top-5 dense search (`score=0.626`), while `nomic-embed-text` hit Rank #1 (`score=0.713`). On `Q02` (`CVE-2026-61500` Rejetto HFS), Nomic also improved dense rank from #3 to #2.
2. **Strong Hybrid RRF without needing a re-ranker on latency-sensitive paths.** `nomic-embed-text` + BM25 RRF reaches `0.967` MRR@5 in `18.2 ms` per query (vs. `0.856` for `bge-small`).
3. **16x larger context window (`8,192` vs. `512` tokens).** Member 1's `src/ingest.py` keeps YAML detection rules intact rather than splitting them. An 8,192-token embedder prevents silent truncation on large Sigma rules and multi-entry YAML files.
4. **Local Ollama alignment.** Runs on the same local Ollama daemon that Members 3 and 4 use for LLM generation, while keeping `sentence-transformers` available via `--embedding-backend sentence-transformers` if Ollama is unavailable.

---

### Historical FAISS results

Measured over `200` queries against exact `IndexFlatIP` ground truth.

#### Ollama `nomic-embed-text` (`dim=768`, `2,934` chunks)

| Algorithm | Build (ms) | Size (MB) | vs. Flat | Mean (ms) | P95 (ms) | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat (Exact IP) | 1.5 | 8.60 | 1.00x | 0.1974 | 0.2076 | 100.0% | 100.0% |
| HNSW (`M=16`, `efS=32`) | 236.7 | 9.00 | 1.05x | 0.0394 | 0.0582 | 89.6% | 88.1% |
| **HNSW (`M=32`, `efS=64`)** | **416.4** | **9.36** | **1.09x** | **0.0713** | **0.0922** | **96.8%** | **96.4%** |
| HNSW (`M=32`, `efS=128`) | 413.5 | 9.36 | 1.09x | 0.1209 | 0.1374 | 99.5% | 99.0% |
| IVF-Flat (`nprobe=4`) | 15.9 | 8.78 | 1.02x | 0.0336 | 0.0485 | 86.6% | 84.0% |
| IVF-Flat (`nprobe=10`) | 11.2 | 8.78 | 1.02x | 0.0630 | 0.0824 | 97.6% | 96.4% |
| IVF-Flat (`nprobe=25`) | 10.4 | 8.78 | 1.02x | 0.1149 | 0.1412 | 99.8% | 99.7% |
| IVF-PQ (`m=16`, `nb=6`, `np=10`) | 96.5 | 0.40 | 0.05x | 0.0374 | 0.0447 | 30.4% | 36.9% |
| IVF-PQ (`m=32`, `nb=8`, `np=16`) | 2,484.6 | 1.02 | 0.12x | 0.0692 | 0.0766 | 47.6% | 51.6% |

#### `BAAI/bge-small-en-v1.5` (`dim=384`, `2,934` chunks)

| Algorithm | Build (ms) | Size (MB) | vs. Flat | Mean (ms) | P95 (ms) | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flat (Exact IP) | 1.1 | 4.30 | 1.00x | 0.1143 | 0.1561 | 100.0% | 100.0% |
| HNSW (`M=16`, `efS=32`) | 177.3 | 4.70 | 1.09x | 0.0286 | 0.0389 | 92.5% | 90.8% |
| **HNSW (`M=32`, `efS=64`)** | **327.7** | **5.06** | **1.18x** | **0.0732** | **0.1194** | **98.9%** | **98.2%** |
| HNSW (`M=32`, `efS=128`) | 329.7 | 5.06 | 1.18x | 0.1017 | 0.1219 | 99.7% | 99.5% |
| IVF-Flat (`nprobe=4`) | 9.3 | 4.40 | 1.02x | 0.0227 | 0.0317 | 83.6% | 80.5% |
| IVF-Flat (`nprobe=10`) | 8.2 | 4.40 | 1.02x | 0.0357 | 0.0494 | 96.8% | 95.3% |
| IVF-Flat (`nprobe=25`) | 6.3 | 4.40 | 1.02x | 0.0694 | 0.0917 | 99.8% | 99.6% |
| IVF-PQ (`m=16`, `nb=6`, `np=10`) | 435.5 | 0.23 | 0.05x | 0.0355 | 0.0439 | 34.7% | 38.8% |
| IVF-PQ (`m=32`, `nb=8`, `np=16`) | 2,793.2 | 0.57 | 0.13x | 0.0822 | 0.1214 | 56.5% | 57.6% |

### Index trade-off takeaways

- **HNSW (`M=32`, `efSearch=64` or `128`) is the best production default.** At 768 dims, `efSearch=64` is `2.8x` faster than exact Flat (`0.071 ms` vs. `0.197 ms`) with `96.8%` Recall@5 at only `1.09x` disk overhead (`9.36 MB`). Raising `efSearch` to `128` hits `99.5%` Recall@5 in `0.121 ms`. Unlike Flat, HNSW scales logarithmically as the corpus grows.
- **IVF-Flat (`nprobe=10` to `25`) is a strong alternative** with tiny build time (`~11 ms`) and `97.6%` to `99.8%` Recall@5, though it requires k-means retraining when the corpus distribution shifts.
- **IVF-PQ is unsuitable at ~3k chunks, especially at 768 dims.** Compression drops index size by `88%` to `95%` (`0.40` to `1.02 MB`), but Recall@10 collapses to `36.9%` to `51.6%`. Notice the dimensionality effect: doubling vector dimensions from `384` to `768` forces each subquantizer to compress twice as many dimensions (`24` vs. `12` dims per subspace at `m=32`), dropping Recall@10 from `57.6%` down to `51.6%`. Product Quantization only pays off at multi-million-vector memory budgets.

---

### Historical retrieval results

Results below use the default Ollama `nomic-embed-text` HNSW index + `BM25Okapi` + `cross-encoder/ms-marco-MiniLM-L-6-v2` (`rerank_threshold=1.5`):

| Mode | Hit@1 | Hit@5 | MRR@5 | Avg Latency (ms) | In-Scope Min / Mean | Trap Max Score | Traps Flagged |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 86.7% | 100.0% | 0.917 | 16.8 | 0.713 / 0.810 | 0.690 | 0/3 |
| `bm25` | 93.3% | 93.3% | 0.933 | 3.8 | 17.241 / 40.417 | 18.735 | 0/3 |
| `hybrid` (RRF) | 93.3% | 100.0% | 0.967 | 18.2 | 0.032 / 0.033 | 0.032 | 0/3 |
| **`hybrid_rerank`** | **100.0%** | **100.0%** | **1.000** | **271.3** | **1.936 / 6.477** | **1.216** | **3/3** |

### Why every stage pulls its weight

1. **Dense + BM25 cover opposite failure modes.** `bm25` misses narrative PDF queries (`Q15` CrowdStrike breakout time) where exact wording differs from the question; `dense` ranks exact CVE lookups (`Q02` `CVE-2026-61500`) lower than BM25. Fusing both with RRF (`k=60`) lifts Hit@5 to `100%` and MRR@5 to `0.967`.
2. **Cross-encoder re-ranking closes the final precision gap and enables trap abstention.** Passing the top `30` RRF candidates through `ms-marco-MiniLM-L-6-v2` brings Hit@1 and MRR@5 to `1.000`. More importantly, RRF scores are rank-based (`~0.032` for both real queries and traps) and cannot tell whether a question is out of scope. Cross-encoder logits cleanly separate in-scope questions (`min=1.936`, `mean=6.477`) from traps (`-0.483`, `1.216`, `-9.220`), flagging `3/3` traps at `rerank_threshold=1.5` with zero false refusals.
3. **Why re-ranking stays local via `sentence-transformers`.** Ollama serves generative LLMs and bi-encoder embeddings (`/api/embed`), not cross-encoder sequence classifiers (`/api/rerank`). Running a dedicated 90 MB local cross-encoder gives calibrated logits in ~`250 ms` per query.

</details>
