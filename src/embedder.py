"""Unified embedding backends for AttackRAG (Ollama + SentenceTransformers).

Supports:
- `ollama` (default): local Ollama daemon (`POST /api/embed`), e.g. `nomic-embed-text`
  (768 dims, 8,192-token context) or `mxbai-embed-large`. Zero extra dependencies.
- `sentence-transformers`: local PyTorch/HuggingFace encoder, e.g. `BAAI/bge-base-en-v1.5`
  or `BAAI/bge-small-en-v1.5`.

Both backends apply model-specific asymmetric retrieval prefixes (`search_document:` /
`search_query:` for Nomic; BGE/mxbai query prompt) and optional L2 normalization so
FAISS inner product equals exact cosine similarity.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Literal, Protocol

import numpy as np
import torch

EmbeddingBackend = Literal["ollama", "sentence-transformers"]

_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def select_device(preferred: str | None = None) -> str:
    """Pick the fastest available local PyTorch device."""
    if preferred:
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def format_passage(text: str, model_name: str) -> str:
    """Apply model-specific passage prefix when required."""
    lower = model_name.lower()
    if "nomic-embed" in lower and not text.startswith("search_document:"):
        return f"search_document: {text}"
    return text


def format_query(query: str, model_name: str) -> str:
    """Apply model-specific asymmetric retrieval query prefix when required."""
    lower = model_name.lower()
    if "nomic-embed" in lower and not query.startswith("search_query:"):
        return f"search_query: {query}"
    if ("bge-" in lower and "v1.5" in lower) or "mxbai-embed" in lower:
        if not query.startswith(_BGE_QUERY_PREFIX):
            return f"{_BGE_QUERY_PREFIX}{query}"
    return query


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)


class TextEmbedder(Protocol):
    """Minimal protocol shared by Ollama, SentenceTransformers, and test stubs."""

    model_name: str
    backend: str

    def embed_passages(self, texts: list[str], *, show_progress: bool = True) -> np.ndarray: ...

    def embed_query(self, query: str) -> np.ndarray: ...


class OllamaEmbedder:
    """Local Ollama embedding client using the native batch `/api/embed` endpoint."""

    backend: str = "ollama"

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434",
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        timeout_sec: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.batch_size = max(1, batch_size)
        self.normalize_embeddings = normalize_embeddings
        self.timeout_sec = timeout_sec

    def _request_batch(self, inputs: list[str]) -> np.ndarray:
        url = f"{self.base_url}/api/embed"
        payload = json.dumps({"model": self.model_name, "input": inputs}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"Ollama /api/embed returned HTTP {exc.code} for model '{self.model_name}': "
                f"{detail}. Make sure you ran `ollama pull {self.model_name}`."
            ) from exc
        except urllib.error.URLError as exc:
            raise ConnectionError(
                f"Could not reach Ollama at {self.base_url}. "
                f"Start it with `ollama serve` (or use `--embedding-backend sentence-transformers`)."
            ) from exc

        embeddings = body.get("embeddings")
        if not embeddings:
            raise RuntimeError(f"Ollama returned no embeddings for model '{self.model_name}': {body}")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return _l2_normalize(arr) if self.normalize_embeddings else np.ascontiguousarray(arr, dtype=np.float32)

    def embed_passages(self, texts: list[str], *, show_progress: bool = True) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot embed an empty list of passages.")
        prefixed = [format_passage(t, self.model_name) for t in texts]
        batches: list[np.ndarray] = []
        total = len(prefixed)
        for start in range(0, total, self.batch_size):
            batch = prefixed[start : start + self.batch_size]
            batches.append(self._request_batch(batch))
            if show_progress and total > self.batch_size:
                done = min(start + self.batch_size, total)
                print(f"\rOllama embedding: {done}/{total}", end="", flush=True)
        if show_progress and total > self.batch_size:
            print()
        return np.ascontiguousarray(np.vstack(batches), dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._request_batch([format_query(query, self.model_name)])


class SentenceTransformerEmbedder:
    """Local PyTorch SentenceTransformer embedding wrapper."""

    backend: str = "sentence-transformers"

    def __init__(
        self,
        model_name: str = "BAAI/bge-base-en-v1.5",
        *,
        batch_size: int = 64,
        normalize_embeddings: bool = True,
        device: str | None = None,
        model: object | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings
        self.device = select_device(device)
        self._model = model

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def embed_passages(self, texts: list[str], *, show_progress: bool = True) -> np.ndarray:
        prefixed = [format_passage(t, self.model_name) for t in texts]
        vecs = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        prefixed = format_query(query, self.model_name)
        vecs = self.model.encode(
            [prefixed],
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)


def create_embedder(
    backend: EmbeddingBackend,
    model_name: str,
    *,
    ollama_base_url: str = "http://localhost:11434",
    batch_size: int = 64,
    normalize_embeddings: bool = True,
    device: str | None = None,
) -> OllamaEmbedder | SentenceTransformerEmbedder:
    """Factory returning the requested local embedding backend."""
    if backend == "ollama":
        return OllamaEmbedder(
            model_name=model_name,
            base_url=ollama_base_url,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
        )
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(
            model_name=model_name,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            device=device,
        )
    raise ValueError(f"Unsupported embedding backend: {backend}")
