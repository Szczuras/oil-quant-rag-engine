"""Dense semantic embedding client with SQLite cache-first lookup for Oil Quant RAG Engine."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np
import requests

from config import EngineConfig, HeadlineCatalyst

logger = logging.getLogger("oil_quant.embeddings")

_EMBED_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent"
_BATCH_EMBED_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
)
_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_SECRET_REDACT_RE = re.compile(r"(key=[^&\s]+|/bot[^/\s]+|Bearer\s+\S+)", re.IGNORECASE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def _redact_secrets(text: Any) -> str:
    return _SECRET_REDACT_RE.sub("<REDACTED>", str(text or ""))


def _clean_text(text: str, max_len: int = 800) -> str:
    cleaned = _CONTROL_CHARS_RE.sub(" ", str(text or "")).strip()
    return cleaned[:max_len]


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 vector (or zeros if norm is degenerate)."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def format_catalyst_for_embedding(catalyst: HeadlineCatalyst) -> str:
    """Build compact bilingual representation of a scored oil headline for retrieval."""
    clean_reason = re.sub(r"^\[[^\]]+\]\s*", "", str(catalyst.reason or "")).strip()
    parts = [
        f"Headline: {_clean_text(catalyst.text, 400)}",
        f"Catalyst: {catalyst.catalyst} ({catalyst.oil_impact})",
    ]
    if clean_reason:
        parts.append(f"Summary: {_clean_text(clean_reason, 300)}")
    return "\n".join(parts)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Pluggable embedding backend protocol (REST API or local open-weights)."""

    @property
    def model_name(self) -> str: ...

    def embed_query(self, text: str) -> np.ndarray | None: ...

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]: ...


class GeminiEmbeddingClient:
    """Gemini REST embedding client using ``gemini-embedding-001`` with Matryoshka 768d truncation."""

    MAX_BATCH_SIZE: int = 100

    def __init__(
        self,
        config: EngineConfig | None = None,
        session: requests.Session | None = None,
        timeout_sec: float = 20.0,
    ) -> None:
        self.config = config or EngineConfig()
        self.session = session or requests.Session()
        self.timeout_sec = float(timeout_sec)

    @property
    def model_name(self) -> str:
        return str(self.config.gemini_embedding_model or "gemini-embedding-001").strip()

    @property
    def output_dim(self) -> int:
        return max(64, int(getattr(self.config, "embedding_dim", 768) or 768))

    def _resolve_api_key(self) -> str:
        return str(self.config.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()

    def _validated_model(self) -> str:
        model = self.model_name
        if not _MODEL_NAME_RE.match(model):
            raise ValueError("Invalid gemini_embedding_model configuration.")
        return model

    def embed_query(self, text: str) -> np.ndarray | None:
        """Embed a single retrieval query using ``RETRIEVAL_QUERY`` task type."""
        api_key = self._resolve_api_key()
        cleaned = _clean_text(text)
        if not api_key or not cleaned:
            return None
        model = self._validated_model()
        url = _EMBED_ENDPOINT.format(model=model)
        payload = {
            "model": f"models/{model}",
            "content": {"parts": [{"text": cleaned}]},
            "taskType": "RETRIEVAL_QUERY",
            "outputDimensionality": self.output_dim,
        }
        try:
            resp = self.session.post(
                url,
                headers={"x-goog-api-key": api_key},
                json=payload,
                timeout=self.timeout_sec,
            )
            resp.raise_for_status()
            body = resp.json()
            values = body["embedding"]["values"]
            return l2_normalize(np.asarray(values, dtype=np.float32))
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            logger.warning(
                "Gemini embed_query failed (status=%s, error=%s: %s); falling back to lexical retrieval.",
                status,
                type(exc).__name__,
                _redact_secrets(exc),
            )
            return None

    def embed_documents(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Batch-embed documents using ``batchEmbedContents`` (chunked <= 100 items/request)."""
        api_key = self._resolve_api_key()
        if not api_key or not texts:
            return []
        model = self._validated_model()
        url = _BATCH_EMBED_ENDPOINT.format(model=model)
        all_vectors: list[np.ndarray] = []

        for start in range(0, len(texts), self.MAX_BATCH_SIZE):
            chunk = texts[start : start + self.MAX_BATCH_SIZE]
            req_items = [
                {
                    "model": f"models/{model}",
                    "content": {"parts": [{"text": _clean_text(t) or "empty"}]},
                    "taskType": "RETRIEVAL_DOCUMENT",
                    "outputDimensionality": self.output_dim,
                }
                for t in chunk
            ]
            try:
                resp = self.session.post(
                    url,
                    headers={"x-goog-api-key": api_key},
                    json={"requests": req_items},
                    timeout=self.timeout_sec,
                )
                resp.raise_for_status()
                body = resp.json()
                embeddings = body.get("embeddings", [])
                if len(embeddings) != len(chunk):
                    raise RuntimeError(
                        f"batchEmbedContents returned {len(embeddings)} vectors for {len(chunk)} texts"
                    )
                for item in embeddings:
                    all_vectors.append(l2_normalize(np.asarray(item["values"], dtype=np.float32)))
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                logger.warning(
                    "Gemini batchEmbedContents failed (status=%s, error=%s: %s).",
                    status,
                    type(exc).__name__,
                    _redact_secrets(exc),
                )
                raise RuntimeError(
                    f"Gemini batchEmbedContents failed (status={status}, error={type(exc).__name__})"
                ) from None

        return all_vectors

    def ensure_catalyst_embeddings(
        self,
        catalysts: Sequence[HeadlineCatalyst],
        state_store: Any | None = None,
    ) -> dict[str, np.ndarray]:
        """Cache-first embedding loader for ``HeadlineCatalyst`` records.

        Returns ``{headline_hash: l2_normalized_float32_vec}``. Never raises on API errors
        so callers gracefully degrade to lexical retrieval offline.
        """
        if not catalysts:
            return {}

        deduped: dict[str, HeadlineCatalyst] = {}
        for c in catalysts:
            if c.headline_hash and c.headline_hash not in deduped:
                deduped[c.headline_hash] = c

        model = self.model_name
        cached: dict[str, np.ndarray] = {}
        if state_store is not None and hasattr(state_store, "get_embeddings"):
            cached = state_store.get_embeddings(list(deduped.keys()), model=model)

        missing_hashes = [h for h in deduped if h not in cached]
        if not missing_hashes or not self._resolve_api_key():
            return cached

        texts = [format_catalyst_for_embedding(deduped[h]) for h in missing_hashes]
        try:
            new_vecs = self.embed_documents(texts)
        except Exception:
            return cached

        new_map = {h: vec for h, vec in zip(missing_hashes, new_vecs) if vec.size > 0}
        if new_map and state_store is not None and hasattr(state_store, "upsert_embeddings"):
            state_store.upsert_embeddings(new_map, model=model)
        cached.update(new_map)
        return cached
