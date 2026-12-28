from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from adapters.schema import CanonicalEvent, normalize_text

DEFAULT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


def cache_key(encoder_version: str, text: str) -> str:
    norm = normalize_text(text)
    if not norm:
        raise ValueError("Cannot hash empty or redacted concept_text.")
    payload = f"{encoder_version}::{norm.lower()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """
    Offline MiniLM embedding cache keyed by sha256(encoder_version + normalized_text).
    Domain-agnostic contract: every CanonicalEvent must have real, non-empty concept_text.
    """

    def __init__(
        self,
        encoder_version: str = DEFAULT_ENCODER,
        dim: int = 384,
        vectors: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        self.encoder_version = encoder_version
        self.dim = dim
        self.vectors: Dict[str, np.ndarray] = vectors or {}

    def build_from_texts(
        self,
        texts: Iterable[str],
        batch_size: int = 64,
        device: Optional[str] = None,
        show_progress_bar: bool = False,
    ) -> int:
        """Encode all uncached normalized concept texts."""
        to_encode: Dict[str, str] = {}
        for raw in texts:
            norm = normalize_text(raw)
            if not norm:
                continue
            key = cache_key(self.encoder_version, norm)
            if key not in self.vectors and key not in to_encode:
                to_encode[key] = norm

        if not to_encode:
            return 0

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(self.encoder_version, device=device)
        keys = list(to_encode.keys())
        unique_texts = [to_encode[k] for k in keys]
        embs = model.encode(
            unique_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress_bar,
        ).astype(np.float32)

        self.dim = int(embs.shape[1])
        for k, vec in zip(keys, embs):
            self.vectors[k] = vec
        return len(keys)

    def build_from_events(
        self,
        events: Iterable[CanonicalEvent],
        batch_size: int = 64,
        device: Optional[str] = None,
        show_progress_bar: bool = False,
    ) -> int:
        """Encode all uncached concept_text strings from CanonicalEvents."""
        texts: List[str] = []
        for e in events:
            if not e.has_text or not e.concept_text:
                raise ValueError(
                    f"Event for concept_id={e.concept_id!r} has missing/empty concept_text "
                    "(no-text fallback is disabled)."
                )
            texts.append(e.concept_text)
        return self.build_from_texts(
            texts,
            batch_size=batch_size,
            device=device,
            show_progress_bar=show_progress_bar,
        )

    def get(self, text: Optional[str], has_text: bool = True) -> Tuple[np.ndarray, float]:
        """Return (unit-norm embedding_vector, effective_has_text_mask)."""
        if not has_text or not text:
            return np.zeros(self.dim, dtype=np.float32), 0.0
        norm = normalize_text(text)
        if not norm:
            return np.zeros(self.dim, dtype=np.float32), 0.0
        vec = self.vectors.get(cache_key(self.encoder_version, norm))
        if vec is None:
            return np.zeros(self.dim, dtype=np.float32), 0.0
        return vec, 1.0

    def get_vector(self, text: str) -> np.ndarray:
        """Strict lookup returning a unit-norm vector; raises KeyError if missing."""
        norm = normalize_text(text)
        if not norm:
            raise ValueError("concept_text must be non-empty.")
        key = cache_key(self.encoder_version, norm)
        if key not in self.vectors:
            raise KeyError(f"Concept text not found in EmbeddingCache: {norm!r}")
        return self.vectors[key]

    def verify_coverage(self, events: Iterable[CanonicalEvent]) -> int:
        """
        Assert 100% embedding coverage and unit-norm vectors across all events.
        Returns the number of unique covered concept texts.
        """
        seen: set[str] = set()
        missing: List[str] = []
        for e in events:
            norm = normalize_text(e.concept_text)
            if not norm:
                raise ValueError(f"Blank concept_text for concept_id={e.concept_id!r}")
            key = cache_key(self.encoder_version, norm)
            if key in seen:
                continue
            vec = self.vectors.get(key)
            if vec is None:
                missing.append(norm)
            else:
                norm_val = float(np.linalg.norm(vec))
                if not (0.95 <= norm_val <= 1.05):
                    raise ValueError(f"Non-unit embedding norm ({norm_val:.4f}) for {norm!r}")
                seen.add(key)

        if missing:
            sample = missing[:5]
            raise ValueError(
                f"EmbeddingCache is missing {len(missing)} concept texts (sample: {sample})"
            )
        return len(seen)

    def merge(self, other: "EmbeddingCache") -> "EmbeddingCache":
        """Combine two caches sharing the same encoder & dim (e.g. assistments + junyi -> joint)."""
        if self.encoder_version != other.encoder_version:
            raise ValueError(
                f"Encoder mismatch: {self.encoder_version!r} vs {other.encoder_version!r}"
            )
        if self.dim != other.dim:
            raise ValueError(f"Embedding dim mismatch: {self.dim} vs {other.dim}")
        merged = dict(self.vectors)
        merged.update(other.vectors)
        return EmbeddingCache(
            encoder_version=self.encoder_version,
            dim=self.dim,
            vectors=merged,
        )

    def save(self, out_dir: str | Path, name: str = "concept_embeddings") -> Path:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        keys = sorted(self.vectors.keys())
        matrix = (
            np.stack([self.vectors[k] for k in keys], axis=0).astype(np.float32)
            if keys
            else np.zeros((0, self.dim), dtype=np.float32)
        )
        np.save(out_path / f"{name}.npy", matrix)

        meta = {
            "encoder_version": self.encoder_version,
            "dim": self.dim,
            "count": len(keys),
            "keys": keys,
        }
        meta_path = out_path / f"{name}.meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta_path

    @classmethod
    def load(cls, out_dir: str | Path, name: str = "concept_embeddings") -> "EmbeddingCache":
        out_path = Path(out_dir)
        meta = json.loads((out_path / f"{name}.meta.json").read_text(encoding="utf-8"))
        matrix = np.load(out_path / f"{name}.npy")
        vectors = {k: matrix[i] for i, k in enumerate(meta["keys"])}
        return cls(
            encoder_version=meta["encoder_version"],
            dim=int(meta["dim"]),
            vectors=vectors,
        )
