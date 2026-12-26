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
    Offline embedding cache keyed by sha256(encoder_version + normalized_text).
    Never embeds missing/redacted text (has_text=False -> returns zero vector).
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

    def build_from_events(
        self,
        events: Iterable[CanonicalEvent],
        batch_size: int = 64,
        device: Optional[str] = None,
    ) -> int:
        """Encode only uncached, real concept_text strings (has_text=True)."""
        to_encode: Dict[str, str] = {}
        for e in events:
            if not e.has_text or not e.concept_text:
                continue
            norm = normalize_text(e.concept_text)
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
        texts = [to_encode[k] for k in keys]
        embs = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

        self.dim = int(embs.shape[1])
        for k, vec in zip(keys, embs):
            self.vectors[k] = vec
        return len(keys)

    def get(self, text: Optional[str], has_text: bool) -> Tuple[np.ndarray, float]:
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
        return cls(encoder_version=meta["encoder_version"], dim=int(meta["dim"]), vectors=vectors)
