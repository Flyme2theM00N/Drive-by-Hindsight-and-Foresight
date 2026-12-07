"""SentenceTransformer embedding helpers for long-term memory retrieval."""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import numpy as np


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEncoder:

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        batch_size: int = 64,
        normalize: bool = True,
        max_seq_length: Optional[int] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.normalize = bool(normalize)
        self.max_seq_length = max_seq_length
        self._model = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer  # noqa: F401
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "sentence_transformers is required for semantic encoding. "
                "Install with: pip install sentence-transformers"
            ) from e
        from sentence_transformers import SentenceTransformer

        device = self.device
        if device in (None, "auto"):
            try:
                import torch  # noqa: F401
                device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"

        self._model = SentenceTransformer(self.model_name, device=device)
        if self.max_seq_length is not None:
            self._model.max_seq_length = int(self.max_seq_length)
        self.device = device

    @property
    def model(self):
        if self._model is None:
            self.load()
        return self._model

    @property
    def embed_dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def __call__(
        self,
        texts: Sequence[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        emb = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
        )
        return np.asarray(emb, dtype=np.float32)


def make_embed_fn(
    model_name: Optional[str] = None,
    device: Optional[str] = None,
    batch_size: int = 64,
    normalize: bool = True,
) -> Callable[[Sequence[str]], np.ndarray]:
    """Return a callable ``texts -> (N, D) float32`` array.

    Parameters
    ----------
    model_name
        SentenceTransformer model id.  When ``None``, falls back to
        :data:`DEFAULT_MODEL_NAME` (``all-MiniLM-L6-v2``).  When the empty
        string is passed (e.g. ``vstore.embed_model_name`` for an unencoded
        bank), returns ``None`` so callers can keep the semantic path disabled.
    device
        ``"cuda"`` / ``"cpu"`` / ``"auto"`` / ``None``.
    batch_size
        Forwarded to :py:meth:`SentenceTransformerEncoder.__call__`.
    normalize
        L2-normalise rows before returning (default: ``True``, required for
        cosine retrieval).
    """
    if model_name == "":
        return None  # type: ignore[return-value]
    enc = SentenceTransformerEncoder(
        model_name=model_name or DEFAULT_MODEL_NAME,
        device=device,
        batch_size=batch_size,
        normalize=normalize,
    )
    return enc


__all__ = [
    "DEFAULT_MODEL_NAME",
    "SentenceTransformerEncoder",
    "make_embed_fn",
]
