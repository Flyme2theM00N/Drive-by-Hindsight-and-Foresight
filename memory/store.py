"""JSONL and NPZ persistence stores for long-term driving memory."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

import numpy as np

from memory.schema import DrivingMemoryNote
from memory.updates import MemoryUpdate

logger = logging.getLogger(__name__)


class JSONLNoteStore:
    """Append-only JSONL store; ``load_all`` reads everything back."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, notes: Iterable[DrivingMemoryNote], mode: str = "w") -> int:
        n = 0
        with open(self.path, mode) as f:
            for note in notes:
                f.write(json.dumps(note.to_dict(), ensure_ascii=False) + "\n")
                n += 1
        return n

    def append(self, notes: Iterable[DrivingMemoryNote]) -> int:
        return self.write(notes, mode="a")

    def iter_notes(self) -> Iterator[DrivingMemoryNote]:
        if not self.path.is_file():
            return
        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                yield DrivingMemoryNote.from_dict(json.loads(line))

    def load_all(self) -> List[DrivingMemoryNote]:
        return list(self.iter_notes())

    def __len__(self) -> int:
        if not self.path.is_file():
            return 0
        with open(self.path, "r") as f:
            return sum(1 for _ in f)

    def __repr__(self) -> str:
        return f"<JSONLNoteStore path={self.path} count={len(self)}>"


class JSONLUpdateLog:
    """Append-only JSONL log of ``MemoryUpdate`` rows."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, update: MemoryUpdate) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(update.to_dict(), ensure_ascii=False) + "\n")

    def append_many(self, updates: Iterable[MemoryUpdate]) -> int:
        n = 0
        with open(self.path, "a") as f:
            for u in updates:
                f.write(json.dumps(u.to_dict(), ensure_ascii=False) + "\n")
                n += 1
        return n

    def iter_updates(self) -> Iterator[MemoryUpdate]:
        if not self.path.is_file():
            return
        with open(self.path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield MemoryUpdate.from_dict(json.loads(line))
                except (json.JSONDecodeError, TypeError, ValueError):
                    continue

    def load_all(self) -> List[MemoryUpdate]:
        return list(self.iter_updates())

    def __len__(self) -> int:
        if not self.path.is_file():
            return 0
        with open(self.path, "r") as f:
            return sum(1 for ln in f if ln.strip())

    def __repr__(self) -> str:
        return f"<JSONLUpdateLog path={self.path} count={len(self)}>"


class VectorIndexStore:
    """
    Stores parallel arrays for fast semantic retrieval.
    """

    DEFAULT_FILENAME = "vectors.npz"

    def __init__(
        self,
        path: str | Path,
        embed_dim: int = 0,
        embed_model_name: str = "",
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_dim = embed_dim
        self.embed_model_name = embed_model_name

        self.ids: np.ndarray = np.array([], dtype=object)
        self.semantic_embeddings: np.ndarray = np.zeros((0, embed_dim), dtype=np.float32)
        self.retrieval_texts: np.ndarray = np.array([], dtype=object)
        self.semantic_texts: np.ndarray = np.array([], dtype=object)

    def build_from_notes(
        self,
        notes: Sequence[DrivingMemoryNote],
        embed_fn: Optional[callable] = None,
    ) -> None:
        n = len(notes)
        ids = np.empty(n, dtype=object)
        retr_text = np.empty(n, dtype=object)

        for i, note in enumerate(notes):
            ids[i] = note.sample_token or note.id
            retr_text[i] = note.to_retrieval_text()

        if embed_fn is not None and n > 0:
            embeddings = np.asarray(embed_fn(list(retr_text)), dtype=np.float32)
            if embeddings.ndim != 2 or embeddings.shape[0] != n:
                raise ValueError(
                    f"embed_fn returned shape {embeddings.shape}, expected ({n}, *)"
                )
            self.embed_dim = int(embeddings.shape[1])
            self.semantic_embeddings = embeddings
        else:
            self.semantic_embeddings = np.zeros(
                (n, max(self.embed_dim, 0)), dtype=np.float32
            )

        self.ids = ids
        self.retrieval_texts = retr_text
        self.semantic_texts = retr_text

    def save(self) -> None:
        retr = self.retrieval_texts if self.retrieval_texts.size else self.semantic_texts
        sem = self.semantic_texts if self.semantic_texts.size else self.retrieval_texts
        np.savez(
            self.path,
            ids=self.ids,
            semantic_embeddings=self.semantic_embeddings,
            retrieval_texts=retr,
            semantic_texts=sem,
            embed_dim=np.array([self.embed_dim], dtype=np.int32),
            embed_model_name=np.array([self.embed_model_name], dtype=object),
        )

    def load(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        z = np.load(self.path, allow_pickle=True)
        self.ids = z["ids"]
        self.semantic_embeddings = z["semantic_embeddings"]

        if "retrieval_texts" in z.files:
            self.retrieval_texts = z["retrieval_texts"]
            self.semantic_texts = (
                z["semantic_texts"] if "semantic_texts" in z.files else self.retrieval_texts
            )
        else:
            self.semantic_texts = z["semantic_texts"]
            self.retrieval_texts = self.semantic_texts
            logger.warning(
                "VectorIndexStore.load: %s contains 'semantic_texts' without "
                "'retrieval_texts'; falling back to 'semantic_texts'.",
                self.path,
            )

        self.embed_dim = (
            int(z["embed_dim"][0])
            if "embed_dim" in z.files
            else int(self.semantic_embeddings.shape[1])
        )
        if "embed_model_name" in z.files:
            self.embed_model_name = str(z["embed_model_name"][0])
        else:
            self.embed_model_name = ""

    @property
    def size(self) -> int:
        return int(self.ids.shape[0])

    def __repr__(self) -> str:
        model = self.embed_model_name or "<none>"
        return (
            f"<VectorIndexStore size={self.size} embed_dim={self.embed_dim} "
            f"model={model}>"
        )
