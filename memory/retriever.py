"""Semantic and utility-weighted retriever for cross-scene long-term memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from memory.schema import DrivingMemoryNote
from memory.store import JSONLNoteStore, VectorIndexStore


_INTERNAL_IDENTITY_FIELDS: tuple = ("id", "sample_token", "scene_token")


@dataclass
class MemoryHit:
    note: DrivingMemoryNote
    score: float
    sem_score: float = 0.0
    hidden_fields: List[str] = field(default_factory=list)

    def to_dict(self, internal: bool = False) -> Dict[str, Any]:
        if internal:
            return {
                "id": self.note.id,
                "sample_token": self.note.sample_token,
                "scene_token": self.note.scene_token,
                "score": float(self.score),
                "sem_score": float(self.sem_score),
                "hidden_fields": list(self.hidden_fields),
                "note": self.note.to_dict(),
            }
        note_dict = self.note.to_dict()
        for k in _INTERNAL_IDENTITY_FIELDS:
            note_dict.pop(k, None)
        merged_hidden = list(self.hidden_fields)
        for k in _INTERNAL_IDENTITY_FIELDS:
            if k not in merged_hidden:
                merged_hidden.append(k)
        return {
            "score": float(self.score),
            "sem_score": float(self.sem_score),
            "hidden_fields": merged_hidden,
            "note": note_dict,
        }


def _cosine_sim_matrix(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    if corpus.size == 0:
        return np.zeros(0, dtype=np.float32)
    q = query / (np.linalg.norm(query) + 1e-9)
    norms = np.linalg.norm(corpus, axis=1) + 1e-9
    return (corpus @ q) / norms


def _match_filters(note: DrivingMemoryNote, filters: Dict[str, Any]) -> bool:
    """Simple AND filter: every key must equal note's attribute or be in iterable."""
    for k, v in filters.items():
        attr = getattr(note, k, None)
        if isinstance(v, (list, tuple, set)):
            if attr is None:
                return False
            if isinstance(attr, (list, tuple, set)):
                if not any(x in attr for x in v):
                    return False
            elif attr not in v:
                return False
        else:
            if isinstance(attr, (list, tuple, set)):
                if v not in attr:
                    return False
            elif attr != v:
                return False
    return True


def _format_short_term_memory(short_term_memory: Any) -> str:
    """Compactly serialise a short-term memory prior M_s for joint query encoding [q; M_s]."""
    if short_term_memory is None:
        return ""
    if isinstance(short_term_memory, str):
        return short_term_memory.strip()
    if hasattr(short_term_memory, "text_summary") and getattr(short_term_memory, "text_summary"):
        return str(getattr(short_term_memory, "text_summary")).strip()
    if hasattr(short_term_memory, "to_dict"):
        short_term_memory = short_term_memory.to_dict()
    if isinstance(short_term_memory, dict):
        parts: List[str] = []
        for key in ("scene_summary", "scene_description", "ego", "objects", "events", "risks", "edges"):
            val = short_term_memory.get(key)
            if not val:
                continue
            if isinstance(val, str):
                parts.append(f"{key}: {val.strip()}")
            elif isinstance(val, dict):
                compact = ", ".join(f"{k}={v}" for k, v in list(val.items())[:6] if v not in (None, "", [], {}))
                if compact:
                    parts.append(f"{key}: {compact}")
            elif isinstance(val, list):
                items = [str(x) for x in val[:6] if x]
                if items:
                    parts.append(f"{key}: {', '.join(items)}")
        if parts:
            return " | ".join(parts)
    return str(short_term_memory).strip()


def compose_retrieval_query(
    question: Optional[str] = None,
    short_term_memory: Any = None,
    fallback_text: str = "",
) -> str:
    """Compose the joint retrieval query ``[q; M_s]`` (Eq. 4)."""
    q_str = (question or "").strip()
    stm_str = _format_short_term_memory(short_term_memory)
    if q_str and stm_str:
        return f"{q_str} | {stm_str}"
    if q_str and fallback_text:
        return f"{q_str} | {fallback_text.strip()}"
    return q_str or stm_str or fallback_text.strip()


class SemanticRetriever:
    """Retrieve memories by semantic similarity + normalized utility (Eq. 4),
    with structural filters and an anti-leak ``exclude_scene_token`` mask.
    """

    def __init__(
        self,
        notes: Sequence[DrivingMemoryNote],
        vector_store: VectorIndexStore,
        embed_fn: Optional[callable] = None,
        importance_weighting: bool = True,
        utility_weight: float = 0.1,
    ):
        self.notes = list(notes)
        self.vstore = vector_store
        self.embed_fn = embed_fn
        self.importance_weighting = bool(importance_weighting)
        self.utility_weight = float(utility_weight)

        if vector_store.size > len(self.notes):
            raise ValueError(
                f"VectorIndexStore size {vector_store.size} > notes len {len(self.notes)}"
            )

        base_n = int(vector_store.size)
        if len(self.notes) > base_n and self.embed_fn is not None:
            extra_notes = self.notes[base_n:]
            extra_texts = [n.to_retrieval_text() for n in extra_notes]
            extra_embs = np.asarray(self.embed_fn(extra_texts), dtype=np.float32)
            extra_ids = np.array(
                [n.sample_token or n.id for n in extra_notes], dtype=object
            )
            if base_n > 0 and vector_store.semantic_embeddings.shape[1] > 0:
                self._embeddings = np.vstack(
                    [vector_store.semantic_embeddings, extra_embs]
                )
                self._ids = np.concatenate([vector_store.ids, extra_ids], axis=0)
            else:
                self._embeddings = extra_embs
                self._ids = extra_ids
            self._N = len(self.notes)
        else:
            self._embeddings = vector_store.semantic_embeddings
            self._ids = vector_store.ids
            self._N = base_n

        self._token_to_idx = {
            n.sample_token: i
            for i, n in enumerate(self.notes[: self._N])
            if n.sample_token
        }

    @classmethod
    def from_disk(
        cls,
        notes_path: str | Path,
        vector_path: str | Path,
        embed_fn: Optional[callable] = None,
        importance_weighting: bool = True,
        utility_weight: float = 0.1,
    ) -> "SemanticRetriever":
        notes = JSONLNoteStore(notes_path).load_all()
        vstore = VectorIndexStore(vector_path)
        vstore.load()
        return cls(
            notes=notes,
            vector_store=vstore,
            embed_fn=embed_fn,
            importance_weighting=importance_weighting,
            utility_weight=utility_weight,
        )

    def search(
        self,
        query_text: Optional[str] = None,
        *,
        short_term_memory: Any = None,
        top_k: int = 4,
        filters: Optional[Dict[str, Any]] = None,
        exclude_token: Optional[str] = None,
        exclude_scene_token: Optional[str] = None,
    ) -> List[MemoryHit]:
        """
        Parameters
        ----------
        query_text           question / free-text query ``q``
        short_term_memory    optional scene-level short-term memory ``M_s``
                             concatenated with ``q`` into ``[q; M_s]``
        top_k                max number of hits to return (default 4)
        filters              optional dict, e.g. ``{"ego_action": "stop"}``;
                             for list-valued attributes (``risk_tags``) this
                             matches if intersection is non-empty.
        exclude_token        ``sample_token`` to exclude from results
                             (avoid self-retrieval)
        exclude_scene_token  ``scene_token`` to exclude from results
                             (anti-leak filter — drops the entire scene's
                             ~39 trivially-similar neighbours)
        """
        N = self._N
        if N == 0:
            return []
        composed_query = compose_retrieval_query(query_text, short_term_memory)
        if not composed_query or self.embed_fn is None or self._embeddings.shape[1] == 0:
            return []

        q_emb = np.asarray(self.embed_fn([composed_query]), dtype=np.float32)[0]
        sem_raw = _cosine_sim_matrix(q_emb, self._embeddings)

        fused = sem_raw.astype(np.float32, copy=True)
        if self.importance_weighting and self.utility_weight != 0.0:
            imp = np.array(
                [max(0.05, self.notes[i].importance_score) for i in range(N)],
                dtype=np.float32,
            )
            imp_norm = imp / (float(imp.max()) + 1e-9)
            fused = fused + self.utility_weight * imp_norm

        mask = np.ones(N, dtype=bool)
        for i in range(N):
            if not self.notes[i].active:
                mask[i] = False
        if exclude_token:
            for i, t in enumerate(self._ids):
                if str(t) == exclude_token:
                    mask[i] = False
        if exclude_scene_token:
            for i in range(N):
                if self.notes[i].scene_token == exclude_scene_token:
                    mask[i] = False
        if filters:
            for i in range(N):
                if not _match_filters(self.notes[i], filters):
                    mask[i] = False

        if not mask.any():
            return []
        scores = np.where(mask, fused, -np.inf)
        order = np.argsort(-scores)[:top_k]

        out: List[MemoryHit] = []
        for idx in order:
            if not np.isfinite(scores[idx]):
                break
            out.append(
                MemoryHit(
                    note=self.notes[idx],
                    score=float(scores[idx]),
                    sem_score=float(sem_raw[idx]),
                )
            )
        return out

    def search_by_token(
        self,
        sample_token: str,
        question: str = "",
        *,
        short_term_memory: Any = None,
        top_k: int = 4,
        filters: Optional[Dict[str, Any]] = None,
        exclude_self_scene: bool = True,
    ) -> List[MemoryHit]:
        """Search using the joint query ``[q; M_s]``.

        ``exclude_self_scene=True`` (default) automatically sets
        ``exclude_scene_token`` to the reference note's ``scene_token`` —
        this is the anti-leak filter you almost always want.
        """
        idx = self._token_to_idx.get(sample_token)
        if idx is None:
            return self.search(
                query_text=question,
                short_term_memory=short_term_memory,
                top_k=top_k,
                filters=filters,
                exclude_token=sample_token,
            )
        ref_note = self.notes[idx]
        stm_context = short_term_memory if short_term_memory is not None else ref_note.to_retrieval_text()
        exclude_scene = ref_note.scene_token if exclude_self_scene else None
        return self.search(
            query_text=question,
            short_term_memory=stm_context,
            top_k=top_k,
            filters=filters,
            exclude_token=sample_token,
            exclude_scene_token=exclude_scene,
        )


DualPathRetriever = SemanticRetriever
