"""Incremental update records for offline long-term memory evolution."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


VALID_OPS = (
    "REPAIR",
    "REFLECTION",
    "LINK",
    "BOOST",
    "DEMOTE",
    "TAG",
    "DEACTIVATE",
    "CONSOLIDATE",
)


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


@dataclass
class MemoryUpdate:
    """A single incremental update to be applied to one target memory card."""

    op: str = ""
    target_id: str = ""
    update_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=_now_iso)
    source: str = ""

    child_note: Optional[Dict[str, Any]] = None
    reflection_text: str = ""
    link_target_id: str = ""
    score_delta: float = 0.0
    tags_to_add: List[str] = field(default_factory=list)
    risk_tags_to_add: List[str] = field(default_factory=list)
    keywords_to_add: List[str] = field(default_factory=list)
    experience_template: Optional[Dict[str, Any]] = None
    source_note_ids: List[str] = field(default_factory=list)

    question: str = ""
    original_answer: str = ""
    revised_answer: str = ""
    evidence_refs: List[str] = field(default_factory=list)
    confidence: float = 0.0

    def __post_init__(self):
        if self.op and self.op not in VALID_OPS:
            raise ValueError(
                f"unknown op {self.op!r}; must be one of {VALID_OPS}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MemoryUpdate":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    @classmethod
    def repair(
        cls,
        target_id: str,
        child_note: Dict[str, Any],
        *,
        source: str = "verifier",
        question: str = "",
        original_answer: str = "",
        revised_answer: str = "",
        evidence_refs: Optional[List[str]] = None,
        confidence: float = 0.0,
    ) -> "MemoryUpdate":
        return cls(
            op="REPAIR",
            target_id=target_id,
            child_note=child_note,
            source=source,
            question=question,
            original_answer=original_answer,
            revised_answer=revised_answer,
            evidence_refs=list(evidence_refs or []),
            confidence=confidence,
        )

    @classmethod
    def reflection(
        cls,
        target_id: str,
        text: str,
        *,
        source: str = "verifier",
        question: str = "",
        original_answer: str = "",
        confidence: float = 0.0,
    ) -> "MemoryUpdate":
        return cls(
            op="REFLECTION",
            target_id=target_id,
            reflection_text=text,
            source=source,
            question=question,
            original_answer=original_answer,
            confidence=confidence,
        )

    @classmethod
    def link(
        cls,
        target_id: str,
        link_target_id: str,
        *,
        source: str = "",
        reflection_text: str = "",
    ) -> "MemoryUpdate":
        return cls(
            op="LINK",
            target_id=target_id,
            link_target_id=link_target_id,
            source=source,
            reflection_text=reflection_text,
        )

    @classmethod
    def boost(
        cls,
        target_id: str,
        delta: float = 0.2,
        *,
        source: str = "",
        reflection_text: str = "",
    ) -> "MemoryUpdate":
        return cls(
            op="BOOST",
            target_id=target_id,
            score_delta=float(delta),
            source=source,
            reflection_text=reflection_text,
        )

    @classmethod
    def demote(
        cls,
        target_id: str,
        delta: float = -0.3,
        *,
        source: str = "",
        reflection_text: str = "",
    ) -> "MemoryUpdate":
        if delta > 0:
            delta = -delta
        return cls(
            op="DEMOTE",
            target_id=target_id,
            score_delta=float(delta),
            source=source,
            reflection_text=reflection_text,
        )

    @classmethod
    def tag(
        cls,
        target_id: str,
        *,
        tags: Optional[List[str]] = None,
        risk_tags: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        source: str = "",
    ) -> "MemoryUpdate":
        return cls(
            op="TAG",
            target_id=target_id,
            tags_to_add=list(tags or []),
            risk_tags_to_add=list(risk_tags or []),
            keywords_to_add=list(keywords or []),
            source=source,
        )

    @classmethod
    def deactivate(
        cls,
        target_id: str,
        *,
        reason: str = "",
        source: str = "",
    ) -> "MemoryUpdate":
        return cls(
            op="DEACTIVATE",
            target_id=target_id,
            reflection_text=reason,
            source=source,
        )

    @classmethod
    def consolidate(
        cls,
        template: Dict[str, Any],
        *,
        source_note_ids: Optional[List[str]] = None,
        source: str = "consolidate",
    ) -> "MemoryUpdate":
        exp_id = str(template.get("experience_id") or "").strip()
        if not exp_id:
            raise ValueError("template must carry a non-empty experience_id")
        return cls(
            op="CONSOLIDATE",
            target_id=exp_id,
            experience_template=dict(template),
            source_note_ids=list(source_note_ids or template.get("source_note_ids") or []),
            source=source,
        )
