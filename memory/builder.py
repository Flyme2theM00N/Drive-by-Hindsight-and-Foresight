"""Build driving memory notes from structured and textual scene sources."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from memory.schema import DrivingMemoryNote, ExpertObject
from memory.text_parser import derive_risk_tags, parse_sample
from memory.omnidrive_loader import (
    DEFAULT_RATIONALE_CHARS,
    parse_omnidrive_entry,
)

EXPERT_REASONING_MAX_CHARS = 2000


def _extract_hermes_current_summary(
    hermes_json: Dict[str, Any],
) -> str:
    """Extract the current-scene caption from a BEV scene description JSON payload."""
    desc = hermes_json.get("desc")
    if isinstance(desc, list) and desc:
        first = desc[0]
        if isinstance(first, dict):
            return str(first.get("answer") or first.get("text") or "").strip()
        if isinstance(first, str):
            return first.strip()
    elif isinstance(desc, str):
        return desc.strip()

    for key in ("current_summary", "scene_description", "summary"):
        val = hermes_json.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _truncate_reasoning(text: str, max_chars: int = EXPERT_REASONING_MAX_CHARS) -> str:
    if not text:
        return ""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _expert_evidence_from_text(
    text_evidence: List[Dict[str, Any]],
    max_objects: int = 8,
) -> List[ExpertObject]:
    out: List[ExpertObject] = []
    for ev in text_evidence[:max_objects]:
        out.append(
            ExpertObject(
                category=str(ev.get("category", "")),
                position=list(ev.get("position", []))[:2],
            )
        )
    return out


@dataclass
class MemoryBuilder:
    """Convert OmniDrive and BEV scene records into a ``DrivingMemoryNote``.

    Stateless; create once and call ``build_one`` per sample.
    """

    split: str = ""
    max_evidence_objects: int = 8

    def build_one(
        self,
        sample_token: str,
        omnidrive_entry: Optional[Dict[str, Any]] = None,
        hermes_json: Optional[Dict[str, Any]] = None,
        scene_record: Optional[Dict[str, Any]] = None,
        scene_token: str = "",
    ) -> DrivingMemoryNote:
        if not scene_token and scene_record:
            scene_token = str(scene_record.get("scene_token", ""))

        note = DrivingMemoryNote(
            sample_token=sample_token,
            scene_token=scene_token,
            split=self.split,
            source="omnidrive",
        )

        parsed: Dict[str, Any] = {}
        record_scene_fallback = ""
        record_reasoning_fallback = ""
        record_rationale_fallback = ""
        if scene_record is not None:
            parsed = parse_sample(scene_record)
            record_scene_fallback = parsed.get("scene_description", "")
            note.ego_action = parsed["ego_action"]
            note.risk_tags = list(parsed["risk_tags"])
            note.expert_decision = parsed.get("plan_raw", "")

            raw_reasoning = (
                str(scene_record.get("reasoning", ""))
                or str(scene_record.get("chain_of_thoughts", ""))
            )
            record_reasoning_fallback = _truncate_reasoning(raw_reasoning)
            record_rationale_fallback = parsed.get("expert_rationale_summary", "")

        omni_desc = str((omnidrive_entry or {}).get("description", "")).strip()
        if hermes_json is not None:
            note.scene_description = _extract_hermes_current_summary(hermes_json)
        elif omni_desc:
            note.scene_description = omni_desc
        else:
            note.scene_description = record_scene_fallback

        omni_fields = parse_omnidrive_entry(
            omnidrive_entry,
            rationale_max_chars=DEFAULT_RATIONALE_CHARS,
        )
        if omni_fields["expert_reasoning"]:
            note.expert_reasoning = omni_fields["expert_reasoning"]
            note.expert_rationale_summary = omni_fields["expert_rationale_summary"]
        else:
            note.expert_reasoning = record_reasoning_fallback
            note.expert_rationale_summary = record_rationale_fallback

        if not note.risk_tags:
            combined_text = " ".join(
                part for part in (note.scene_description, note.expert_reasoning) if part
            )
            note.risk_tags = derive_risk_tags(combined_text)

        if parsed:
            note.expert_evidence = _expert_evidence_from_text(
                list(parsed.get("text_evidence", [])),
                max_objects=self.max_evidence_objects,
            )

        return note

    def build_many(
        self,
        sample_tokens: Sequence[str],
        omnidrive_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
        hermes_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
        scene_records: Optional[Dict[str, Dict[str, Any]]] = None,
        scene_token_lookup: Optional[Dict[str, str]] = None,
    ) -> List[DrivingMemoryNote]:
        notes: List[DrivingMemoryNote] = []
        for token in sample_tokens:
            omni_entry = omnidrive_lookup.get(token) if omnidrive_lookup else None
            hermes_blob = hermes_lookup.get(token) if hermes_lookup else None
            record = scene_records.get(token) if scene_records else None
            stoken = scene_token_lookup.get(token, "") if scene_token_lookup else ""
            notes.append(
                self.build_one(
                    sample_token=token,
                    omnidrive_entry=omni_entry,
                    hermes_json=hermes_blob,
                    scene_record=record,
                    scene_token=stoken,
                )
            )
        return notes


def load_hermes_json(hermes_dir: str | Path, sample_token: str) -> Optional[Dict[str, Any]]:
    p = Path(hermes_dir) / f"{sample_token}.json"
    if not p.is_file():
        return None
    with open(p, "r") as f:
        return json.load(f)
