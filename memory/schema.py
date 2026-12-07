"""Data structures for cross-scene long-term driving memory entries."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ExpertObject:
    """A single object marked as decision-relevant for this frame.

    Only ``category`` and ``position`` go into model-visible text. All other
    fields are internal-only (kept for analytics / future extensions).
    """

    category: str = ""
    position: List[float] = field(default_factory=list)

    instance_token: str = ""
    tier: str = ""
    critical_score: float = 0.0

    @classmethod
    def from_dict(cls, obj: Dict[str, Any]) -> "ExpertObject":
        """Build from a structured object annotation dictionary."""
        center = obj.get("position") or obj.get("center_ego") or []
        if isinstance(center, (list, tuple)) and len(center) >= 2:
            pos = [float(center[0]), float(center[1])]
        else:
            pos = []
        return cls(
            category=str(obj.get("category", "")),
            position=pos,
            instance_token=str(obj.get("instance_token", "")),
            tier=str(obj.get("tier", "")),
            critical_score=float(obj.get("critical_score", 0.0)),
        )


@dataclass
class DrivingMemoryNote:
    """A single episodic memory entry for autonomous driving.

    Retrieval uses semantic similarity (SBERT cosine similarity) plus
    structural filters (``risk_tags`` / ``ego_action`` / anti-leak
    ``exclude_scene_token``).
    """

    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    sample_token: str = ""
    scene_token: str = ""

    scene_description: str = ""
    applicable_conditions: Dict[str, Any] = field(default_factory=dict)
    ego_action: str = ""
    risk_tags: List[str] = field(default_factory=list)
    expert_evidence: List[ExpertObject] = field(default_factory=list)
    successful_patterns: List[str] = field(default_factory=list)
    tool_strategy: List[Dict[str, Any]] = field(default_factory=list)

    expert_decision: str = ""
    expert_rationale_summary: str = ""
    expert_reasoning: str = ""

    links: List[str] = field(default_factory=list)
    importance_score: float = 1.0
    active: bool = True
    parent_id: str = ""
    evolution_history: List[Dict[str, Any]] = field(default_factory=list)

    source: str = "nuscenes"
    split: str = ""

    def to_retrieval_text(self) -> str:
        """Text used **only** for SBERT semantic embedding.

        Excludes identity, numerical fields, and *all* teacher answer fields
        (decision / reasoning) so that retrieval matches scene patterns
        rather than answer templates.
        """
        parts: List[str] = []
        if self.scene_description:
            parts.append(self.scene_description)
        if self.applicable_conditions:
            cond_str = ", ".join(
                f"{k}={v}" for k, v in self.applicable_conditions.items() if v
            )
            if cond_str:
                parts.append(f"Conditions: {cond_str}")
        if self.ego_action:
            parts.append(f"Action: {self.ego_action}")
        if self.risk_tags:
            parts.append(f"Risk: {', '.join(self.risk_tags)}")
        if self.successful_patterns:
            parts.append(f"Patterns: {', '.join(self.successful_patterns)}")
        if self.tool_strategy:
            tool_seqs = [
                " -> ".join(str(t) for t in s.get("tools", []))
                for s in self.tool_strategy[:2]
                if isinstance(s, dict) and s.get("tools")
            ]
            if tool_seqs:
                parts.append(f"Tools: {'; '.join(tool_seqs)}")
        if self.expert_evidence:
            cats: Dict[str, int] = {}
            for ev in self.expert_evidence:
                if not ev.category:
                    continue
                cats[ev.category] = cats.get(ev.category, 0) + 1
            if cats:
                parts.append(
                    "Notable: "
                    + ", ".join(f"{c}x{n}" if n > 1 else c for c, n in cats.items())
                )
        return " | ".join(parts) if parts else ""

    def to_reasoning_text(self, include_raw_reasoning: bool = False) -> str:
        parts: List[str] = []
        if self.scene_description:
            parts.append(self.scene_description)
        if self.risk_tags:
            parts.append(f"Risks: {', '.join(self.risk_tags)}")
        if self.expert_evidence:
            previews = []
            for ev in self.expert_evidence[:5]:
                if ev.category and ev.position and len(ev.position) >= 2:
                    previews.append(
                        f"{ev.category} at ({ev.position[0]:.1f},{ev.position[1]:.1f})"
                    )
                elif ev.category:
                    previews.append(ev.category)
            if previews:
                parts.append("Notable: " + "; ".join(previews))
        if self.expert_rationale_summary:
            parts.append(f"Why: {self.expert_rationale_summary}")
        if self.successful_patterns:
            parts.append(f"Patterns: {', '.join(self.successful_patterns)}")
        if self.tool_strategy:
            tool_seqs = [
                " -> ".join(s.get("tools", []))
                for s in self.tool_strategy[:2]
                if isinstance(s, dict) and s.get("tools")
            ]
            if tool_seqs:
                parts.append(f"Tools: {'; '.join(tool_seqs)}")
        if include_raw_reasoning and self.expert_reasoning:
            preview = self.expert_reasoning.replace("\n", " ").strip()
            parts.append(f"Reasoning: {preview}")
        return " | ".join(parts) if parts else ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DrivingMemoryNote":
        d = dict(d)
        for legacy in (
            "ego_behavior_summary", "keywords", "tags",
            "scene_type", "weather", "road_type", "goal_direction",
            "ego_state_vector", "goal", "ego_hist_traj", "ego_fut_traj",
            "key_objects", "num_objects",
            "expert_evidence_objects",
            "retrieval_count", "last_accessed", "context",
            "timestamp",
            "future_prior", "safety_priors",
            "safety_memory_text", "supporting_memory_ids",
        ):
            d.pop(legacy, None)

        evidence_raw = d.pop("expert_evidence", [])

        note = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        note.expert_evidence = [
            ExpertObject(**o) if isinstance(o, dict) else o for o in evidence_raw
        ]
        return note

    def to_training_prompt(self, include_raw_reasoning: bool = True) -> str:
        lines: List[str] = []
        header = f"[Memory {self.id[:8]}]"
        if self.ego_action:
            header += f" (action={self.ego_action})"
        lines.append(header)
        if self.scene_description:
            lines.append(f"  Scene: {self.scene_description}")
        if self.risk_tags:
            lines.append(f"  Risks: {', '.join(self.risk_tags)}")
        if self.expert_evidence:
            previews = []
            for ev in self.expert_evidence[:5]:
                if ev.position and len(ev.position) >= 2:
                    previews.append(
                        f"{ev.category}@({ev.position[0]:.1f},{ev.position[1]:.1f})"
                    )
                else:
                    previews.append(ev.category)
            lines.append(f"  Notable: {', '.join(previews)}")
        if self.expert_rationale_summary:
            lines.append(f"  Rationale: {self.expert_rationale_summary}")
        if self.expert_decision:
            lines.append(f"  Expert decision: {self.expert_decision}")
        if include_raw_reasoning and self.expert_reasoning:
            preview = self.expert_reasoning.replace("\n", " ").strip()
            if len(preview) > 220:
                preview = preview[:217] + "..."
            lines.append(f"  Expert reasoning: {preview}")
        return "\n".join(lines)

    def record_evolution(self, action: str, details: Dict[str, Any]) -> None:
        self.evolution_history.append({"action": action, "details": details})

