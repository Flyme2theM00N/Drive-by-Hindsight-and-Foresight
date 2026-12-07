"""Text parsing helpers for driving actions, notable objects, risks, and rationales."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple


_RE_VEL = re.compile(r"Velocity \(vx,vy\):\s*\(([-0-9.]+),\s*([-0-9.]+)\)")
_RE_DETECT = re.compile(
    r"object type:\s*([a-zA-Z_]+),\s*object id:\s*([0-9A-Za-z_-]+),"
    r"\s*position:\s*\(([-0-9.]+),\s*([-0-9.]+)\)"
    r"(?:,\s*size:\s*\(([-0-9.]+),\s*([-0-9.]+)\))?"
)
_RE_DRIVE_PLAN = re.compile(r"Driving Plan:\s*(.+)")
_RE_NOTABLE = re.compile(r"-\s*Notable Objects:\s*(.+)")
_RE_OBJ_ID = re.compile(r"object id:\s*([0-9A-Za-z_-]+)", re.IGNORECASE)
_RE_NOTABLE_OBJ = re.compile(
    r"([a-zA-Z_]+)\s+at\s*\(\s*([-0-9.]+)\s*,\s*([-0-9.]+)\s*\)"
)

_ACTION_RULES = [
    ("CHANGE LANE TO LEFT",     "lane_change_left"),
    ("LANE CHANGE LEFT",        "lane_change_left"),
    ("CHANGE LANE TO RIGHT",    "lane_change_right"),
    ("LANE CHANGE RIGHT",       "lane_change_right"),
    ("TURN LEFT",               "left_turn"),
    ("TURN RIGHT",              "right_turn"),
    ("DECELERATION TO ZERO",    "stop"),
    ("STOP",                    "stop"),
    ("DECELERATION",            "decelerate"),
    ("ACCELERATION",            "accelerate"),
    ("CONSTANT SPEED",          "keep_straight"),
    ("MOVE FORWARD",            "keep_straight"),
]

_RISK_KEYWORDS: Dict[str, List[str]] = {
    "pedestrian_present":   ["pedestrian", "person", "walker", "jogger"],
    "cyclist_present":      ["cyclist", "bicycle", "bike"],
    "truck_present":        ["truck", "trailer", "bus"],
    "construction_zone":    ["construction", "cone", "barrier"],
    "stationary_traffic":   ["stop", "stopped", "queue", "queuing", "congested"],
    "high_speed":           ["highway", "fast"],
}


def _safe_float(s: str) -> float:
    try:
        return float(s)
    except (TypeError, ValueError):
        return 0.0


def _parse_perception_objects(perception_text: str) -> List[Dict[str, Any]]:
    """Return list of {name, id, position} from structured perception text.

    Used as a text fallback for ``expert_evidence`` and to seed
    ``build_scene_description``.
    """
    if not perception_text:
        return []
    by_id: Dict[str, Dict[str, Any]] = {}
    for m in _RE_DETECT.finditer(perception_text):
        cat, oid, x, y, _sx, _sy = m.groups()
        by_id[oid] = {
            "name": cat,
            "id": oid,
            "position": [_safe_float(x), _safe_float(y)],
        }
    return list(by_id.values())


def parse_driving_plan(reasoning: str) -> Tuple[str, str]:
    """Return ``(raw_plan_text, normalised_action_label)``.

    Empty raw / empty label when no ``Driving Plan:`` line is found.
    """
    if not reasoning:
        return "", ""
    raw = ""
    if (m := _RE_DRIVE_PLAN.search(reasoning)):
        raw = m.group(1).strip()
    upper = raw.upper()
    for needle, label in _ACTION_RULES:
        if needle in upper:
            return raw, label
    return raw, ""


def parse_notable_objects(reasoning: str) -> List[str]:
    """Extract ``Notable Objects:`` blocks (one entry per occurrence)."""
    if not reasoning:
        return []
    out: List[str] = []
    for m in _RE_NOTABLE.finditer(reasoning):
        text = m.group(1).strip()
        if text and text.lower() != "none":
            out.append(text)
    return out


def extract_expert_evidence_objects(
    notable_objects_texts: List[str],
    perception_objects: Optional[List[Dict[str, Any]]] = None,
    pos_tol: float = 0.5,
) -> List[Dict[str, Any]]:
    """Text-only fallback for ``DrivingMemoryNote.expert_evidence`` when
    structured object annotations aren't available.

    Returns a list of ``{category, position[2,]}`` dicts (best-effort).
    Two formats are recognised:

    1. ``<category> at (x,y)`` from teacher's Notable Objects block.
    2. Lone ``object id: <id>`` is matched to ``perception_objects`` so we
       can recover its category + position.

    De-duplicated by (category, rounded position).
    """
    out: List[Dict[str, Any]] = []
    seen: set = set()
    perception_objects = perception_objects or []
    by_id = {str(o.get("id", "")): o for o in perception_objects}

    def _add(cat: str, pos: List[float]) -> None:
        if not cat:
            return
        key = (cat, round(pos[0], 1), round(pos[1], 1)) if pos else (cat,)
        if key in seen:
            return
        seen.add(key)
        out.append({"category": cat, "position": pos})

    for text in notable_objects_texts:
        for m in _RE_NOTABLE_OBJ.finditer(text):
            cat = m.group(1).lower()
            x, y = _safe_float(m.group(2)), _safe_float(m.group(3))
            _add(cat, [x, y])

        for m in _RE_OBJ_ID.finditer(text):
            obj = by_id.get(m.group(1))
            if obj:
                _add(
                    str(obj.get("name", "")).lower(),
                    list(obj.get("position", []))[:2],
                )

    return out


def derive_risk_tags(text: str) -> List[str]:
    """Return matching risk-tag labels (sorted, deduped)."""
    if not text:
        return []
    lower = text.lower()
    tags: List[str] = []
    for tag, kws in _RISK_KEYWORDS.items():
        if any(kw in lower for kw in kws):
            tags.append(tag)
    return sorted(set(tags))


def build_scene_description(
    sample: Dict[str, Any],
    notable_objects: List[str],
    risk_tags: List[str],
) -> str:
    """Produce a 1–3 sentence natural-language scene description.

    Pure best-effort string assembly; never fails on missing fields.
    """
    ego_text = str(sample.get("ego", ""))
    speed_kmh = 0.0
    if (m := _RE_VEL.search(ego_text)):
        vx = _safe_float(m.group(1))
        vy = _safe_float(m.group(2))
        speed = (vx * vx + vy * vy) ** 0.5
        speed_kmh = speed * 3.6 * 0.5

    bits: List[str] = []
    if speed_kmh < 1.0:
        bits.append("Ego is stopped")
    elif speed_kmh < 15:
        bits.append(f"Ego moving slowly (~{speed_kmh:.0f} km/h)")
    elif speed_kmh < 50:
        bits.append(f"Ego at urban speed (~{speed_kmh:.0f} km/h)")
    else:
        bits.append(f"Ego at high speed (~{speed_kmh:.0f} km/h)")

    objs = _parse_perception_objects(str(sample.get("perception", "")))
    if objs:
        cats = [o["name"] for o in objs[:3]]
        bits.append(f"nearby: {', '.join(cats)}")
    else:
        bits.append("clear surroundings")

    if notable_objects:
        bits.append("notable: " + " | ".join(notable_objects[:2]))
    if risk_tags:
        bits.append("risks: " + ", ".join(risk_tags))

    return ". ".join(bits) + "."


_RE_NOTABLE_BLOCK = re.compile(
    r"-\s*Notable Objects:\s*(?P<no>.*?)(?=(?:\n\s*-\s*Potential\s+Effects|$))",
    re.DOTALL | re.IGNORECASE,
)
_RE_EFFECT_BLOCK = re.compile(
    r"-\s*Potential\s+Effects:\s*(?P<eff>.*?)(?=(?:\n\s*(?:-\s*Driving\s+Plan|Meta\s+Action)|$))",
    re.DOTALL | re.IGNORECASE,
)
_RE_PLAN_OR_AFTER = re.compile(
    r"\b(?:Driving\s+Plan|Meta\s+Action)\b.*",
    re.DOTALL | re.IGNORECASE,
)


def summarize_expert_rationale(reasoning: str, max_chars: int = 240) -> str:
    """Distil a *short* (≤``max_chars``), answer-free rationale from raw
    teacher reasoning.

    Strategy:
      1. Strip everything from ``Driving Plan`` / ``Meta Action`` onward.
      2. Pull the ``Notable Objects`` and ``Potential Effects`` blocks.
      3. Concatenate, collapse whitespace, truncate.
      4. Fall back to the first non-empty paragraph if the structured
         blocks are absent.

    Safe to expose in *inference* mode: tells the agent what the teacher
    paid attention to and what could go wrong, without revealing the final
    decision.
    """
    if not reasoning:
        return ""

    text = _RE_PLAN_OR_AFTER.sub("", reasoning).strip()

    notable = ""
    eff = ""
    if (m_no := _RE_NOTABLE_BLOCK.search(text)):
        notable = re.sub(r"\s+", " ", m_no.group("no")).strip(" -:;,")
    if (m_eff := _RE_EFFECT_BLOCK.search(text)):
        eff = re.sub(r"\s+", " ", m_eff.group("eff")).strip(" -:;,")

    pieces: List[str] = []
    if notable:
        pieces.append(f"Notable: {notable}")
    if eff:
        pieces.append(f"Effects: {eff}")

    if not pieces:
        for line in text.splitlines():
            line = line.strip(" -*\t")
            if line and "driving plan" not in line.lower():
                pieces.append(line)
                break

    out = " | ".join(pieces) if pieces else re.sub(r"\s+", " ", text).strip()
    if len(out) > max_chars:
        out = out[: max_chars - 1].rstrip() + "…"
    return out


def parse_sample(sample: Dict[str, Any]) -> Dict[str, Any]:
    """Parse one structured driving scene sample into memory fields.

    Returned keys::

        scene_description           str
        ego_action                  normalised label (e.g. "lane_change_left")
        plan_raw                    str
        risk_tags                   list[str]
        expert_rationale_summary    str  (≤240 chars, answer-free)
        notable_objects             list[str]   # used internally / fallback
        text_evidence               list[{category, position}]
    """
    ego_text = str(sample.get("ego", ""))
    perception_text = str(sample.get("perception", ""))
    reasoning = (
        str(sample.get("reasoning", ""))
        or str(sample.get("chain_of_thoughts", ""))
    )
    commonsense = str(sample.get("commonsense", ""))

    plan_raw, ego_action = parse_driving_plan(reasoning)
    notable_objects = parse_notable_objects(reasoning)
    perception_objs = _parse_perception_objects(perception_text)
    text_evidence = extract_expert_evidence_objects(notable_objects, perception_objs)

    full_text = " ".join([ego_text, perception_text, reasoning, commonsense])
    risk_tags = derive_risk_tags(full_text)

    scene_description = build_scene_description(sample, notable_objects, risk_tags)
    expert_rationale_summary = summarize_expert_rationale(reasoning, max_chars=240)

    return {
        "scene_description":        scene_description,
        "ego_action":               ego_action,
        "plan_raw":                 plan_raw,
        "risk_tags":                risk_tags,
        "expert_rationale_summary": expert_rationale_summary,
        "notable_objects":          notable_objects,
        "text_evidence":            text_evidence,
    }
