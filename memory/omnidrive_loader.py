"""Load and parse scene descriptions and action rationales from OmniDrive records."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional


_RE_BULLET = re.compile(r"^\s*[-*\u2022]\s*(.+?)\s*$")
DEFAULT_RATIONALE_CHARS = 240


def load_omnidrive_entry(
    omnidrive_dir: str | Path,
    sample_token: str,
) -> Optional[Dict[str, str]]:
    """Load a single OmniDrive desc record.

    Parameters
    ----------
    omnidrive_dir
        Directory containing ``<sample_token>.json`` files.
    sample_token
        nuScenes sample token.

    Returns
    -------
    dict or None
        ``{"description": str, "action": str}`` with both keys present
        as strings (possibly empty). ``None`` if the JSON file does not
        exist.
    """
    p = Path(omnidrive_dir) / f"{sample_token}.json"
    if not p.is_file():
        return None
    try:
        with open(p, "r") as f:
            raw = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(raw, dict):
        return None
    return {
        "description": str(raw.get("description", "")).strip(),
        "action":      str(raw.get("action", "")).strip(),
    }


def _split_action_text(action: str) -> tuple[str, List[str]]:
    """Split OmniDrive ``action`` into (suggestion, bullets).

    The first non-bullet block (a single sentence/paragraph that
    typically reads "the vehicle should ...") is treated as the
    suggestion; subsequent ``-`` / ``*`` / ``•`` lines are bullets.

    If no bullet markers are found, ``bullets`` is empty and the entire
    text falls into ``suggestion``.
    """
    if not action:
        return "", []

    suggestion_lines: List[str] = []
    bullets: List[str] = []
    seen_bullet = False

    for raw_line in action.splitlines():
        if not raw_line.strip():
            continue
        m = _RE_BULLET.match(raw_line)
        if m:
            seen_bullet = True
            bullet_text = m.group(1).strip()
            if bullet_text:
                bullets.append(bullet_text)
        elif not seen_bullet:
            suggestion_lines.append(raw_line.strip())

    suggestion = " ".join(suggestion_lines).strip()
    return suggestion, bullets


def parse_omnidrive_action(
    action: str,
    *,
    max_chars: int = DEFAULT_RATIONALE_CHARS,
) -> str:
    """Build a compact rationale from the action field.

    Separate the initial suggestion from the bullet rationales. Use the bullets
    when available, otherwise fall back to the suggestion. Normalize whitespace
    and truncate the result to ``max_chars``."""
    if not action:
        return ""

    suggestion, bullets = _split_action_text(action)

    if bullets:
        body = " ".join(bullets)
    else:
        body = suggestion

    body = re.sub(r"\s+", " ", body).strip()
    if len(body) > max_chars:
        body = body[: max_chars - 1].rstrip() + "\u2026"
    return body


def parse_omnidrive_entry(
    entry: Optional[Dict[str, Any]],
    *,
    rationale_max_chars: int = DEFAULT_RATIONALE_CHARS,
) -> Dict[str, str]:
    """Return builder-ready full reasoning and compact rationale fields.

    The complete action text is retained as ``expert_reasoning``. The compact
    summary is produced by ``parse_omnidrive_action``."""
    if not entry:
        return {"expert_reasoning": "", "expert_rationale_summary": ""}
    action = str(entry.get("action", "")).strip()
    return {
        "expert_reasoning":         action,
        "expert_rationale_summary": parse_omnidrive_action(
            action, max_chars=rationale_max_chars
        ),
    }
