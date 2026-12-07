"""Snapshot builder for read-only scene-level short-term memory (STM)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from memory.working_schema import (
    MapElementNode,
    ObjectNode,
    RelationEdge,
    SceneWorkingMemory,
    WorkingMemorySnapshot,
)


DEFAULT_MAX_OBJECTS = 8
DEFAULT_MAX_EDGES = 12
DEFAULT_MAX_MAP_ELEMENTS = 6
DEFAULT_MAX_OCCUPANCIES = 6
DEFAULT_MAX_EVENTS = 6


def build_working_memory_snapshot(
    memory: SceneWorkingMemory,
    *,
    sample_token: str,
    focus: str = "general",
    limits: Optional[Dict[str, int]] = None,
) -> WorkingMemorySnapshot:
    limits = limits or {}
    max_objects = limits.get("objects", DEFAULT_MAX_OBJECTS)
    max_edges = limits.get("edges", DEFAULT_MAX_EDGES)
    max_map = limits.get("map_elements", DEFAULT_MAX_MAP_ELEMENTS)
    max_occ = limits.get("occupancies", DEFAULT_MAX_OCCUPANCIES)
    max_events = limits.get("events", DEFAULT_MAX_EVENTS)

    objects = _select_objects(memory, focus)[:max_objects]
    object_ids = {obj.object_id for obj in objects}
    edges = _select_edges(memory, object_ids, focus)[:max_edges]
    map_elements = _select_map_elements(memory, focus)[:max_map]
    occupancies = _select_occupancies(memory, focus)[:max_occ]
    events = _select_events(memory, object_ids)[:max_events]

    omitted = {
        "objects": max(0, len([o for o in memory.objects.values() if not o.stale]) - len(objects)),
        "edges": max(0, len(memory.edges) - len(edges)),
        "map_elements": max(0, len(memory.map_elements) - len(map_elements)),
        "occupancies": max(0, len(memory.occupancies) - len(occupancies)),
        "events": max(0, len(memory.events) - len(events)),
    }
    truncated = any(v > 0 for v in omitted.values())

    structured = {
        "ego": memory.ego.to_dict() if memory.ego else None,
        "objects": [obj.to_dict() for obj in objects],
        "edges": [edge.to_dict() for edge in edges],
        "map_elements": [node.to_dict() for node in map_elements],
        "occupancies": [node.to_dict() for node in occupancies],
        "events": [node.to_dict() for node in events],
        "revision_notes": list(memory.revision_notes[-5:]),
        "view_evidence": {
            str(view): [_short(note, 180) for note in notes[:3]]
            for view, notes in sorted((memory.view_evidence or {}).items())
        },
    }

    lines = _render_summary_lines(
        memory=memory,
        objects=objects,
        edges=edges,
        map_elements=map_elements,
        occupancies=occupancies,
        events=events,
        truncated=truncated,
        omitted=omitted,
    )
    return WorkingMemorySnapshot(
        scene_token=memory.scene_token,
        sample_token=sample_token,
        text_summary="\n".join(lines) if lines else "[STM] Empty scene prior.",
        structured_data=structured,
        truncated=truncated,
        omitted_counts=omitted,
    )


def _short(text: Any, max_chars: int = 96) -> str:
    value = " ".join(str(text or "").split())
    if len(value) > max_chars:
        return value[:max_chars] + "..."
    return value


def _select_objects(memory: SceneWorkingMemory, focus: str) -> List[ObjectNode]:
    _ = focus
    active = [obj for obj in memory.objects.values() if not obj.stale]
    return sorted(active, key=_object_priority, reverse=True)


def _object_priority(obj: ObjectNode) -> float:
    score = 0.0
    if obj.category == "pedestrian":
        score += 5.0
    elif obj.category in {"car", "truck", "bus", "trailer"}:
        score += 3.0
    elif obj.category in {"bicycle", "motorcycle"}:
        score += 3.5
    elif obj.category in {"traffic_cone", "barrier"}:
        score += 2.0
    if obj.motion_trend in {"approaching", "crossing_path"}:
        score += 2.0
    if obj.bearing_sector.startswith("front"):
        score += 1.5
    if obj.distance is not None:
        score += max(0.0, 3.0 - obj.distance / 10.0)
    return score


def _select_edges(
    memory: SceneWorkingMemory,
    object_ids: set[str],
    focus: str,
) -> List[RelationEdge]:
    out = []
    for edge in memory.edges:
        if edge.src_id == "ego" and edge.dst_id.startswith("object:"):
            if edge.dst_id.split(":", 1)[1] in object_ids:
                out.append(edge)
        elif edge.dst_id == "ego" and edge.src_id.startswith("object:"):
            if edge.src_id.split(":", 1)[1] in object_ids:
                out.append(edge)
        elif focus in {"map", "traffic_rule", "planning"}:
            out.append(edge)
    return sorted(out, key=lambda e: e.confidence, reverse=True)


def _select_map_elements(memory: SceneWorkingMemory, focus: str) -> List[MapElementNode]:
    nodes = list(memory.map_elements.values())
    if focus in {"map", "traffic_rule", "planning"}:
        return nodes
    return [n for n in nodes if n.element_type in {"ped_crossing", "drivable_probe"}]


def _select_occupancies(memory: SceneWorkingMemory, focus: str):
    nodes = list(memory.occupancies.values())
    if focus in {"planning", "prediction"}:
        return nodes
    return [n for n in nodes if n.occupied]


def _select_events(memory: SceneWorkingMemory, object_ids: set[str]):
    events = list(memory.events.values())
    filtered = [
        ev for ev in events if not ev.involved_objects or any(o in object_ids for o in ev.involved_objects)
    ]
    return sorted(filtered, key=lambda e: e.score, reverse=True)


def _render_summary_lines(
    *,
    memory: SceneWorkingMemory,
    objects: List[ObjectNode],
    edges: List[RelationEdge],
    map_elements: List[MapElementNode],
    occupancies: list,
    events: list,
    truncated: bool,
    omitted: Dict[str, int],
) -> List[str]:
    lines: List[str] = []
    if memory.ego:
        speed = memory.ego.heading_speed
        goal = memory.ego.mission_goal or "UNKNOWN"
        if speed is not None:
            lines.append(f"ego speed {speed:.1f}m/s goal {goal}")
        else:
            lines.append(f"ego goal {goal}")
    for obj in objects:
        dist = f"{obj.distance:.1f}m" if obj.distance is not None else "?m"
        lines.append(
            f"{obj.category}#{obj.object_id} {obj.bearing_sector or '?'} "
            f"{dist} {obj.motion_trend}"
        )
    for node in map_elements:
        if node.element_type == "ped_crossing":
            lines.append(f"map ped_crossing {node.position_or_distance}")
        elif node.element_type in {"lane_divider", "shoulder"}:
            lines.append(f"map {node.element_type} {node.position_or_distance}")
        elif node.element_type == "drivable_probe":
            lines.append(f"map drivable_probe {node.position_or_distance}")
        elif node.lane_category:
            lines.append(f"map lane_category {','.join(node.lane_category)}")
    for occ in occupancies:
        state = "occupied" if occ.occupied else "free"
        lines.append(f"occupancy {occ.location_xy} t{occ.timestep} {state}")
    for ev in events:
        lines.append(f"event {ev.event_type} score {ev.score:.2f}")
    for note in memory.revision_notes[-3:]:
        lines.append(f"note {note}")
    if truncated:
        nonzero = {k: v for k, v in omitted.items() if v}
        lines.append(f"truncated omitted={nonzero}")
    return lines


__all__ = ["build_working_memory_snapshot"]
