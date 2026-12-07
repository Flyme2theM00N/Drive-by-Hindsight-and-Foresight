"""Scene-level short-term memory (STM) builder from adjacent observations."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from memory.working_schema import (
    EgoNode,
    EventNode,
    ObjectNode,
    Provenance,
    RelationEdge,
    SceneWorkingMemory,
)


SAFETY_CRITICAL_CATEGORIES = {
    "pedestrian",
    "car",
    "truck",
    "bus",
    "trailer",
    "bicycle",
    "motorcycle",
    "traffic_cone",
    "barrier",
}


def distance_band(distance: float) -> str:
    if distance < 10.0:
        return "near"
    if distance <= 20.0:
        return "mid"
    return "far"


def bearing_sector(x: float, y: float) -> str:
    if y >= 0:
        if abs(x) <= 2.0:
            return "front"
        if x < -2.0:
            return "front_left"
        return "front_right"
    if abs(x) <= 2.0:
        return "rear"
    return "left" if x < 0 else "right"


def motion_from_future(position_xy: List[float], future_traj: List[List[float]]) -> str:
    if not position_xy or not future_traj:
        return "stationary_or_uncertain"
    cur = math.hypot(position_xy[0], position_xy[1])
    end = math.hypot(future_traj[-1][0], future_traj[-1][1])
    if end < cur - 1.0:
        return "approaching"
    if end > cur + 1.0:
        return "moving_away"
    if abs(future_traj[-1][0] - position_xy[0]) > 2.0 and position_xy[1] > 0:
        return "crossing_path"
    return "stationary_or_uncertain"


def make_object_edge(
    obj: ObjectNode,
    source: str,
    sample_token: str,
    timestamp: Optional[float] = None,
) -> RelationEdge:
    x = obj.position_xy[0] if obj.position_xy else 0.0
    y = obj.position_xy[1] if len(obj.position_xy) > 1 else 0.0
    return RelationEdge(
        src_id="ego",
        dst_id=f"object:{obj.object_id}",
        edge_type="relative_to_ego",
        numeric={
            "dx": x,
            "dy": y,
            "distance": obj.distance,
        },
        description=f"{obj.bearing_sector} {obj.distance_band}",
        confidence=obj.provenance.confidence,
        provenance=Provenance(source=source, sample_token=sample_token, timestamp=timestamp),
    )


class WorkingMemoryUpdater:
    """Build and refresh the read-only scene-level short-term memory M_s = (V, R).

    Following Sec. 3.2 & Appendix A.1, ``M_s`` is constructed from two adjacent
    observations ``(t-1, t)`` and remains read-only within a reasoning episode,
    refreshing only when the input scene advances.
    """

    def __init__(self, object_ttl: int = 3) -> None:
        self.object_ttl = object_ttl

    def build_from_adjacent_frames(
        self,
        memory: SceneWorkingMemory,
        *,
        scene_token: str,
        prev_sample_token: str,
        curr_sample_token: str,
        prev_description: str = "",
        curr_description: str = "",
        prev_attributes: Optional[Dict[str, Any]] = None,
        curr_attributes: Optional[Dict[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> SceneWorkingMemory:
        """Construct M_s = Phi_graph(d_{t-1}, d_t, n_{t-1}, n_t) (Eq. 2-3)
        and freeze it as a read-only scene prior for the reasoning episode."""
        memory.reset_for_scene(scene_token)
        memory.adjacent_sample_tokens = [
            tok for tok in (prev_sample_token, curr_sample_token) if tok
        ]

        if prev_description:
            memory.view_evidence["t-1"] = [prev_description.strip()]
        if curr_description:
            memory.view_evidence["t"] = [curr_description.strip()]

        for frame_tag, sample_tok, attrs in (
            ("t-1", prev_sample_token, prev_attributes or {}),
            ("t", curr_sample_token, curr_attributes or {}),
        ):
            if not attrs:
                continue
            ego_attr = attrs.get("ego")
            if isinstance(ego_attr, dict):
                memory.ego = EgoNode(
                    sample_token=sample_tok,
                    timestamp=timestamp,
                    velocity=list(ego_attr.get("velocity") or []),
                    acceleration=list(ego_attr.get("acceleration") or []),
                    yaw_rate=ego_attr.get("yaw_rate"),
                    heading_speed=ego_attr.get("heading_speed"),
                    steering=ego_attr.get("steering"),
                    mission_goal=str(ego_attr.get("mission_goal", "")),
                    history_traj=list(ego_attr.get("history_traj") or []),
                    provenance=Provenance(
                        source=f"bev_parser:{frame_tag}",
                        sample_token=sample_tok,
                        timestamp=timestamp,
                    ),
                )
            for idx, obj in enumerate(attrs.get("objects") or []):
                if not isinstance(obj, dict):
                    continue
                obj_id = str(obj.get("object_id") or f"{frame_tag}_{idx}")
                pos = [float(v) for v in (obj.get("position_xy") or [])[:2]]
                dist = float(obj["distance"]) if obj.get("distance") is not None else (
                    math.hypot(pos[0], pos[1]) if len(pos) >= 2 else None
                )
                prev_node = memory.objects.get(obj_id)
                motion = str(obj.get("motion_trend") or obj.get("motion_state") or "")
                if not motion and prev_node is not None and len(pos) >= 2:
                    motion = _motion_from_prev(prev_node, pos)
                node = ObjectNode(
                    object_id=obj_id,
                    category=str(obj.get("category", "unknown")).lower(),
                    position_xy=pos,
                    bbox_size=[float(v) for v in (obj.get("bbox_size") or obj.get("size_xy") or [])[:2]],
                    distance=dist,
                    distance_band=str(obj.get("distance_band") or (distance_band(dist) if dist is not None else "")),
                    bearing_sector=str(obj.get("bearing_sector") or (bearing_sector(pos[0], pos[1]) if len(pos) >= 2 else "")),
                    motion_trend=motion or "stationary_or_uncertain",
                    last_seen_sample_token=sample_tok,
                    ttl=self.object_ttl,
                    stale=False,
                    provenance=Provenance(
                        source=f"bev_parser:{frame_tag}",
                        sample_token=sample_tok,
                        timestamp=timestamp,
                    ),
                )
                memory.objects[obj_id] = node
                if prev_node is not None and frame_tag == "t":
                    memory.edges.append(
                        RelationEdge(
                            src_id=f"object:{obj_id}@{prev_sample_token or 't-1'}",
                            dst_id=f"object:{obj_id}@{sample_tok or 't'}",
                            edge_type="temporal_transition",
                            description=node.motion_trend,
                            provenance=Provenance(
                                source="bev_parser:temporal",
                                sample_token=sample_tok,
                                timestamp=timestamp,
                            ),
                        )
                    )

        for node in memory.objects.values():
            memory.edges.append(
                make_object_edge(
                    node,
                    source="bev_parser",
                    sample_token=curr_sample_token,
                    timestamp=timestamp,
                )
            )
        self.derive_events(memory, sample_token=curr_sample_token, timestamp=timestamp)
        memory.freeze()
        return memory

    def derive_events(
        self,
        memory: SceneWorkingMemory,
        *,
        sample_token: str,
        timestamp: Optional[float] = None,
    ) -> None:
        for obj in memory.objects.values():
            if obj.stale:
                continue
            event_type = ""
            score = 0.0
            if obj.category == "pedestrian" and obj.distance is not None and obj.distance < 20:
                event_type = "pedestrian_crossing_risk" if obj.motion_trend == "crossing_path" else "pedestrian_near_ego"
                score = 1.0 / max(obj.distance, 1.0)
            elif obj.bearing_sector == "front" and obj.distance is not None and obj.distance < 12:
                event_type = "front_vehicle_following"
                score = 1.0 / max(obj.distance, 1.0)
            if not event_type:
                continue
            event_id = f"event:{event_type}:{obj.object_id}"
            memory.events[event_id] = EventNode(
                event_id=event_id,
                event_type=event_type,
                involved_objects=[obj.object_id],
                score=score,
                text_summary=f"{event_type} involving {obj.category}#{obj.object_id}",
                provenance=Provenance(source="stm_rules", sample_token=sample_token, timestamp=timestamp, confidence=0.7),
            )


def _motion_from_prev(prev: ObjectNode, position_xy: List[float]) -> str:
    old = prev.distance if prev.distance is not None else math.hypot(*prev.position_xy[:2])
    new = math.hypot(position_xy[0], position_xy[1])
    if new < old - 0.5:
        return "approaching"
    if new > old + 0.5:
        return "moving_away"
    return motion_from_future(position_xy, prev.future_traj)


__all__ = [
    "SAFETY_CRITICAL_CATEGORIES",
    "WorkingMemoryUpdater",
    "bearing_sector",
    "distance_band",
    "motion_from_future",
]
