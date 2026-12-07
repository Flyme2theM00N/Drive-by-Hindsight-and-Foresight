"""Scene-level short-term memory (STM) schema."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Optional


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if is_dataclass(value):
        return {k: _jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


@dataclass
class Provenance:
    source: str
    sample_token: str = ""
    timestamp: Optional[float] = None
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Provenance":
        return cls(
            source=str(data.get("source", "")),
            sample_token=str(data.get("sample_token", "")),
            timestamp=data.get("timestamp"),
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass
class EgoNode:
    sample_token: str = ""
    timestamp: Optional[float] = None
    velocity: List[float] = field(default_factory=list)
    acceleration: List[float] = field(default_factory=list)
    yaw_rate: Optional[float] = None
    heading_speed: Optional[float] = None
    steering: Optional[float] = None
    mission_goal: str = ""
    history_traj: List[List[float]] = field(default_factory=list)
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EgoNode":
        prov = data.get("provenance") or {}
        return cls(
            sample_token=str(data.get("sample_token", "")),
            timestamp=data.get("timestamp"),
            velocity=list(data.get("velocity", []) or []),
            acceleration=list(data.get("acceleration", []) or []),
            yaw_rate=data.get("yaw_rate"),
            heading_speed=data.get("heading_speed"),
            steering=data.get("steering"),
            mission_goal=str(data.get("mission_goal", "")),
            history_traj=list(data.get("history_traj", []) or []),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class ObjectNode:
    object_id: str
    category: str
    position_xy: List[float] = field(default_factory=list)
    bbox_size: List[float] = field(default_factory=list)
    distance: Optional[float] = None
    distance_band: str = ""
    bearing_sector: str = ""
    future_traj: List[List[float]] = field(default_factory=list)
    motion_trend: str = "stationary_or_uncertain"
    last_seen_sample_token: str = ""
    ttl: int = 3
    stale: bool = False
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ObjectNode":
        prov = data.get("provenance") or {}
        return cls(
            object_id=str(data.get("object_id", "")),
            category=str(data.get("category", "")),
            position_xy=list(data.get("position_xy", []) or []),
            bbox_size=list(data.get("bbox_size", []) or []),
            distance=data.get("distance"),
            distance_band=str(data.get("distance_band", "")),
            bearing_sector=str(data.get("bearing_sector", "")),
            future_traj=list(data.get("future_traj", []) or []),
            motion_trend=str(data.get("motion_trend", "stationary_or_uncertain")),
            last_seen_sample_token=str(data.get("last_seen_sample_token", "")),
            ttl=int(data.get("ttl", 3)),
            stale=bool(data.get("stale", False)),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class MapElementNode:
    element_id: str
    element_type: str
    position_or_distance: Any = None
    lane_category: List[str] = field(default_factory=list)
    probability: Any = None
    relation_to_ego: str = ""
    source_tool: str = ""
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MapElementNode":
        prov = data.get("provenance") or {}
        return cls(
            element_id=str(data.get("element_id", "")),
            element_type=str(data.get("element_type", "")),
            position_or_distance=data.get("position_or_distance"),
            lane_category=list(data.get("lane_category", []) or []),
            probability=data.get("probability"),
            relation_to_ego=str(data.get("relation_to_ego", "")),
            source_tool=str(data.get("source_tool", "")),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class OccupancyNode:
    node_id: str
    location_xy: List[float]
    timestep: int
    occupied: bool
    score: Optional[float] = None
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OccupancyNode":
        prov = data.get("provenance") or {}
        return cls(
            node_id=str(data.get("node_id", "")),
            location_xy=list(data.get("location_xy", []) or []),
            timestep=int(data.get("timestep", 0)),
            occupied=bool(data.get("occupied", False)),
            score=data.get("score"),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class RelationEdge:
    src_id: str
    dst_id: str
    edge_type: str
    numeric: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    confidence: float = 1.0
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RelationEdge":
        prov = data.get("provenance") or {}
        return cls(
            src_id=str(data.get("src_id", "")),
            dst_id=str(data.get("dst_id", "")),
            edge_type=str(data.get("edge_type", "")),
            numeric=dict(data.get("numeric", {}) or {}),
            description=str(data.get("description", "")),
            confidence=float(data.get("confidence", 1.0)),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class EventNode:
    event_id: str
    event_type: str
    involved_objects: List[str] = field(default_factory=list)
    involved_map_elements: List[str] = field(default_factory=list)
    score: float = 0.0
    text_summary: str = ""
    provenance: Provenance = field(default_factory=lambda: Provenance(source=""))

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EventNode":
        prov = data.get("provenance") or {}
        return cls(
            event_id=str(data.get("event_id", "")),
            event_type=str(data.get("event_type", "")),
            involved_objects=list(data.get("involved_objects", []) or []),
            involved_map_elements=list(data.get("involved_map_elements", []) or []),
            score=float(data.get("score", 0.0)),
            text_summary=str(data.get("text_summary", "")),
            provenance=Provenance.from_dict(prov),
        )


@dataclass
class WorkingMemorySnapshot:
    scene_token: str
    sample_token: str
    text_summary: str
    structured_data: Dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    omitted_counts: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkingMemorySnapshot":
        return cls(
            scene_token=str(data.get("scene_token", "")),
            sample_token=str(data.get("sample_token", "")),
            text_summary=str(data.get("text_summary", "")),
            structured_data=dict(data.get("structured_data", {}) or {}),
            truncated=bool(data.get("truncated", False)),
            omitted_counts=dict(data.get("omitted_counts", {}) or {}),
        )


@dataclass
class SceneWorkingMemory:
    scene_token: str
    ego: Optional[EgoNode] = None
    objects: Dict[str, ObjectNode] = field(default_factory=dict)
    map_elements: Dict[str, MapElementNode] = field(default_factory=dict)
    occupancies: Dict[str, OccupancyNode] = field(default_factory=dict)
    edges: List[RelationEdge] = field(default_factory=list)
    events: Dict[str, EventNode] = field(default_factory=dict)
    revision_notes: List[str] = field(default_factory=list)
    view_evidence: Dict[str, List[str]] = field(default_factory=dict)
    adjacent_sample_tokens: List[str] = field(default_factory=list)
    read_only: bool = True

    def freeze(self) -> None:
        """Mark STM read-only for the remainder of the reasoning episode."""
        self.read_only = True

    def reset_for_scene(self, scene_token: str) -> None:
        self.scene_token = scene_token
        self.ego = None
        self.objects.clear()
        self.map_elements.clear()
        self.occupancies.clear()
        self.edges.clear()
        self.events.clear()
        self.revision_notes.clear()
        self.view_evidence.clear()
        self.adjacent_sample_tokens.clear()
        self.read_only = False

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneWorkingMemory":
        memory = cls(scene_token=str(data.get("scene_token", "")))
        if data.get("ego"):
            memory.ego = EgoNode.from_dict(data["ego"])
        memory.objects = {
            str(k): ObjectNode.from_dict(v)
            for k, v in (data.get("objects") or {}).items()
        }
        memory.map_elements = {
            str(k): MapElementNode.from_dict(v)
            for k, v in (data.get("map_elements") or {}).items()
        }
        memory.occupancies = {
            str(k): OccupancyNode.from_dict(v)
            for k, v in (data.get("occupancies") or {}).items()
        }
        memory.edges = [
            RelationEdge.from_dict(v) for v in (data.get("edges") or [])
        ]
        memory.events = {
            str(k): EventNode.from_dict(v)
            for k, v in (data.get("events") or {}).items()
        }
        memory.revision_notes = list(data.get("revision_notes", []) or [])
        memory.view_evidence = {
            str(k): [str(x) for x in (v or [])]
            for k, v in (data.get("view_evidence") or {}).items()
        }
        memory.adjacent_sample_tokens = list(data.get("adjacent_sample_tokens", []) or [])
        memory.read_only = bool(data.get("read_only", True))
        return memory


__all__ = [
    "EgoNode",
    "EventNode",
    "MapElementNode",
    "ObjectNode",
    "OccupancyNode",
    "Provenance",
    "RelationEdge",
    "SceneWorkingMemory",
    "WorkingMemorySnapshot",
]
