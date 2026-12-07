"""In-memory and JSONL storage for scene-level working memory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Optional

from memory.working_schema import SceneWorkingMemory, WorkingMemorySnapshot


class SceneWorkingMemoryStore:
    """Keep live working-memory states keyed by scene token."""

    def __init__(self) -> None:
        self._states: Dict[str, SceneWorkingMemory] = {}
        self._current_scene: Optional[str] = None

    @property
    def current_scene(self) -> Optional[str]:
        return self._current_scene

    def get(self, scene_token: str) -> SceneWorkingMemory:
        if scene_token not in self._states:
            self._states[scene_token] = SceneWorkingMemory(scene_token=scene_token)
        self._current_scene = scene_token
        return self._states[scene_token]

    def reset(self, scene_token: Optional[str] = None) -> None:
        if scene_token is None:
            self._states.clear()
            self._current_scene = None
            return
        self._states[scene_token] = SceneWorkingMemory(scene_token=scene_token)
        self._current_scene = scene_token

    def iter_states(self) -> Iterable[SceneWorkingMemory]:
        return self._states.values()

    def to_dict(self) -> Dict[str, dict]:
        return {scene: state.to_dict() for scene, state in self._states.items()}

    @classmethod
    def from_dict(cls, data: Dict[str, dict]) -> "SceneWorkingMemoryStore":
        store = cls()
        store._states = {
            str(scene): SceneWorkingMemory.from_dict(state)
            for scene, state in data.items()
        }
        return store


class WorkingMemorySnapshotStore:
    """Append/read JSONL snapshots for audit and reproducibility."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, snapshot: WorkingMemorySnapshot) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot.to_dict(), ensure_ascii=False) + "\n")

    def read_all(self) -> list[WorkingMemorySnapshot]:
        if not self.path.is_file():
            return []
        out: list[WorkingMemorySnapshot] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(WorkingMemorySnapshot.from_dict(json.loads(line)))
        return out


__all__ = ["SceneWorkingMemoryStore", "WorkingMemorySnapshotStore"]
