"""On-disk JSON cache for vision-spatial tool outputs."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Optional


def image_identity(image_path: str) -> dict[str, Any]:
    """Return a stable identity descriptor for ``image_path``.

    Uses absolute path plus file ``size`` and ``mtime`` so the cache is
    invalidated automatically when the source frame is replaced.
    """
    p = Path(image_path)
    try:
        st = p.stat()
        size = st.st_size
        mtime = int(st.st_mtime)
    except OSError:
        size = -1
        mtime = -1
    return {"path": str(p), "size": size, "mtime": mtime}


def normalize_args(args: Any) -> Any:
    """Recursively normalize tool arguments for stable hashing."""
    if isinstance(args, dict):
        return {k: normalize_args(args[k]) for k in sorted(args)}
    if isinstance(args, (list, tuple)):
        return [normalize_args(x) for x in args]
    if isinstance(args, float):
        return round(args, 4)
    return args


def make_key(
    *,
    tool: str,
    image_path: str,
    camera: str,
    args: dict[str, Any],
    model_version: str,
) -> str:
    payload = {
        "tool": tool,
        "image": image_identity(image_path),
        "camera": camera or "",
        "args": normalize_args(args or {}),
        "model_version": model_version,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()


class SpatialToolCache:
    """Tiny JSON disk cache with two-level fan-out."""

    def __init__(self, root: str | os.PathLike[str]):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path_for(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        path = self._path_for(key)
        if not path.is_file():
            return None
        try:
            with path.open("r", encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        path = self._path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        try:
            with tmp.open("w", encoding="utf-8") as fh:
                json.dump(value, fh, ensure_ascii=False)
            os.replace(tmp, path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


__all__ = ["SpatialToolCache", "make_key", "image_identity", "normalize_args"]
