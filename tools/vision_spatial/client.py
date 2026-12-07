"""Client for cached inline or subprocess vision-spatial tool execution."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

from tools.vision_spatial.cache import SpatialToolCache, make_key
from tools.vision_spatial.engine import (
    CAMERA_NAMES,
    DEFAULT_UNIDEPTH_WEIGHTS,
    DEFAULT_YOLO_MODEL,
    MODEL_VERSION,
    SPATIAL_TOOL_FUNCS,
)

_REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORKER_PYTHON = os.environ.get("YOLO_OVD_PYTHON", "python")
DEFAULT_CACHE_DIR = os.path.join(os.environ.get("CACHE_ROOT", "/tmp/drivearm_cache"), "vision_spatial/tool_cache")
DEFAULT_NUSC_ROOT = os.environ.get("NUSCENES_ROOT", "")

_PATH_ARG_KEYS = {"yolo_model_path", "unidepth_weights_dir"}


def resolve_camera_image(
    images: list[str],
    camera: str,
    nusc_root: str | os.PathLike[str],
) -> Optional[str]:
    """Return the absolute image path for ``camera`` given a 6-cam ``images``
    list in canonical DriveLMM grid order, or ``None`` if unavailable."""
    if not images:
        return None
    cam = (camera or "").strip().upper()
    idx = None
    if cam in CAMERA_NAMES:
        idx = CAMERA_NAMES.index(cam)
    else:
        for i, p in enumerate(images):
            if cam and cam in str(p).upper():
                idx = i
                break
    if idx is None or idx >= len(images):
        for p in images:
            if cam and cam in str(p).upper():
                idx = images.index(p)
                break
    if idx is None or idx >= len(images):
        return None
    raw = Path(images[idx])
    return str(raw if raw.is_absolute() else Path(nusc_root) / raw)


class SpatialToolClient:
    def __init__(
        self,
        *,
        cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR,
        nusc_root: str | os.PathLike[str] = DEFAULT_NUSC_ROOT,
        worker_python: str = DEFAULT_WORKER_PYTHON,
        worker_log: Optional[str] = None,
        prefer_inline: Optional[bool] = None,
        yolo_model_path: str = DEFAULT_YOLO_MODEL,
        unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
        timeout: float = 180.0,
    ):
        self.cache = SpatialToolCache(cache_dir)
        self.nusc_root = str(nusc_root)
        self.worker_python = worker_python
        self.worker_log = worker_log
        self.yolo_model_path = yolo_model_path
        self.unidepth_weights_dir = unidepth_weights_dir
        self.timeout = timeout
        if prefer_inline is None:
            prefer_inline = importlib.util.find_spec("ultralytics") is not None
        self.prefer_inline = prefer_inline
        self._proc: Optional[subprocess.Popen] = None
        self._req_id = 0
        self._lock = threading.Lock()


    def _ensure_worker(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_REPO) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("YOLO_VERBOSE", "False")
        log_fh = open(self.worker_log, "ab") if self.worker_log else subprocess.DEVNULL
        self._proc = subprocess.Popen(
            [self.worker_python, "-m", "tools.vision_spatial.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log_fh,
            cwd=str(_REPO),
            env=env,
            text=True,
            bufsize=1,
        )
        ready = self._proc.stdout.readline()
        if not ready:
            raise RuntimeError("vision-spatial worker failed to start")
        return self._proc

    def _worker_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_worker()
            self._req_id += 1
            payload["id"] = self._req_id
            proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("vision-spatial worker closed unexpectedly")
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == self._req_id and "result" in msg:
                    return msg["result"]

    def render_visualization(
        self,
        *,
        out_path: str,
        boxes: list[dict[str, Any]],
        camera: str = "",
        images: Optional[list[str]] = None,
        image_path: Optional[str] = None,
    ) -> dict[str, Any]:
        """Render a side-by-side (camera frame + boxes | depth colormap) image.

        Runs in the worker env (needs torch/cv2) unless inline is preferred.
        Not cached (output is a file path keyed by the caller).
        """
        if image_path is None:
            image_path = resolve_camera_image(images or [], camera, self.nusc_root)
        if not image_path or not Path(image_path).is_file():
            return {"ok": False, "error": f"image not found for camera {camera!r}", "path": None}
        if self.prefer_inline:
            from tools.vision_spatial import engine

            return engine.render_visualization(image_path=image_path, out_path=out_path, boxes=boxes)
        return self._worker_call({"cmd": "render", "image_path": image_path, "out_path": out_path, "boxes": boxes})

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self._proc.kill()
        self._proc = None


    def call(
        self,
        tool: str,
        args: dict[str, Any],
        *,
        camera: str,
        images: Optional[list[str]] = None,
        image_path: Optional[str] = None,
    ) -> dict[str, Any]:
        if image_path is None:
            image_path = resolve_camera_image(images or [], camera, self.nusc_root)
        if not image_path or not Path(image_path).is_file():
            return {
                "ok": False,
                "tool": tool,
                "camera": camera,
                "image": image_path,
                "error": f"image not found for camera {camera!r}",
                "summary": f"[{camera}] image not found; rely on visual inspection.",
                "model_version": MODEL_VERSION,
                "cache_hit": False,
            }

        full_args = dict(args or {})
        full_args.setdefault("yolo_model_path", self.yolo_model_path)
        full_args.setdefault("unidepth_weights_dir", self.unidepth_weights_dir)

        key = make_key(
            tool=tool,
            image_path=image_path,
            camera=camera,
            args=full_args,
            model_version=MODEL_VERSION,
        )
        cached = self.cache.get(key)
        if cached is not None:
            cached["cache_hit"] = True
            return cached

        if self.prefer_inline:
            from tools.vision_spatial import engine

            result = engine.run_tool(tool, image_path=image_path, camera=camera, args=full_args)
        else:
            result = self._worker_call(
                {"tool": tool, "image_path": image_path, "camera": camera, "args": full_args}
            )
        result["cache_hit"] = False
        self.cache.put(key, result)
        return result


__all__ = ["SpatialToolClient", "resolve_camera_image", "SPATIAL_TOOL_FUNCS"]
