"""Persistent JSON-lines subprocess worker for vision-spatial tools."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from tools.vision_spatial import engine  # noqa: E402

_PROTOCOL_OUT = sys.stdout
sys.stdout = sys.stderr


def _emit(obj: dict) -> None:
    _PROTOCOL_OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _PROTOCOL_OUT.flush()


def main() -> int:
    _emit({"ready": True, "model_version": engine.MODEL_VERSION, "stage": "import"})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            _emit({"id": None, "result": {"ok": False, "error": "bad json request"}})
            continue
        if req.get("cmd") == "ping":
            _emit({"ready": True, "model_version": engine.MODEL_VERSION})
            continue
        if req.get("cmd") == "shutdown":
            break
        if req.get("cmd") == "render":
            req_id = req.get("id")
            try:
                result = engine.render_visualization(
                    image_path=req.get("image_path", ""),
                    out_path=req.get("out_path", ""),
                    boxes=req.get("boxes") or [],
                )
            except Exception as exc:  # noqa: BLE001
                result = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            _emit({"id": req_id, "result": result})
            continue
        req_id = req.get("id")
        result = engine.run_tool(
            req.get("tool", ""),
            image_path=req.get("image_path", ""),
            camera=req.get("camera", ""),
            args=req.get("args") or {},
        )
        _emit({"id": req_id, "result": result})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
