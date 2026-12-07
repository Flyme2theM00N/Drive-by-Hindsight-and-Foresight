"""Executor adapter mapping vision-spatial tool calls to structured observations."""

from __future__ import annotations

import os
from typing import Any, Optional

from tools.vision_spatial.client import SpatialToolClient
from tools.vision_spatial.engine import SPATIAL_TOOL_FUNCS


SPATIAL_MONOCULAR_ALIASES: dict[str, str] = {
    "estimate_object_depth_monocular": "estimate_object_depth",
    "estimate_object_3d_location_monocular": "estimate_object_3d_location_camera",
    "compare_object_depth_order_monocular": "compare_object_depth_order",
    "measure_pairwise_distance_monocular": "measure_pairwise_distance_3d",
}
_MONOCULAR_ALIASES = set(SPATIAL_MONOCULAR_ALIASES.keys())


def is_spatial_tool(name: str) -> bool:
    return (name in SPATIAL_TOOL_FUNCS or name in _MONOCULAR_ALIASES
            or name == "select_referred_instance")


def _yolo_detections(
    client: SpatialToolClient, camera: str, images: list[str],
    image_path: Optional[str], phrases: list[str],
) -> list[dict[str, Any]]:
    """Run open-vocab YOLO-World once for ``phrases``; return raw detections."""
    qs = [str(p).strip() for p in phrases if str(p or "").strip()]
    if not qs:
        return []
    try:
        raw = client.call("detect_objects_2d_open_vocab", {"text_queries": qs},
                          camera=camera, images=images, image_path=image_path)
        return (raw.get("structured") or {}).get("detections") or []
    except Exception:  # noqa: BLE001
        return []


def _pick_yolo_bbox(
    dets: list[dict[str, Any]], phrase: str, hint: Optional[list],
) -> Optional[list[float]]:
    from tools.vision_spatial.bev3d import _iou, _label_match

    if not dets:
        return None
    min_conf = float(os.environ.get("BEV3D_YOLO_MIN_CONF", "0.15"))
    dets = [d for d in dets if d.get("bbox") and float(d.get("confidence", 0.0)) >= min_conf]
    if not dets:
        return None
    pl = str(phrase or "").lower()
    cands = [d for d in dets if _label_match(d.get("label", ""), pl)]
    cands = cands or dets
    if not cands:
        return None
    if hint and len(hint) == 4:
        best = max(cands, key=lambda d: _iou([float(x) for x in d["bbox"]],
                                             [float(x) for x in hint]))
        if _iou([float(x) for x in best["bbox"]], [float(x) for x in hint]) > 0.1:
            return [float(x) for x in best["bbox"]]
        return None
    return [float(x) for x in max(cands, key=lambda d: d.get("confidence", 0.0))["bbox"]]


def _yolo_assist_bboxes(
    client: SpatialToolClient, name: str, call_args: dict[str, Any],
    camera: str, images: list[str], image_path: Optional[str],
) -> None:
    from tools.vision_spatial.bev3d import _BEV_PAIR_TOOLS

    if name in _BEV_PAIR_TOOLS:
        oa, ob = call_args.get("object_a"), call_args.get("object_b")
        dets = _yolo_detections(client, camera, images, image_path, [oa, ob])
        ref_a = _pick_yolo_bbox(dets, oa, call_args.get("bbox_a")) if oa else None
        dets_b = [d for d in dets if d.get("bbox") != ref_a] if ref_a else dets
        ref_b = _pick_yolo_bbox(dets_b, ob, call_args.get("bbox_b")) if ob else None
        if ref_a:
            call_args["bbox_a"] = ref_a
        if ref_b:
            call_args["bbox_b"] = ref_b
    else:
        tq = call_args.get("text_query")
        dets = _yolo_detections(client, camera, images, image_path, [tq])
        if tq:
            ref = _pick_yolo_bbox(dets, tq, call_args.get("bbox"))
            if ref:
                call_args["bbox"] = ref


def execute_spatial_tool(
    client: SpatialToolClient,
    name: str,
    call_args: dict[str, Any],
    *,
    images: list[str],
    image_path: Optional[str] = None,
    allow_ud_fallback: bool = True,
    force_mde: bool = False,
) -> dict[str, Any]:
    call_args = dict(call_args or {})
    camera = str(call_args.pop("camera", "") or "")
    call_args.pop("method", None)
    if name == "select_referred_instance":
        bbox = call_args.get("bbox")
        obj = str(call_args.get("object") or "the object")
        reason = str(call_args.get("reason") or "").strip()
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            b = [round(float(x), 1) for x in bbox]
            cx, cy = round((b[0] + b[2]) / 2, 1), round((b[1] + b[3]) / 2, 1)
            summary = (f"[{camera}] Selected the referred '{obj}' at pixel center "
                       f"[{cx}, {cy}] (bbox {b})"
                       + (f" — {reason}." if reason else "."))
            return {
                "ok": True,
                "response_kind": "vision_spatial_tool",
                "tool_name": "select_referred_instance",
                "camera": camera,
                "image": image_path,
                "text_summary": summary,
                "structured": {
                    "object": obj,
                    "selected_bbox": b,
                    "selected_center": [cx, cy],
                    "reason": reason,
                },
                "cache_hit": False,
                "uncertain": False,
                "empty_response": False,
                "error": None,
                "model_version": None,
            }
        return {
            "ok": False,
            "response_kind": "vision_spatial_tool",
            "tool_name": "select_referred_instance",
            "camera": camera,
            "image": image_path,
            "text_summary": f"[{camera}] cannot select '{obj}': no candidate bbox provided.",
            "structured": {},
            "cache_hit": False,
            "uncertain": True,
            "empty_response": False,
            "error": "missing_bbox",
            "model_version": None,
        }
    display_name = name
    if name in SPATIAL_MONOCULAR_ALIASES:
        name = SPATIAL_MONOCULAR_ALIASES[name]
        force_mde = True
    try:
        from tools.vision_spatial.bev3d import BEV_ROUTABLE_TOOLS

        if (name in BEV_ROUTABLE_TOOLS
                and os.environ.get("BEV3D_YOLO_GROUND", "1") != "0"):
            _yolo_assist_bboxes(client, name, call_args, camera, images, image_path)
    except Exception:  # noqa: BLE001 - never let assist break the tool call
        pass
    raw = None
    if not force_mde:
        try:
            from tools.vision_spatial.bev3d import maybe_route_bev

            raw = maybe_route_bev(name, call_args, camera, image_path)
        except Exception:  # noqa: BLE001 - never let routing break the tool call
            raw = None
    if raw is None:
        raw = client.call(name, call_args, camera=camera, images=images, image_path=image_path)
        if force_mde and raw is not None and raw.get("ok") and not raw.get("uncertain"):
            st = dict(raw.get("structured") or {})
            st.setdefault("source", "unidepth_fallback")
            st["approximate"] = True
            raw["structured"] = st
            if "monocular" not in str(raw.get("summary") or "").lower():
                raw["summary"] = (str(raw.get("summary") or "")
                                  + " [monocular MDE estimate, approximate at long range]")
    try:
        from tools.vision_spatial.bev3d import _BEV_SINGLE_TOOLS, _BEV_PAIR_TOOLS

        single_fb = name in _BEV_SINGLE_TOOLS and call_args.get("bbox")
        pair_fb = (name in _BEV_PAIR_TOOLS
                   and call_args.get("bbox_a") and call_args.get("bbox_b"))
        if (allow_ud_fallback and not force_mde
                and raw is not None and raw.get("uncertain") and (single_fb or pair_fb)
                and os.environ.get("BEV3D_UD_FALLBACK", "1") != "0"):
            ud = client.call(name, call_args, camera=camera, images=images, image_path=image_path)
            if ud and ud.get("ok") and not ud.get("uncertain"):
                st = dict(ud.get("structured") or {})
                st["source"] = "unidepth_fallback"
                st["approximate"] = True
                ud["structured"] = st
                ud["summary"] = (str(ud.get("summary") or "")
                                 + " [BEV had no 3D detection here; monocular MDE fallback, "
                                   "approximate at long range]")
                raw = ud
    except Exception:  # noqa: BLE001 - fallback must never break the call
        pass
    summary = str(raw.get("summary") or "")
    return {
        "ok": bool(raw.get("ok")),
        "response_kind": "vision_spatial_tool",
        "tool_name": display_name,
        "camera": raw.get("camera", camera),
        "image": raw.get("image"),
        "text_summary": summary,
        "structured": raw.get("structured") or {},
        "cache_hit": bool(raw.get("cache_hit", False)),
        "uncertain": bool(raw.get("uncertain", False)),
        "empty_response": not bool(summary.strip()),
        "error": raw.get("error"),
        "model_version": raw.get("model_version"),
    }


__all__ = ["execute_spatial_tool", "is_spatial_tool"]
