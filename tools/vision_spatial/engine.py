"""Spatial perception tools (open-vocabulary 2D grounding and UniDepthV2 metric depth/3D estimation)."""

from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np


_REPO = Path(__file__).resolve().parents[2]
_THIRD_PARTY = Path(os.environ.get("DRIVEARM_THIRD_PARTY", str(_REPO / "third_party")))
_CKPT_ROOT = Path(os.environ.get("DRIVEARM_CKPT_ROOT", str(_THIRD_PARTY / "checkpoints")))

DEFAULT_YOLO_MODEL = os.environ.get(
    "DRIVEARM_YOLO_MODEL", str(_CKPT_ROOT / "yoloworld" / "yolov8x-worldv2.pt")
)

_UNIDEPTH_REPO = Path(os.environ.get("DRIVEARM_UNIDEPTH_REPO", str(_THIRD_PARTY / "UniDepth")))
_UNIDEPTH_STUBS = Path(os.environ.get("DRIVEARM_UNIDEPTH_STUBS", str(_THIRD_PARTY / "_stubs")))
DEFAULT_UNIDEPTH_WEIGHTS = os.environ.get(
    "DRIVEARM_UNIDEPTH_WEIGHTS", str(_CKPT_ROOT / "unidepth-v2-vitl14")
)

_METRIC_BANDS = ((8.0, "very_near"), (20.0, "near"), (40.0, "mid"))

MODEL_VERSION = "yoloworld-v8x-worldv2+unidepthv2-vitl-v3"

YOLO_CONF = 0.04

_QUERY_SYNONYMS = {
    "sedan": "car", "taxi": "car", "suv": "car", "hatchback": "car",
    "van": "car", "minivan": "car", "jeep": "car",
    "lorry": "truck", "pickup": "truck",
    "excavator": "construction vehicle", "bulldozer": "construction vehicle",
    "crane": "construction vehicle", "loader": "construction vehicle",
    "forklift": "construction vehicle", "construction": "construction vehicle",
    "adult": "person", "adults": "person", "person": "person", "persons": "person",
    "worker": "person", "workers": "person", "people": "person",
    "pedestrian": "person", "pedestrians": "person", "man": "person",
    "woman": "person", "child": "person", "kid": "person", "cyclist": "person",
    "biker": "bicycle", "bike": "bicycle",
    "motorbike": "motorcycle", "scooter": "motorcycle", "moped": "motorcycle",
    "barriers": "barrier", "cones": "traffic cone", "cone": "traffic cone",
}

CAMERA_NAMES = (
    "CAM_FRONT_LEFT",
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
)
REAR_CAMERAS = {"CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}

_DEFAULT_INTRINSIC = np.array(
    [
        [1.25281310e03, 0.0, 8.26588115e02],
        [0.0, 1.25281310e03, 4.69984663e02],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


_LOCK = threading.Lock()
_YOLO_MODELS: dict[str, Any] = {}
_UNIDEPTH_MODELS: dict[str, Any] = {}
_METRIC_CACHE: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}
_METRIC_CACHE_ORDER: list[tuple[str, int, int]] = []
_METRIC_CACHE_MAX = 8


def get_yolo_model(model_path: str = DEFAULT_YOLO_MODEL):
    with _LOCK:
        model = _YOLO_MODELS.get(model_path)
        if model is None:
            from ultralytics import YOLO

            model = YOLO(model_path)
            _YOLO_MODELS[model_path] = model
        return model


def _ensure_unidepth_on_path() -> None:
    for p in (str(_UNIDEPTH_STUBS), str(_UNIDEPTH_REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)


def get_unidepth_model(weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS):
    with _LOCK:
        model = _UNIDEPTH_MODELS.get(weights_dir)
        if model is None:
            import torch
            _ensure_unidepth_on_path()
            from unidepth.models import UniDepthV2  # type: ignore

            model = UniDepthV2.from_pretrained(weights_dir)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = model.to(device).eval()
            _UNIDEPTH_MODELS[weights_dir] = model
        return model


def _metric_depth_points(
    image_path: str,
    *,
    weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (depth[H,W] meters, points[3,H,W] meters) from UniDepthV2, RAM-cached."""
    try:
        st = Path(image_path).stat()
        ckey = (str(image_path), st.st_size, int(st.st_mtime))
    except OSError:
        ckey = (str(image_path), -1, -1)
    with _LOCK:
        cached = _METRIC_CACHE.get(ckey)
    if cached is not None:
        return cached
    import torch
    from PIL import Image as _PILImage

    model = get_unidepth_model(weights_dir)
    rgb_np = np.array(_PILImage.open(image_path).convert("RGB"))
    rgb = torch.from_numpy(rgb_np).permute(2, 0, 1)
    device = next(model.parameters()).device
    with torch.no_grad():
        pred = model.infer(rgb.to(device))
    depth = pred["depth"].squeeze().detach().cpu().numpy().astype(np.float32)
    points = pred["points"].squeeze().detach().cpu().numpy().astype(np.float32)
    out = (depth, points)
    with _LOCK:
        _METRIC_CACHE[ckey] = out
        _METRIC_CACHE_ORDER.append(ckey)
        while len(_METRIC_CACHE_ORDER) > _METRIC_CACHE_MAX:
            old = _METRIC_CACHE_ORDER.pop(0)
            _METRIC_CACHE.pop(old, None)
    return out


def _metric_band(depth_m: float) -> str:
    for thr, name in _METRIC_BANDS:
        if depth_m < thr:
            return name
    return "far"


def _region_metric_stats(
    depth: np.ndarray, points: np.ndarray, bbox: list[float]
) -> Optional[dict[str, Any]]:
    """Median metric depth (m) and camera-frame xyz (m) over a bbox region."""
    h, w = depth.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(w - 1, round(x1))))
    x2 = int(max(0, min(w, round(x2))))
    y1 = int(max(0, min(h - 1, round(y1))))
    y2 = int(max(0, min(h, round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    reg_d = depth[y1:y2, x1:x2]
    if reg_d.size == 0:
        return None
    med_d = float(np.median(reg_d))
    mask = reg_d <= med_d
    depth_m = float(np.median(reg_d[mask])) if mask.any() else med_d
    reg_x = points[0, y1:y2, x1:x2]
    reg_y = points[1, y1:y2, x1:x2]
    reg_z = points[2, y1:y2, x1:x2]
    xyz = [
        round(float(np.median(reg_x[mask] if mask.any() else reg_x)), 2),
        round(float(np.median(reg_y[mask] if mask.any() else reg_y)), 2),
        round(float(np.median(reg_z[mask] if mask.any() else reg_z)), 2),
    ]
    dist = round(float(np.sqrt(xyz[0] ** 2 + xyz[1] ** 2 + xyz[2] ** 2)), 2)
    return {
        "depth_meters": round(depth_m, 2),
        "camera_xyz_meters": xyz,
        "camera_distance_meters": dist,
        "relative_band": _metric_band(depth_m),
        "metric": True,
    }


def _read_image_bgr(image_path: str):
    import cv2

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"cannot read image: {image_path}")
    return img


def _band_from_percentile(closer_frac: float) -> str:
    if closer_frac >= 0.85:
        return "very_near"
    if closer_frac >= 0.6:
        return "near"
    if closer_frac >= 0.35:
        return "mid"
    return "far"


def _region_disp_stats(disp: np.ndarray, bbox: list[float]) -> Optional[dict[str, Any]]:
    h, w = disp.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = int(max(0, min(w - 1, round(x1))))
    x2 = int(max(0, min(w, round(x2))))
    y1 = int(max(0, min(h - 1, round(y1))))
    y2 = int(max(0, min(h, round(y2))))
    if x2 <= x1 or y2 <= y1:
        return None
    region = disp[y1:y2, x1:x2]
    if region.size == 0:
        return None
    gmin = float(disp.min())
    gmax = float(disp.max())
    span = max(gmax - gmin, 1e-6)
    median_disp = float(np.median(region))
    nearness = (median_disp - gmin) / span
    closer_frac = float((disp < median_disp).mean())
    return {
        "median_disparity": round(median_disp, 3),
        "nearness": round(float(nearness), 3),
        "relative_band": _band_from_percentile(closer_frac),
        "closer_than_scene_fraction": round(closer_frac, 3),
        "frame_disparity_min": round(gmin, 3),
        "frame_disparity_max": round(gmax, 3),
    }


def _simplify_queries(queries: list[str]) -> list[str]:
    """Map descriptive phrases to simple class nouns for a recall fallback."""
    out: list[str] = []
    for q in queries:
        tokens = re.findall(r"[a-zA-Z]+", str(q).lower())
        mapped = None
        for tok in tokens:
            if tok in _QUERY_SYNONYMS:
                mapped = _QUERY_SYNONYMS[tok]
                break
        if mapped is None and tokens:
            mapped = tokens[-1]
        if mapped and mapped not in out:
            out.append(mapped)
    return out


def _predict_boxes(model, image_path: str, queries: list[str]):
    with _LOCK:
        model.set_classes(queries)
        results = model.predict(image_path, verbose=False, conf=YOLO_CONF)
    return results[0]


def _run_yolo(image_path: str, queries: list[str], model_path: str) -> list[dict[str, Any]]:
    model = get_yolo_model(model_path)
    queries = [q for q in (queries or []) if str(q).strip()]
    if not queries:
        return []
    res = _predict_boxes(model, image_path, queries)
    boxes = res.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        simplified = _simplify_queries(queries)
        if simplified := [q for q in simplified if q not in queries]:
            queries = simplified
            res = _predict_boxes(model, image_path, queries)
            boxes = res.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return []
    xyxy = boxes.xyxy.cpu().tolist()
    cls = boxes.cls.cpu().tolist()
    conf = boxes.conf.cpu().tolist()
    names = res.names if hasattr(res, "names") else model.names
    dets: list[dict[str, Any]] = []
    for box, c, p in zip(xyxy, cls, conf):
        x1, y1, x2, y2 = [round(float(v), 1) for v in box]
        label = names.get(int(c), str(int(c))) if isinstance(names, dict) else queries[int(c)] if int(c) < len(queries) else str(int(c))
        dets.append(
            {
                "label": label,
                "bbox": [x1, y1, x2, y2],
                "center": [round((x1 + x2) / 2, 1), round((y1 + y2) / 2, 1)],
                "confidence": round(float(p), 3),
            }
        )
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets


def detect_objects_2d_open_vocab(
    *,
    image_path: str,
    camera: str,
    text_queries: list[str],
    top_k: int = 5,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    **_ignored: Any,
) -> dict[str, Any]:
    queries = [str(q).strip() for q in (text_queries or []) if str(q).strip()]
    if not queries:
        return _fail(camera, image_path, "no text_queries provided")
    head: dict[str, str] = {}
    for q in queries:
        s = _simplify_queries([q])
        head[q] = (s[0] if s else q.lower())
    classes = list(dict.fromkeys(head.values()))
    raw = _run_yolo(image_path, classes, yolo_model_path)
    per_q = max(1, int(top_k or 5))
    counts: dict[str, int] = {q: 0 for q in queries}
    dets: list[dict[str, Any]] = []
    for d in raw:
        for q in queries:
            if head[q] == d["label"] and counts[q] < per_q:
                counts[q] += 1
                dd = dict(d)
                dd["label"] = q
                dd["det_class"] = d["label"]
                dets.append(dd)
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    missing = [q for q in queries if counts[q] == 0]
    rear = camera in REAR_CAMERAS
    if dets:
        parts = [
            f"{d['label']} bbox={d['bbox']} center={d['center']} conf={d['confidence']:.2f}"
            for d in dets
        ]
        summary = f"[{camera}] detected {len(dets)} object(s): " + "; ".join(parts) + "."
    else:
        summary = f"[{camera}] no requested object detected; rely on visual inspection."
    if missing:
        summary += f" Not detected: {', '.join(missing)} (verify visually)."
    if rear:
        summary += " NOTE: rear-view camera; objects are behind the ego vehicle."
    return {
        "ok": True,
        "tool": "detect_objects_2d_open_vocab",
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "structured": {
            "detections": dets,
            "queries": queries,
            "missing_queries": missing,
            "is_rear_view": rear,
        },
        "model_version": MODEL_VERSION,
    }


def _top_detection(image_path: str, query: str, model_path: str) -> Optional[dict[str, Any]]:
    dets = _run_yolo(image_path, [query], model_path)
    return dets[0] if dets else None


def _valid_bbox(bbox: Any) -> Optional[list[float]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    x1, y1, x2, y2 = vals
    if x2 <= x1 or y2 <= y1:
        return None
    return vals


def _resolve_target(
    image_path: str,
    *,
    text_query: Optional[str],
    bbox: Optional[list[float]],
    yolo_model_path: str,
) -> tuple[Optional[list[float]], str, Optional[dict[str, Any]], Optional[str]]:
    vb = _valid_bbox(bbox)
    if vb is not None:
        return vb, str(text_query or "target"), None, None
    if not text_query:
        return None, "target", None, "either text_query or bbox is required"
    det = _top_detection(image_path, str(text_query), yolo_model_path)
    if det is None:
        return None, str(text_query), None, f"could not localize '{text_query}'"
    return det["bbox"], det.get("label", str(text_query)), det, None


def estimate_object_depth(
    *,
    image_path: str,
    camera: str,
    text_query: Optional[str] = None,
    bbox: Optional[list[float]] = None,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
    **_ignored: Any,
) -> dict[str, Any]:
    target_box = bbox
    det = None
    if target_box is None:
        if not text_query:
            return _fail(camera, image_path, "either text_query or bbox is required")
        det = _top_detection(image_path, str(text_query), yolo_model_path)
        if det is None:
            return _uncertain(
                camera,
                image_path,
                "estimate_object_depth",
                f"[{camera}] could not localize '{text_query}'; depth unavailable, rely on visual inspection.",
                extra={"text_query": text_query},
            )
        target_box = det["bbox"]
    depth, points = _metric_depth_points(image_path, weights_dir=unidepth_weights_dir)
    stats = _region_metric_stats(depth, points, list(target_box))
    if stats is None:
        return _uncertain(
            camera,
            image_path,
            "estimate_object_depth",
            f"[{camera}] bbox out of range; depth unavailable.",
            extra={"bbox": target_box},
        )
    label = (det or {}).get("label", text_query or "target")
    rear = camera in REAR_CAMERAS
    summary = (
        f"[{camera}] '{label}' metric depth ~= {stats['depth_meters']:.1f} m from the camera "
        f"(band={stats['relative_band']}; camera distance ~= {stats['camera_distance_meters']:.1f} m)."
    )
    if rear:
        summary += " Rear-view: this distance is measured behind the ego."
    structured = {"bbox": list(target_box), "label": label, "is_rear_view": rear, **stats}
    if det is not None:
        structured["detection_confidence"] = det.get("confidence")
    return {
        "ok": True,
        "tool": "estimate_object_depth",
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "structured": structured,
        "model_version": MODEL_VERSION,
    }


def estimate_object_3d_location_camera(
    *,
    image_path: str,
    camera: str,
    text_query: Optional[str] = None,
    bbox: Optional[list[float]] = None,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
    **_ignored: Any,
) -> dict[str, Any]:
    target_box, label, det, err = _resolve_target(
        image_path, text_query=text_query, bbox=bbox, yolo_model_path=yolo_model_path
    )
    if target_box is None:
        return _uncertain(
            camera,
            image_path,
            "estimate_object_3d_location_camera",
            f"[{camera}] {err}; 3D location unavailable, rely on visual inspection.",
            extra={"text_query": text_query},
        )
    depth, points = _metric_depth_points(image_path, weights_dir=unidepth_weights_dir)
    stats = _region_metric_stats(depth, points, list(target_box))
    if stats is None:
        return _uncertain(
            camera,
            image_path,
            "estimate_object_3d_location_camera",
            f"[{camera}] bbox out of range; 3D location unavailable.",
            extra={"bbox": target_box},
        )
    x_cam, y_cam, z_cam = stats["camera_xyz_meters"]
    cx, cy = (det["center"] if det else [(target_box[0] + target_box[2]) / 2, (target_box[1] + target_box[3]) / 2])
    h, w = depth.shape[:2]
    px = int(max(0, min(w - 1, round(cx))))
    py = int(max(0, min(h - 1, round(cy))))
    side = "right" if x_cam > 0 else "left"
    rear = camera in REAR_CAMERAS
    grounding = "explicit_bbox" if det is None else "detected"
    summary = (
        f"[{camera}] metric camera-frame location of '{label}': "
        f"(x={x_cam:.1f}, y={y_cam:.1f}, z={z_cam:.1f}) m; object is toward image-{side}, "
        f"z is forward depth (meters); straight-line distance ~= {stats['camera_distance_meters']:.1f} m."
    )
    if rear:
        summary += " Rear-view camera: this is behind the ego vehicle."
    return {
        "ok": True,
        "tool": "estimate_object_3d_location_camera",
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "structured": {
            "label": label,
            "bbox": [round(float(v), 1) for v in target_box],
            "grounding": grounding,
            "center_pixel": [px, py],
            "camera_xyz_meters": [round(x_cam, 2), round(y_cam, 2), round(z_cam, 2)],
            "camera_xyz_approx": [round(x_cam, 2), round(y_cam, 2), round(z_cam, 2)],
            "depth_meters": stats["depth_meters"],
            "camera_distance_meters": stats["camera_distance_meters"],
            "relative_band": stats["relative_band"],
            "image_side": side,
            "is_rear_view": rear,
            "detection_confidence": det.get("confidence") if det else None,
            "metric": True,
        },
        "model_version": MODEL_VERSION,
    }


def compare_object_depth_order(
    *,
    image_path: str,
    camera: str,
    object_a: Optional[str] = None,
    object_b: Optional[str] = None,
    bbox_a: Optional[list[float]] = None,
    bbox_b: Optional[list[float]] = None,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
    **_ignored: Any,
) -> dict[str, Any]:
    box_a, label_a, det_a, err_a = _resolve_target(image_path, text_query=object_a, bbox=bbox_a, yolo_model_path=yolo_model_path)
    box_b, label_b, det_b, err_b = _resolve_target(image_path, text_query=object_b, bbox=bbox_b, yolo_model_path=yolo_model_path)
    missing = [m for m in (err_a, err_b) if m]
    if missing:
        return _uncertain(
            camera,
            image_path,
            "compare_object_depth_order",
            f"[{camera}] {'; '.join(missing)}; cannot compare depth order, rely on visual inspection.",
            extra={"missing": missing},
        )
    object_a, object_b = label_a, label_b
    depth, points = _metric_depth_points(image_path, weights_dir=unidepth_weights_dir)
    stats_a = _region_metric_stats(depth, points, list(box_a))
    stats_b = _region_metric_stats(depth, points, list(box_b))
    if stats_a is None or stats_b is None:
        return _uncertain(
            camera,
            image_path,
            "compare_object_depth_order",
            f"[{camera}] depth region invalid; cannot compare.",
        )
    d_a = stats_a["depth_meters"]
    d_b = stats_b["depth_meters"]
    diff = abs(d_a - d_b)
    if diff < 1.0:
        closer = "similar"
        verdict = f"'{object_a}' and '{object_b}' are at a similar distance"
        confidence = "low"
    elif d_a < d_b:
        closer = object_a
        verdict = f"'{object_a}' is closer than '{object_b}'"
        confidence = "high" if diff >= 3.0 else "medium"
    else:
        closer = object_b
        verdict = f"'{object_b}' is closer than '{object_a}'"
        confidence = "high" if diff >= 3.0 else "medium"
    rear = camera in REAR_CAMERAS
    summary = (
        f"[{camera}] {verdict} (metric depth {object_a}~={d_a:.1f} m vs {object_b}~={d_b:.1f} m, "
        f"confidence={confidence})."
    )
    if rear:
        summary += " Rear-view camera: comparison is among objects behind the ego."
    return {
        "ok": True,
        "tool": "compare_object_depth_order",
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "structured": {
            "closer_object": closer,
            "confidence": confidence,
            "depth_meters": {object_a: d_a, object_b: d_b},
            "object_a": {"bbox": [round(float(v), 1) for v in box_a], "grounding": "explicit_bbox" if det_a is None else "detected", **stats_a},
            "object_b": {"bbox": [round(float(v), 1) for v in box_b], "grounding": "explicit_bbox" if det_b is None else "detected", **stats_b},
            "is_rear_view": rear,
        },
        "model_version": MODEL_VERSION,
    }


def measure_pairwise_distance_3d(
    *,
    image_path: str,
    camera: str,
    object_a: Optional[str] = None,
    object_b: Optional[str] = None,
    bbox_a: Optional[list[float]] = None,
    bbox_b: Optional[list[float]] = None,
    yolo_model_path: str = DEFAULT_YOLO_MODEL,
    unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
    **_ignored: Any,
) -> dict[str, Any]:
    box_a, label_a, det_a, err_a = _resolve_target(image_path, text_query=object_a, bbox=bbox_a, yolo_model_path=yolo_model_path)
    box_b, label_b, det_b, err_b = _resolve_target(image_path, text_query=object_b, bbox=bbox_b, yolo_model_path=yolo_model_path)
    missing = [m for m in (err_a, err_b) if m]
    if missing:
        return _uncertain(
            camera,
            image_path,
            "measure_pairwise_distance_3d",
            f"[{camera}] {'; '.join(missing)}; cannot measure distance, rely on visual inspection.",
            extra={"missing": missing},
        )
    object_a, object_b = label_a, label_b
    depth, points = _metric_depth_points(image_path, weights_dir=unidepth_weights_dir)
    stats_a = _region_metric_stats(depth, points, list(box_a))
    stats_b = _region_metric_stats(depth, points, list(box_b))
    if stats_a is None or stats_b is None:
        return _uncertain(
            camera, image_path, "measure_pairwise_distance_3d",
            f"[{camera}] depth region invalid; cannot measure.",
        )
    xa = stats_a["camera_xyz_meters"]
    xb = stats_b["camera_xyz_meters"]
    horizontal = round(abs(xa[0] - xb[0]), 2)
    dist3d = round(float(np.sqrt(sum((a - b) ** 2 for a, b in zip(xa, xb)))), 2)
    rear = camera in REAR_CAMERAS
    summary = (
        f"[{camera}] between '{object_a}' (xyz={xa} m) and '{object_b}' (xyz={xb} m): "
        f"horizontal distance ~= {horizontal:.1f} m, straight-line 3D distance ~= {dist3d:.1f} m."
    )
    if rear:
        summary += " Rear-view camera: both objects are behind the ego."
    return {
        "ok": True,
        "tool": "measure_pairwise_distance_3d",
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "structured": {
            "horizontal_distance_meters": horizontal,
            "distance_3d_meters": dist3d,
            "object_a": {"bbox": [round(float(v), 1) for v in box_a], "label": label_a, "grounding": "explicit_bbox" if det_a is None else "detected", **stats_a},
            "object_b": {"bbox": [round(float(v), 1) for v in box_b], "label": label_b, "grounding": "explicit_bbox" if det_b is None else "detected", **stats_b},
            "is_rear_view": rear,
            "metric": True,
        },
        "model_version": MODEL_VERSION,
    }


def _fail(camera: str, image_path: str, error: str) -> dict[str, Any]:
    return {
        "ok": False,
        "camera": camera,
        "image": image_path,
        "error": error,
        "summary": f"[{camera}] tool error: {error}",
        "model_version": MODEL_VERSION,
    }


def _uncertain(camera: str, image_path: str, tool: str, summary: str, extra: Optional[dict] = None) -> dict[str, Any]:
    out = {
        "ok": True,
        "tool": tool,
        "camera": camera,
        "image": image_path,
        "summary": summary,
        "uncertain": True,
        "structured": {"uncertain": True, **(extra or {})},
        "model_version": MODEL_VERSION,
    }
    return out


def render_visualization(
    *,
    image_path: str,
    out_path: str,
    boxes: Optional[list[dict[str, Any]]] = None,
    unidepth_weights_dir: str = DEFAULT_UNIDEPTH_WEIGHTS,
) -> dict[str, Any]:
    """Save a side-by-side visualization: (left) the camera frame with the given
    boxes drawn, (right) the colorized monocular depth map.

    ``boxes`` is a list of ``{"bbox": [x1,y1,x2,y2], "label": str,
    "color": [B,G,R]}``.
    """
    import cv2

    img = _read_image_bgr(image_path)
    h, w = img.shape[:2]
    left = img.copy()
    for b in boxes or []:
        bb = b.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bb]
        color = tuple(int(c) for c in (b.get("color") or [0, 255, 0]))
        cv2.rectangle(left, (x1, y1), (x2, y2), color, 2)
        label = str(b.get("label", ""))
        if label:
            yt = max(0, y1 - 6)
            cv2.putText(left, label, (x1, yt), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    depth, _points = _metric_depth_points(image_path, weights_dir=unidepth_weights_dir)
    dclip = np.clip(depth, 0.0, 80.0)
    inv = 1.0 - (dclip - dclip.min()) / max(dclip.max() - dclip.min(), 1e-6)
    norm = (inv * 255.0).astype(np.uint8)
    depth_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    depth_color = cv2.resize(depth_color, (w, h))
    cv2.putText(depth_color, "metric depth (red=near)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    combined = np.concatenate([left, depth_color], axis=1)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(out_path, combined)
    return {"ok": True, "path": out_path, "model_version": MODEL_VERSION}


SPATIAL_TOOL_FUNCS = {
    "detect_objects_2d_open_vocab": detect_objects_2d_open_vocab,
    "estimate_object_depth": estimate_object_depth,
    "estimate_object_3d_location_camera": estimate_object_3d_location_camera,
    "compare_object_depth_order": compare_object_depth_order,
    "measure_pairwise_distance_3d": measure_pairwise_distance_3d,
}


def run_tool(tool: str, *, image_path: str, camera: str, args: dict[str, Any]) -> dict[str, Any]:
    """Dispatch ``tool`` against ``image_path``/``camera`` with ``args``.

    Any exception is caught and returned as an ``ok=False`` result so a single
    bad call never crashes the batch / worker.
    """
    fn = SPATIAL_TOOL_FUNCS.get(tool)
    if fn is None:
        return _fail(camera, image_path, f"unknown spatial tool: {tool}")
    try:
        return fn(image_path=image_path, camera=camera, **(args or {}))
    except Exception as exc:  # noqa: BLE001 - intentional broad guard
        return _fail(camera, image_path, f"{type(exc).__name__}: {exc}")


__all__ = [
    "CAMERA_NAMES",
    "REAR_CAMERAS",
    "MODEL_VERSION",
    "DEFAULT_YOLO_MODEL",
    "DEFAULT_UNIDEPTH_WEIGHTS",
    "SPATIAL_TOOL_FUNCS",
    "run_tool",
    "detect_objects_2d_open_vocab",
    "estimate_object_depth",
    "estimate_object_3d_location_camera",
    "compare_object_depth_order",
    "measure_pairwise_distance_3d",
    "get_unidepth_model",
]
