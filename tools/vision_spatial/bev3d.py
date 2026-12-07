"""Cache-backed multi-view BEV-3D grounding tool using 3D detections and camera projection."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Optional

import numpy as np

NUSC_W, NUSC_H = 1600, 900
REAR_CAMERAS = {"CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"}
MODEL_VERSION = "sparse4dv3-r50-bev3d-v1"

_DEFAULT_CACHE_DIR = os.path.join(os.environ.get("CACHE_ROOT", "/tmp/drivearm_cache"), "bev3d/cache")
_DEFAULT_MAP_DIR = os.path.join(os.environ.get("CACHE_ROOT", "/tmp/drivearm_cache"), "bev3d/mapping")
_INDEX_RE = re.compile(r"nuscenes_(\d+)_(CAM_[A-Z_]+)")


def _box_corners(box: list[float]) -> np.ndarray:
    x, y, z, s0, s1, s2, yaw = box[:7]
    dx, dy, dz = s0 / 2.0, s1 / 2.0, s2 / 2.0
    local = np.array([[sx * dx, sy * dy, sz * dz]
                      for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)],
                     dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return (local @ rot.T) + np.array([x, y, z], dtype=np.float64)


def _project(points_xyz: np.ndarray, lidar2img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = points_xyz.shape[0]
    hom = np.concatenate([points_xyz, np.ones((n, 1))], axis=1)
    q = hom @ np.asarray(lidar2img, dtype=np.float64).T
    depth = q[:, 2]
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    px = q[:, 0] / safe
    py = q[:, 1] / safe
    return np.stack([px, py], axis=1), depth


def project_box_to_camera(
    box: list[float], lidar2img: np.ndarray, *, img_w: int = NUSC_W, img_h: int = NUSC_H,
    intrinsic: Optional[list] = None,
) -> Optional[dict[str, Any]]:
    corners = _box_corners(box)
    px, depth = _project(corners, lidar2img)
    front = depth > 0.1
    if front.sum() < 4:
        return None
    pf = px[front]
    x1, y1 = pf[:, 0].min(), pf[:, 1].min()
    x2, y2 = pf[:, 0].max(), pf[:, 1].max()
    if x2 < 0 or y2 < 0 or x1 > img_w or y1 > img_h:
        return None
    cx1, cy1 = max(0.0, x1), max(0.0, y1)
    cx2, cy2 = min(float(img_w), x2), min(float(img_h), y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    center_hom = np.array([box[0], box[1], box[2], 1.0], dtype=np.float64)
    q = center_hom @ np.asarray(lidar2img, dtype=np.float64).T
    z_cam = float(q[2])
    out = {
        "bbox2d": [round(float(cx1), 1), round(float(cy1), 1),
                   round(float(cx2), 1), round(float(cy2), 1)],
        "bbox2d_raw": [float(x1), float(y1), float(x2), float(y2)],
        "camera_depth_m": round(z_cam, 2),
    }
    if intrinsic is not None and abs(z_cam) > 1e-6:
        K = np.asarray(intrinsic, dtype=np.float64)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        x_cam = (float(q[0]) - cx * z_cam) / fx
        y_cam = (float(q[1]) - cy * z_cam) / fy
        out["camera_xyz_m"] = [round(x_cam, 2), round(y_cam, 2), round(z_cam, 2)]
        out["camera_distance_m"] = round(float(np.sqrt(x_cam ** 2 + y_cam ** 2 + z_cam ** 2)), 2)
    return out


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return float(inter / (area_a + area_b - inter + 1e-9))


def demap_single(bbox: list[float], camera: str, **_: Any) -> tuple[str, list[float]]:
    return camera, [float(v) for v in bbox]


def demap_grid(
    bbox: list[float], *, rows: int, cols: int, cell_order: list[str],
    cell_w: float, cell_h: float, orig_w: int = NUSC_W, orig_h: int = NUSC_H, **_: Any,
) -> tuple[str, list[float]]:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    ccx, ccy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    col = min(cols - 1, max(0, int(ccx // cell_w)))
    row = min(rows - 1, max(0, int(ccy // cell_h)))
    cam = cell_order[row * cols + col]
    ox, oy = col * cell_w, row * cell_h
    sx, sy = orig_w / cell_w, orig_h / cell_h
    return cam, [(x1 - ox) * sx, (y1 - oy) * sy, (x2 - ox) * sx, (y2 - oy) * sy]


class BevSceneIndex:

    _SINGLETONS: dict[str, "BevSceneIndex"] = {}
    _LOCK = threading.Lock()

    def __init__(self, split: str = "val", *, cache_dir: Optional[str] = None,
                 map_dir: Optional[str] = None):
        self.split = split
        cache_dir = cache_dir or os.environ.get("BEV3D_CACHE_DIR", _DEFAULT_CACHE_DIR)
        map_dir = map_dir or os.environ.get("BEV3D_MAP_DIR", _DEFAULT_MAP_DIR)
        cache_file = os.environ.get(f"BEV3D_{split.upper()}_CACHE")
        self.cache_path = Path(cache_file) if cache_file else Path(cache_dir) / f"{split}.jsonl"
        self.map_path = Path(map_dir) / f"{split}_index_map.jsonl"
        self.calib_path = Path(map_dir) / f"{split}_sample_calib.jsonl"
        self._cache: Optional[dict[str, dict]] = None
        self._idx2token: Optional[dict[tuple[int, str], str]] = None
        self._calib: Optional[dict[str, dict[str, list]]] = None

    @classmethod
    def get(cls, split: str = "val", **kw) -> "BevSceneIndex":
        with cls._LOCK:
            inst = cls._SINGLETONS.get(split)
            if inst is None:
                inst = cls(split, **kw)
                cls._SINGLETONS[split] = inst
            return inst

    def _ensure_loaded(self) -> None:
        if self._cache is not None:
            return
        with self._LOCK:
            if self._cache is not None:
                return
            cache: dict[str, dict] = {}
            if self.cache_path.exists():
                with self.cache_path.open(encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            cache[r["token"]] = r
            idx2token: dict[tuple[int, str], str] = {}
            if self.map_path.exists():
                with self.map_path.open(encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            r = json.loads(line)
                            idx2token[(int(r["index"]), r["camera"])] = r["sample_token"]
            calib: dict[str, dict[str, list]] = {}
            if self.calib_path.exists():
                with self.calib_path.open(encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        tok = r.get("sample_token")
                        cams = r.get("cams") or {}
                        if tok:
                            calib[tok] = {ch: c["intrinsic"] for ch, c in cams.items()
                                          if "intrinsic" in c}
            self._cache = cache
            self._idx2token = idx2token
            self._calib = calib

    def intrinsic(self, token: str, camera: str) -> Optional[list]:
        self._ensure_loaded()
        return (self._calib or {}).get(token, {}).get(camera)

    def resolve(self, image_id: str) -> Optional[tuple[str, str]]:
        """``nuscenes_0005_CAM_BACK_RIGHT`` (or a path) -> (sample_token, camera)."""
        self._ensure_loaded()
        m = _INDEX_RE.search(str(image_id))
        if not m:
            return None
        idx, cam = int(m.group(1)), m.group(2)
        token = self._idx2token.get((idx, cam))  # type: ignore[union-attr]
        if token is None:
            return None
        return token, cam

    def record(self, token: str) -> Optional[dict]:
        self._ensure_loaded()
        return self._cache.get(token)  # type: ignore[union-attr]

    def visible_boxes(self, token: str, camera: str) -> list[dict[str, Any]]:
        """All cached 3D boxes that project into ``camera``, with ego facts."""
        rec = self.record(token)
        if rec is None:
            return []
        try:
            ci = rec["cams"].index(camera)
        except ValueError:
            return []
        l2i = rec["lidar2img"][ci]
        K = self.intrinsic(token, camera)
        tids = rec.get("track_ids")
        out: list[dict[str, Any]] = []
        for i, box in enumerate(rec["boxes"]):
            proj = project_box_to_camera(box, l2i, intrinsic=K)
            if proj is None:
                continue
            x, y = box[0], box[1]
            vx, vy = (box[7], box[8]) if len(box) >= 9 else (0.0, 0.0)
            cam_xyz = proj.get("camera_xyz_m")
            out.append({
                "label": rec["labels"][i],
                "score": rec["scores"][i],
                "track_id": (tids[i] if tids is not None else None),
                "ego_xy": [round(float(x), 2), round(float(y), 2)],
                "ego_distance_m": round(float(np.hypot(x, y)), 2),
                "camera_xyz_m": cam_xyz,
                "camera_depth_m": proj["camera_depth_m"],
                "camera_distance_m": proj.get("camera_distance_m"),
                "lateral_m": round(float(y), 2),
                "longitudinal_m": round(float(x), 2),
                "velocity_mps": [round(float(vx), 2), round(float(vy), 2)],
                "speed_mps": round(float(np.hypot(vx, vy)), 2),
                "yaw": round(float(box[6]), 3),
                "size_lwh_m": [round(float(box[3]), 2), round(float(box[4]), 2),
                               round(float(box[5]), 2)],
                "bbox2d": proj["bbox2d"],
            })
        return out


_SCORE_CONFIDENT = 0.30
_SCORE_TENTATIVE = 0.15


def _valid_bbox(bbox: Any) -> Optional[list[float]]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        v = [float(x) for x in bbox]
    except (TypeError, ValueError):
        return None
    return v if (v[2] > v[0] and v[3] > v[1]) else None


_CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "car": ("car", "sedan", "suv", "van", "taxi", "hatchback", "wagon", "vehicle", "jeep"),
    "truck": ("truck", "lorry", "pickup", "pick-up"),
    "bus": ("bus", "coach"),
    "trailer": ("trailer", "semi"),
    "construction_vehicle": ("construction vehicle", "excavator", "crane", "bulldozer",
                              "forklift", "loader", "digger"),
    "pedestrian": ("pedestrian", "person", "people", "worker", "adult", "child",
                    "man", "woman", "walker", "human"),
    "motorcycle": ("motorcycle", "motorbike", "scooter", "moped"),
    "bicycle": ("bicycle", "bike", "cyclist"),
    "traffic_cone": ("traffic cone", "cone"),
    "barrier": ("barrier", "barricade", "fence"),
}


def _label_match(label: str, query_lower: str) -> bool:
    """Loose, synonym-aware match between a nuScenes class label and a free-text
    object phrase."""
    lab = str(label).lower()
    if lab in query_lower or query_lower in lab or lab.split("_")[0] in query_lower:
        return True
    syns = _CLASS_SYNONYMS.get(lab) or _CLASS_SYNONYMS.get(lab.split("_")[0]) or ()
    return any(s in query_lower for s in syns)


def _bbox_center(b: list[float]) -> tuple[float, float]:
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _demap(bbox: list[float], default_camera: Optional[str], view: str,
           view_spec: Optional[dict]) -> tuple[Optional[str], list[float]]:
    if view == "grid":
        if not view_spec:
            return default_camera, bbox
        return demap_grid(bbox, **view_spec)
    return demap_single(bbox, default_camera or "")


def _same_det(a: dict, b: dict) -> bool:
    if a.get("track_id") is not None and b.get("track_id") is not None:
        return a["track_id"] == b["track_id"]
    return a.get("bbox2d") == b.get("bbox2d")


def _ground_one(idx: "BevSceneIndex", token: str, default_camera: Optional[str], *,
                bbox: Optional[list[float]], text_query: Optional[str],
                view: str, view_spec: Optional[dict], iou_thr: float,
                exclude: Optional[list[dict]] = None,
                ) -> tuple[Optional[dict], dict, Optional[str]]:
    excl = exclude or []

    def _ok(b: dict) -> bool:
        return not any(_same_det(b, e) for e in excl)

    vb = _valid_bbox(bbox)
    if vb is not None:
        cam, qbox = _demap(vb, default_camera, view, view_spec)
        if cam is None:
            return None, {}, "could not resolve camera for the given bbox"
        vis_all = [b for b in idx.visible_boxes(token, cam) if _ok(b)]
        if text_query:
            ql = str(text_query).lower()
            vis = [b for b in vis_all if _label_match(b["label"], ql)]
            if not vis:
                return None, {"camera": cam, "grounding": "bbox", "class_filtered": True}, \
                    f"no class-compatible 3D detection for '{text_query}' in {cam}"
        else:
            vis = vis_all
        best, best_iou = None, 0.0
        for b in vis:
            i = _iou(qbox, b["bbox2d"])
            if i > best_iou:
                best, best_iou = b, i
        if best is not None and best_iou >= iou_thr:
            return best, {"camera": cam, "iou": round(best_iou, 2), "grounding": "bbox"}, None
        if text_query:
            qcx, qcy = _bbox_center(qbox)
            cand = vis
            if cand:
                def _cdist(b: dict) -> float:
                    bx, by = _bbox_center(b["bbox2d"])
                    return float(np.hypot(bx - qcx, by - qcy))
                bp = min(cand, key=_cdist)
                if _cdist(bp) <= 0.18 * NUSC_W:
                    return bp, {"camera": cam, "grounding": "bbox+label_proximity",
                                "best_iou": round(best_iou, 2),
                                "center_dist_px": round(_cdist(bp), 1)}, None
        return None, {"camera": cam, "best_iou": round(best_iou, 2),
                      "grounding": "bbox"}, \
            f"no 3D detection overlaps the given bbox (best IoU {best_iou:.2f})"

    if text_query:
        cam = default_camera
        if cam is None:
            return None, {}, "text_query grounding needs a camera (single-view) or a bbox (grid)"
        vis = [b for b in idx.visible_boxes(token, cam) if _ok(b)]
        q = str(text_query).lower()
        cand = [b for b in vis if _label_match(b["label"], q)]
        if not cand:
            return None, {"camera": cam, "grounding": "text"}, \
                f"no 3D detection in {cam} for '{text_query}'"
        if len(cand) > 1:
            return None, {"camera": cam, "grounding": "text", "n_candidates": len(cand)}, \
                f"{len(cand)} '{text_query}' instances; cannot disambiguate by name alone"
        return cand[0], {"camera": cam, "grounding": "text", "n_candidates": 1}, None

    return None, {}, "either bbox or text_query is required"


def _confidence(score: float) -> str:
    if score >= _SCORE_CONFIDENT:
        return "high"
    if score >= _SCORE_TENTATIVE:
        return "low"
    return "very_low"


def _uncertain(image_id, camera, summary, extra=None):
    return {"ok": True, "tool": "perceive_scene_bev_3d", "image": image_id,
            "camera": camera, "summary": summary, "uncertain": True,
            "structured": {"uncertain": True, **(extra or {})},
            "model_version": MODEL_VERSION}


def perceive_scene_bev_3d(
    *,
    image_id: Optional[str] = None,
    token: Optional[str] = None,
    camera: Optional[str] = None,
    split: str = "val",
    view: str = "single",
    view_spec: Optional[dict] = None,
    bbox: Optional[list[float]] = None,
    text_query: Optional[str] = None,
    bbox_a: Optional[list[float]] = None,
    bbox_b: Optional[list[float]] = None,
    object_a: Optional[str] = None,
    object_b: Optional[str] = None,
    iou_thr: float = 0.3,
    **_ignored: Any,
) -> dict[str, Any]:
    idx = BevSceneIndex.get(split)
    if token is None:
        if image_id is None:
            return {"ok": False, "tool": "perceive_scene_bev_3d", "image": image_id,
                    "camera": camera, "error": "image_id or token required",
                    "summary": "tool error: image_id or token required",
                    "model_version": MODEL_VERSION}
        res = idx.resolve(image_id)
        if res is None:
            return _uncertain(image_id, camera,
                              f"the multi-view BEV 3D detector has no data for '{image_id}' "
                              f"(no nuScenes mapping / cache entry).")
        token, cam_from_id = res
        camera = camera or cam_from_id
    if idx.record(token) is None:
        return _uncertain(image_id, camera,
                          "the multi-view BEV 3D detector returned no detection for this frame.",
                          extra={"token": token})

    rear = (camera in REAR_CAMERAS) if camera else False
    pairwise = (bbox_a is not None or object_a) and (bbox_b is not None or object_b)

    if pairwise:
        fa, ga, ea = _ground_one(idx, token, camera, bbox=bbox_a, text_query=object_a,
                                 view=view, view_spec=view_spec, iou_thr=iou_thr)
        fb, gb, eb = _ground_one(idx, token, camera, bbox=bbox_b, text_query=object_b,
                                 view=view, view_spec=view_spec, iou_thr=iou_thr,
                                 exclude=[fa] if fa else None)
        errs = [e for e in (ea, eb) if e]
        if errs:
            return _uncertain(image_id, camera,
                              f"the multi-view BEV 3D detector could not ground both objects "
                              f"({'; '.join(errs)}).", extra={"errors": errs})
        ca, cb = fa.get("camera_xyz_m"), fb.get("camera_xyz_m")
        if ca is not None and cb is not None:
            d3 = round(float(np.sqrt(sum((u - v) ** 2 for u, v in zip(ca, cb)))), 2)
            lat = round(abs(ca[0] - cb[0]), 2)
            lon = round(abs(ca[2] - cb[2]), 2)
        else:
            ax, ay = fa["ego_xy"]
            bx, by = fb["ego_xy"]
            d3 = round(float(np.hypot(ax - bx, ay - by)), 2)
            lat = round(abs(ay - by), 2)
            lon = round(abs(ax - bx), 2)
        closer = "a" if fa["camera_depth_m"] < fb["camera_depth_m"] else "b"
        conf = max(_confidence(fa["score"]), _confidence(fb["score"]),
                   key=lambda c: {"high": 0, "low": 1, "very_low": 2}[c])
        la, lb = fa["label"], fb["label"]
        summary = (f"[{camera}] 3D facts (metric, BEV): '{object_a or la}' at ego "
                   f"{fa['ego_xy']} m (depth {fa['camera_depth_m']} m) and "
                   f"'{object_b or lb}' at ego {fb['ego_xy']} m (depth {fb['camera_depth_m']} m); "
                   f"3D gap ~= {d3} m (lateral {lat} m, longitudinal {lon} m); "
                   f"closer = {(object_a or la) if closer=='a' else (object_b or lb)}.")
        if rear:
            summary += " Rear-view: objects are behind the ego."
        return {"ok": True, "tool": "perceive_scene_bev_3d", "image": image_id,
                "camera": camera, "summary": summary,
                "structured": {"mode": "pairwise", "distance_3d_meters": d3,
                               "lateral_gap_meters": lat, "longitudinal_gap_meters": lon,
                               "closer_object": object_a if closer == "a" else object_b,
                               "confidence": conf, "is_rear_view": rear,
                               "object_a": {**fa, "grounding": ga},
                               "object_b": {**fb, "grounding": gb}},
                "model_version": MODEL_VERSION}

    if bbox is not None or text_query:
        f, g, e = _ground_one(idx, token, camera, bbox=bbox, text_query=text_query,
                              view=view, view_spec=view_spec, iou_thr=iou_thr)
        if e:
            return _uncertain(image_id, camera,
                              f"[{camera}] the multi-view BEV 3D detector found nothing: {e}.",
                              extra=g)
        conf = _confidence(f["score"])
        side = "right" if f["lateral_m"] < 0 else "left"
        cam_dist = f.get("camera_distance_m") or f["ego_distance_m"]
        summary = (f"[{camera}] '{text_query or f['label']}' (BEV 3D, metric): "
                   f"forward depth ~= {f['camera_depth_m']} m, straight-line distance "
                   f"from camera ~= {cam_dist} m, position ego_xy={f['ego_xy']} m "
                   f"(to the {side}), speed {f['speed_mps']} m/s, size LWH "
                   f"{f['size_lwh_m']} m (conf={conf}).")
        if rear:
            summary += " Rear-view: this is behind the ego."
        if conf != "high":
            summary += f" NOTE: low detection confidence ({f['score']:.2f}); treat as tentative."
        return {"ok": True, "tool": "perceive_scene_bev_3d", "image": image_id,
                "camera": camera, "summary": summary,
                "structured": {"mode": "single", "confidence": conf,
                               "is_rear_view": rear, "grounding": g, **f},
                "model_version": MODEL_VERSION}

    vis = idx.visible_boxes(token, camera) if camera else []
    vis.sort(key=lambda b: b["ego_distance_m"])
    parts = [f"{b['label']}@{b['ego_distance_m']}m(depth {b['camera_depth_m']}m,"
             f"v{b['speed_mps']})" for b in vis[:12]]
    summary = (f"[{camera}] {len(vis)} 3D object(s) visible (BEV, metric, nearest first): "
               + "; ".join(parts) + ("." if parts else "none."))
    if rear:
        summary += " Rear-view camera."
    return {"ok": True, "tool": "perceive_scene_bev_3d", "image": image_id,
            "camera": camera, "summary": summary,
            "structured": {"mode": "scene", "n_objects": len(vis),
                           "objects": vis, "is_rear_view": rear},
            "model_version": MODEL_VERSION}


_BEV_SINGLE_TOOLS = {"estimate_object_3d_location_camera", "estimate_object_depth"}
_BEV_PAIR_TOOLS = {"measure_pairwise_distance_3d", "compare_object_depth_order"}
BEV_ROUTABLE_TOOLS = _BEV_SINGLE_TOOLS | _BEV_PAIR_TOOLS


def _split_from_path(image_path: str) -> str:
    p = str(image_path).lower()
    if "/validation" in p or "/val/" in p or p.endswith("/val"):
        return "val"
    if "/train" in p:
        return "train"
    return os.environ.get("BEV3D_DEFAULT_SPLIT", "val")


def _add_compat_keys(structured: dict) -> dict:
    s = dict(structured)
    if "camera_depth_m" in s:
        s.setdefault("depth_meters", s["camera_depth_m"])
        s.setdefault("camera_distance_meters",
                     s.get("camera_distance_m") or s.get("ego_distance_m", s["camera_depth_m"]))
    if s.get("camera_xyz_m") is not None and "camera_xyz_meters" not in s:
        s["camera_xyz_meters"] = s["camera_xyz_m"]
    if "distance_3d_meters" in s:
        s.setdefault("horizontal_distance_meters", s.get("lateral_gap_meters"))
    return s


def maybe_route_bev(
    name: str, call_args: dict[str, Any], camera: str, image_path: Optional[str]
) -> Optional[dict[str, Any]]:
    if name not in BEV_ROUTABLE_TOOLS or not image_path:
        return None
    split = _split_from_path(image_path)
    idx = BevSceneIndex.get(split)
    res = idx.resolve(Path(image_path).name)
    if res is None or idx.record(res[0]) is None:
        return None
    token, cam_from_id = res
    camera = camera or cam_from_id

    common = dict(token=token, camera=camera, split=split, view="single")
    if name in _BEV_PAIR_TOOLS:
        out = perceive_scene_bev_3d(
            **common, bbox_a=call_args.get("bbox_a"), bbox_b=call_args.get("bbox_b"),
            object_a=call_args.get("object_a"), object_b=call_args.get("object_b"))
    else:
        out = perceive_scene_bev_3d(
            **common, bbox=call_args.get("bbox"), text_query=call_args.get("text_query"))
    out = dict(out)
    out["tool"] = name
    out["routed_via"] = "bev3d"
    out["cache_hit"] = True
    out["structured"] = _add_compat_keys(out.get("structured") or {})
    return out


__all__ = [
    "BevSceneIndex", "project_box_to_camera", "demap_single", "demap_grid",
    "perceive_scene_bev_3d", "maybe_route_bev", "BEV_ROUTABLE_TOOLS",
    "MODEL_VERSION", "REAR_CAMERAS", "NUSC_W", "NUSC_H",
]
