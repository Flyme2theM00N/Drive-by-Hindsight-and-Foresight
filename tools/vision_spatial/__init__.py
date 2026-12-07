"""Cached vision-spatial perception tools (YOLO-World, UniDepthV2, and BEV-3D)."""

from __future__ import annotations

from tools.vision_spatial.cache import SpatialToolCache, make_key
from tools.vision_spatial.client import (
    DEFAULT_CACHE_DIR,
    DEFAULT_WORKER_PYTHON,
    SpatialToolClient,
    resolve_camera_image,
)
from tools.vision_spatial.engine import (
    CAMERA_NAMES,
    MODEL_VERSION,
    REAR_CAMERAS,
    SPATIAL_TOOL_FUNCS,
    run_tool,
)
from tools.vision_spatial.executor import execute_spatial_tool, is_spatial_tool

SPATIAL_TOOL_NAMES = tuple(SPATIAL_TOOL_FUNCS.keys())

__all__ = [
    "SpatialToolClient",
    "SpatialToolCache",
    "resolve_camera_image",
    "make_key",
    "run_tool",
    "CAMERA_NAMES",
    "REAR_CAMERAS",
    "MODEL_VERSION",
    "SPATIAL_TOOL_NAMES",
    "SPATIAL_TOOL_FUNCS",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_WORKER_PYTHON",
    "execute_spatial_tool",
    "is_spatial_tool",
]
