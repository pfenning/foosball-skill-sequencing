"""
Es ist nicht doppelte Arbeit, sondern eine sinnvolle, sauber argumentierbare Absicherungsschicht, wenn du sie als Policy-Layer implementierst (no-op im Default-Fall).
    - Default-Pfad (kalibrierte Frames): preprocessing.py macht praktisch nichts (Konstantzeit: ein paar Checks).
    - Option-Pfad (raw → kalibrieren): Nur dann wird cv2.remap mit combined_map angewendet.
    - Nutzen/Begründbarkeit (wissenschaftlich & FDM-konform):
        1. Robustheit gegenüber heterogenen Datenquellen (alte Runs, --raw, externe Bilder).
        2. Single Source of Truth für QC/Fail-open (leere Frames, Shape-Mismatch, Map fehlt).
        3. Erweiterbarkeit (ROI-Crop, dtype-Normalisierung, optional smoothing), ohne camera_1 zu verändern.
        4. Reproduzierbarkeit: du kannst im Artifact-Run-Provenance festhalten, ob remap angewendet wurde.
    Damit ist es als „Sicherheitsmaßnahme“ und als „Design for Reuse“ sehr gut begründbar.
"""
# src/foosball_skill_sequencing/computer_vision_3/preprocessing.py
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple, Dict, Any

import numpy as np
import cv2


class PreprocessStatus(str, Enum):
    OK = "ok"
    EMPTY_FRAME = "empty_frame"
    INVALID_DTYPE = "invalid_dtype"
    INVALID_SHAPE = "invalid_shape"
    COMBINED_MAP_MISSING = "combined_map_missing"
    COMBINED_MAP_INVALID = "combined_map_invalid"
    REMAP_FAILED = "remap_failed"
    ROI_INVALID = "roi_invalid"


@dataclass(frozen=True)
class PreprocessResult:
    image: Optional[np.ndarray]
    status: PreprocessStatus
    applied_remap: bool
    meta: Dict[str, Any]


@dataclass(frozen=True)
class PreprocessPolicy:
    input_is_calibrated: bool = True
    fail_on_error: bool = False

    roi: Optional[Tuple[int, int, int, int]] = None
    normalize_to_uint8: bool = False
    gaussian_blur_ksize: Optional[int] = None


def preprocess_frame(
    frame: np.ndarray,
    *,
    policy: PreprocessPolicy,
    combined_map: Optional[np.ndarray] = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> PreprocessResult:
    meta: Dict[str, Any] = {
        "input_is_calibrated": policy.input_is_calibrated,
        "applied_remap": False,
        "roi_applied": False,
        "normalize_to_uint8": policy.normalize_to_uint8,
        "gaussian_blur_ksize": policy.gaussian_blur_ksize,
    }

    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return _finish(None, PreprocessStatus.EMPTY_FRAME, meta, policy.fail_on_error)

    if frame.ndim not in (2, 3):
        meta["frame_shape"] = tuple(frame.shape)
        return _finish(None, PreprocessStatus.INVALID_SHAPE, meta, policy.fail_on_error)

    if frame.dtype != np.uint8 and not policy.normalize_to_uint8:
        meta["frame_dtype"] = str(frame.dtype)
        return _finish(None, PreprocessStatus.INVALID_DTYPE, meta, policy.fail_on_error)

    img = frame

    if not policy.input_is_calibrated:
        if combined_map is None:
            return _finish(None, PreprocessStatus.COMBINED_MAP_MISSING, meta, policy.fail_on_error)
        if not isinstance(combined_map, np.ndarray) or combined_map.size == 0:
            return _finish(None, PreprocessStatus.COMBINED_MAP_INVALID, meta, policy.fail_on_error)

        try:
            img = cv2.remap(img, combined_map, None, interpolation=interpolation)
            meta["applied_remap"] = True
        except Exception as e:
            meta["remap_exception"] = repr(e)
            return _finish(None, PreprocessStatus.REMAP_FAILED, meta, policy.fail_on_error)

    if policy.roi is not None:
        x, y, w, h = policy.roi
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            meta["roi"] = policy.roi
            return _finish(None, PreprocessStatus.ROI_INVALID, meta, policy.fail_on_error)

        H, W = img.shape[:2]
        if x + w > W or y + h > H:
            meta["roi"] = policy.roi
            meta["image_shape"] = (H, W)
            return _finish(None, PreprocessStatus.ROI_INVALID, meta, policy.fail_on_error)

        img = img[y : y + h, x : x + w]
        meta["roi_applied"] = True
        meta["roi"] = policy.roi

    if img.dtype != np.uint8 and policy.normalize_to_uint8:
        img = _normalize_to_uint8(img)
        meta["normalized"] = True
    else:
        meta["normalized"] = False

    if policy.gaussian_blur_ksize is not None:
        k = int(policy.gaussian_blur_ksize)
        if k <= 0 or k % 2 == 0:
            meta["gaussian_blur_ksize"] = policy.gaussian_blur_ksize
            return _finish(None, PreprocessStatus.INVALID_SHAPE, meta, policy.fail_on_error)
        img = cv2.GaussianBlur(img, (k, k), 0)

    return PreprocessResult(image=img, status=PreprocessStatus.OK, applied_remap=bool(meta["applied_remap"]), meta=meta)


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    arr = img.astype(np.float32, copy=False)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    scaled = (arr - vmin) * (255.0 / (vmax - vmin))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _finish(img, status: PreprocessStatus, meta: Dict[str, Any], fail_on_error: bool) -> PreprocessResult:
    meta["status"] = status.value
    if fail_on_error and status != PreprocessStatus.OK:
        raise RuntimeError(f"Preprocessing failed: {status.value} | meta={meta}")
    return PreprocessResult(image=img, status=status, applied_remap=bool(meta.get("applied_remap", False)), meta=meta)
