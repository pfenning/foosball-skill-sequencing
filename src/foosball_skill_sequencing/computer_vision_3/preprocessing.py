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
    """
    Result of preprocessing policy.

    - image: output frame to be fed into the CV pipeline (mono/grayscale or whatever upstream provides)
    - status: high-level QC status
    - applied_remap: True iff raw->calibrated remap was applied
    - meta: structured metadata to be written to /artifacts/ (NOT raw data)
    """
    image: Optional[np.ndarray]
    status: PreprocessStatus
    applied_remap: bool
    meta: Dict[str, Any]


@dataclass(frozen=True)
class PreprocessPolicy:
    """
    Policy configuration for preprocessing.

    Default expectation:
      - input_is_calibrated = True  -> no-op (only QC checks)
    Optional mode:
      - input_is_calibrated = False -> remap via combined_map (raw->calibrated)

    Notes:
    - roi is in (x, y, w, h) pixel coordinates and is applied AFTER remap (or after no-op).
    - normalize_to_uint8 can be used if upstream may provide non-uint8.
    - gaussian_blur_ksize set to None disables smoothing.
    """
    input_is_calibrated: bool = True
    fail_on_error: bool = False

    roi: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)
    normalize_to_uint8: bool = False
    gaussian_blur_ksize: Optional[int] = None  # must be odd if set


def preprocess_frame(
    frame: np.ndarray,
    *,
    policy: PreprocessPolicy,
    combined_map: Optional[np.ndarray] = None,
    interpolation: int = cv2.INTER_LINEAR,
) -> PreprocessResult:
    """
    Apply preprocessing according to the policy.

    Policy:
      - If policy.input_is_calibrated: no-op (QC + optional ROI/normalize/blur)
      - Else: require combined_map -> cv2.remap(frame, combined_map, ...) -> calibrated output

    combined_map expectations:
      - Either OpenCV "combined map" with shape (H, W, 2) float32 (x,y) mapping
        OR a valid cv2.remap map representation compatible with cv2.remap.
    """
    meta: Dict[str, Any] = {
        "input_is_calibrated": policy.input_is_calibrated,
        "applied_remap": False,
        "roi_applied": False,
        "normalize_to_uint8": policy.normalize_to_uint8,
        "gaussian_blur_ksize": policy.gaussian_blur_ksize,
    }

    # -------------------------
    # Basic validation
    # -------------------------
    if frame is None or not isinstance(frame, np.ndarray):
        return _finish(None, PreprocessStatus.EMPTY_FRAME, meta, policy.fail_on_error)

    if frame.size == 0:
        return _finish(None, PreprocessStatus.EMPTY_FRAME, meta, policy.fail_on_error)

    if frame.ndim not in (2, 3):
        meta["frame_ndim"] = int(frame.ndim)
        meta["frame_shape"] = tuple(frame.shape)
        return _finish(None, PreprocessStatus.INVALID_SHAPE, meta, policy.fail_on_error)

    # Accept uint8 by default; other dtypes optionally normalized.
    if frame.dtype != np.uint8 and not policy.normalize_to_uint8:
        meta["frame_dtype"] = str(frame.dtype)
        return _finish(None, PreprocessStatus.INVALID_DTYPE, meta, policy.fail_on_error)

    img = frame

    # -------------------------
    # Optional raw->calibrated remap
    # -------------------------
    if not policy.input_is_calibrated:
        if combined_map is None:
            return _finish(None, PreprocessStatus.COMBINED_MAP_MISSING, meta, policy.fail_on_error)

        if not isinstance(combined_map, np.ndarray) or combined_map.size == 0:
            meta["combined_map_type"] = str(type(combined_map))
            return _finish(None, PreprocessStatus.COMBINED_MAP_INVALID, meta, policy.fail_on_error)

        try:
            # Support "combined map" (H,W,2) float32 or a compatible map for cv2.remap.
            # If the map is (H,W,2), pass as map1; map2=None.
            remapped = cv2.remap(img, combined_map, None, interpolation=interpolation)
            img = remapped
            meta["applied_remap"] = True
        except Exception as e:
            meta["remap_exception"] = repr(e)
            return _finish(None, PreprocessStatus.REMAP_FAILED, meta, policy.fail_on_error)

    # -------------------------
    # Optional ROI crop
    # -------------------------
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

    # -------------------------
    # Optional dtype normalization
    # -------------------------
    if img.dtype != np.uint8 and policy.normalize_to_uint8:
        img = _normalize_to_uint8(img)
        meta["normalized"] = True
    else:
        meta["normalized"] = False

    # -------------------------
    # Optional smoothing
    # -------------------------
    if policy.gaussian_blur_ksize is not None:
        k = int(policy.gaussian_blur_ksize)
        if k <= 0 or k % 2 == 0:
            # enforce valid kernel, treat as policy error
            meta["gaussian_blur_ksize"] = policy.gaussian_blur_ksize
            return _finish(None, PreprocessStatus.INVALID_SHAPE, meta, policy.fail_on_error)

        img = cv2.GaussianBlur(img, (k, k), 0)

    return PreprocessResult(
        image=img,
        status=PreprocessStatus.OK,
        applied_remap=bool(meta["applied_remap"]),
        meta=meta,
    )


def _normalize_to_uint8(img: np.ndarray) -> np.ndarray:
    """
    Robust min-max normalization to uint8.
    Intended for controlled scenarios; for scientific evaluation you may want
    to log normalization parameters (min/max) in meta upstream.
    """
    arr = img.astype(np.float32, copy=False)
    vmin = float(np.nanmin(arr))
    vmax = float(np.nanmax(arr))
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
        # fallback: clip
        out = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        return out
    scaled = (arr - vmin) * (255.0 / (vmax - vmin))
    return np.clip(scaled, 0.0, 255.0).astype(np.uint8)


def _finish(
    img: Optional[np.ndarray],
    status: PreprocessStatus,
    meta: Dict[str, Any],
    fail_on_error: bool,
) -> PreprocessResult:
    meta["status"] = status.value
    if fail_on_error and status != PreprocessStatus.OK:
        raise RuntimeError(f"Preprocessing failed: {status.value} | meta={meta}")
    return PreprocessResult(image=img, status=status, applied_remap=bool(meta.get("applied_remap", False)), meta=meta)
