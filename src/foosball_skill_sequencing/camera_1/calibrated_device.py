"""camera_1.calibrated_device

Purpose
-------
Provide a thin, best-practice wrapper that *optionally* applies the latest
calibration_2 product (undistort + homography via combined_map) to every frame.

Design requirements (project-specific)
--------------------------------------
- Default output must be *calibrated* (if a calibration product is available).
- It must remain possible to obtain the *raw / uncalibrated* frames, because
  calibration_2 itself is computed from an uncalibrated base frame.
- No signature changes to the existing FrameGrabber/CameraDevice protocol.
  Therefore:
    * grab()      -> calibrated-by-default
    * grab_raw()  -> explicit raw access

Loading convention
------------------
The active calibration is resolved via foosball_skill_sequencing.calibration_2.registry.
If no active calibration is set or artifacts are missing, the wrapper becomes a pass-through.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np

try:
    import cv2
except Exception as e:  # pragma: no cover
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR = e

from .types import Frame
from foosball_skill_sequencing.calibration_2.io import load_calibration_product
from foosball_skill_sequencing.calibration_2.registry import resolve_active_calibration_dir


class CameraDevice(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def is_open(self) -> bool: ...
    def grab(self, *args: Any, **kwargs: Any) -> Frame: ...


@dataclass(frozen=True, slots=True)
class CalibrationRuntime:
    applied: bool
    calib_id: Optional[str] = None
    artifacts_dir: Optional[str] = None
    interpolation: Optional[str] = None


class CalibratedDevice:
    """
    Wraps an existing camera device and applies the active calibration_2 product.

    Notes
    -----
    - The underlying device remains the single source of truth for acquisition.
    - Calibration is purely an image-space transformation (cv2.remap with combined_map).
    - If cv2 is unavailable, initialization fails early (explicit and deterministic).
    """

    def __init__(
        self,
        device: CameraDevice,
        *,
        calib_dir: Optional[Path] = None,
        apply_calibration: bool = True,
    ) -> None:
        if cv2 is None:  # pragma: no cover
            raise ImportError("opencv-python (cv2) is required for calibrated streaming") from _CV2_IMPORT_ERROR

        self._device = device
        self._apply = bool(apply_calibration)

        # Resolve calibration dir
        resolved_dir = calib_dir
        if resolved_dir is None:
            resolved_dir = resolve_active_calibration_dir()

        self._calib_dir = resolved_dir

        self._combined_map: Optional[np.ndarray] = None
        self._interp: str = "linear"
        self._runtime = CalibrationRuntime(applied=False)

        if self._apply and self._calib_dir is not None and self._calib_dir.exists():
            prod = load_calibration_product(self._calib_dir)
            self._combined_map = prod.combined_map
            # prefer metadata interpolation if available; fallback to linear
            try:
                self._interp = str(prod.metadata.get("interpolation", "linear")).lower()
            except Exception:
                self._interp = "linear"

            self._runtime = CalibrationRuntime(
                applied=True,
                calib_id=str(prod.calib_id),
                artifacts_dir=str(prod.artifacts_dir),
                interpolation=self._interp,
            )

    # -------------------------
    # passthrough lifecycle
    # -------------------------
    def open(self) -> None:
        self._device.open()

    def close(self) -> None:
        self._device.close()

    def is_open(self) -> bool:
        return self._device.is_open()

    # -------------------------
    # grabbing API
    # -------------------------
    def grab_raw(self, *args: Any, **kwargs: Any) -> Frame:
        """Always return the raw frame coming from the underlying device."""
        return self._device.grab(*args, **kwargs)

    def grab(self, *args: Any, **kwargs: Any) -> Frame:
        """
        Return a calibrated frame by default (if calibration artifacts are available).

        If no calibration product is available, returns the raw frame unchanged.
        """
        raw = self._device.grab(*args, **kwargs)

        if not (self._apply and self._combined_map is not None and self._runtime.applied):
            meta = dict(raw.camera_meta or {})
            meta["calibration"] = {
                "applied": False,
                "reason": "no_active_calibration" if self._calib_dir is None else "calibration_disabled",
            }
            return Frame(
                image=raw.image,
                ts_host_s=raw.ts_host_s,
                ts_device_ns=raw.ts_device_ns,
                frame_id=raw.frame_id,
                camera_meta=meta,
            )

        interp = cv2.INTER_LINEAR if self._interp == "linear" else cv2.INTER_NEAREST
        img_cal = cv2.remap(raw.image, self._combined_map, None, interp)

        meta = dict(raw.camera_meta or {})
        meta["calibration"] = {
            "applied": True,
            "calib_id": self._runtime.calib_id,
            "artifacts_dir": self._runtime.artifacts_dir,
            "interpolation": self._runtime.interpolation,
        }

        return Frame(
            image=img_cal,
            ts_host_s=raw.ts_host_s,
            ts_device_ns=raw.ts_device_ns,
            frame_id=raw.frame_id,
            camera_meta=meta,
        )

    # -------------------------
    # diagnostics
    # -------------------------
    def calibration_runtime(self) -> CalibrationRuntime:
        return self._runtime