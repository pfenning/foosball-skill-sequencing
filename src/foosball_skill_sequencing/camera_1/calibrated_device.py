# """camera_1.calibrated_device
#
# Purpose
# -------
# Provide a thin, best-practice wrapper that *optionally* applies the latest
# calibration_2 product (undistort + homography via combined_map) to every frame.
#
# Design requirements (project-specific)
# --------------------------------------
# - Default output must be *calibrated* (if a calibration product is available).
# - It must remain possible to obtain the *raw / uncalibrated* frames, because
#   calibration_2 itself is computed from an uncalibrated base frame.
# - No signature changes to the existing FrameGrabber/CameraDevice protocol.
#   Therefore:
#     * grab()      -> calibrated-by-default
#     * grab_raw()  -> explicit raw access
#
# Loading convention
# ------------------
# The active calibration is resolved via foosball_skill_sequencing.calibration_2.registry.
# If no active calibration is set or artifacts are missing, the wrapper becomes a pass-through.
# """
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Optional, Protocol
#
# import numpy as np
#
# try:
#     import cv2
# except Exception as e:  # pragma: no cover
#     cv2 = None  # type: ignore[assignment]
#     _CV2_IMPORT_ERROR = e
#
# from .types import Frame
# from foosball_skill_sequencing.calibration_2.io import load_calibration_product
# from foosball_skill_sequencing.calibration_2.registry import resolve_active_calibration_dir
#
#
# class CameraDevice(Protocol):
#     def open(self) -> None: ...
#     def close(self) -> None: ...
#     def is_open(self) -> bool: ...
#     def grab(self, *args: Any, **kwargs: Any) -> Frame: ...
#
#
# @dataclass(frozen=True, slots=True)
# class CalibrationRuntime:
#     applied: bool
#     calib_id: Optional[str] = None
#     artifacts_dir: Optional[str] = None
#     interpolation: Optional[str] = None
#
#
# class CalibratedDevice:
#     """
#     Wraps an existing camera device and applies the active calibration_2 product.
#
#     Notes
#     -----
#     - The underlying device remains the single source of truth for acquisition.
#     - Calibration is purely an image-space transformation (cv2.remap with combined_map).
#     - If cv2 is unavailable, initialization fails early (explicit and deterministic).
#     """
#
#     def __init__(
#         self,
#         device: CameraDevice,
#         *,
#         calib_dir: Optional[Path] = None,
#         apply_calibration: bool = True,
#     ) -> None:
#         if cv2 is None:  # pragma: no cover
#             raise ImportError("opencv-python (cv2) is required for calibrated streaming") from _CV2_IMPORT_ERROR
#
#         self._device = device
#         self._apply = bool(apply_calibration)
#
#         # Resolve calibration dir
#         resolved_dir = calib_dir
#         if resolved_dir is None:
#             resolved_dir = resolve_active_calibration_dir()
#
#         self._calib_dir = resolved_dir
#
#         self._combined_map: Optional[np.ndarray] = None
#         self._interp: str = "linear"
#         self._runtime = CalibrationRuntime(applied=False)
#
#         if self._apply and self._calib_dir is not None and self._calib_dir.exists():
#             prod = load_calibration_product(self._calib_dir)
#             self._combined_map = prod.combined_map
#
#             cm = self._combined_map
#
#             # combined_map muss (H,W,2) sein
#             if cm is None or cm.ndim != 3 or cm.shape[2] != 2:
#                 raise RuntimeError(f"Invalid combined_map shape: {None if cm is None else cm.shape}")
#
#             # dtype muss zu cv2.remap passen: float32 (CV_32FC2) oder int16 (CV_16SC2)
#             if cm.dtype not in (np.float32, np.int16):
#                 # fail-open wäre auch möglich: cm = cm.astype(np.float32)
#                 raise RuntimeError(f"Invalid combined_map dtype: {cm.dtype} (expected float32 or int16)")
#
#             # Optional: contiguous (sicher)
#             if not cm.flags["C_CONTIGUOUS"]:
#                 self._combined_map = cm.copy()
#
#             # prefer metadata interpolation if available; fallback to linear
#             try:
#                 self._interp = str(prod.metadata.get("interpolation", "linear")).lower()
#             except Exception:
#                 self._interp = "linear"
#
#             self._runtime = CalibrationRuntime(
#                 applied=True,
#                 calib_id=str(prod.calib_id),
#                 artifacts_dir=str(prod.artifacts_dir),
#                 interpolation=self._interp,
#             )
#
#     # -------------------------
#     # passthrough lifecycle
#     # -------------------------
#     def open(self) -> None:
#         self._device.open()
#
#     def close(self) -> None:
#         self._device.close()
#
#     def is_open(self) -> bool:
#         return self._device.is_open()
#
#     # -------------------------
#     # grabbing API
#     # -------------------------
#     def grab_raw(self, *args: Any, **kwargs: Any) -> Frame:
#         """Always return the raw frame coming from the underlying device."""
#         return self._device.grab(*args, **kwargs)
#
#     def grab(self, *args: Any, **kwargs: Any) -> Frame:
#         """
#         Return a calibrated frame by default (if calibration artifacts are available).
#
#         If no calibration product is available, returns the raw frame unchanged.
#         """
#         raw = self._device.grab(*args, **kwargs)
#
#         if not (self._apply and self._combined_map is not None and self._runtime.applied):
#             meta = dict(raw.camera_meta or {})
#             meta["calibration"] = {
#                 "applied": False,
#                 "reason": "no_active_calibration" if self._calib_dir is None else "calibration_disabled",
#             }
#             return Frame(
#                 image=raw.image,
#                 ts_host_s=raw.ts_host_s,
#                 ts_device_ns=raw.ts_device_ns,
#                 frame_id=raw.frame_id,
#                 camera_meta=meta,
#             )
#
#         interp = cv2.INTER_LINEAR if self._interp == "linear" else cv2.INTER_NEAREST
#         # img_cal = cv2.remap(raw.image, self._combined_map, None, interp)
#
#         try:
#             # img ist Mono8 (uint8), combined_map ist geprüft
#             img_cal = cv2.remap(img, self._combined_map, None, interp_flag)
#         except Exception as e:
#             # Fail-open: Kalibrierung deaktivieren, aber Stream weiterlaufen lassen
#             self._apply = False
#             self._runtime = CalibrationRuntime(
#                 applied=False,
#                 calib_id=str(prod.calib_id),
#                 artifacts_dir=str(prod.artifacts_dir),
#                 interpolation=self._interp,
#             )
#             # Wichtig: metadata mit Fehlermeldung
#             frame.camera_meta = frame.camera_meta or {}
#             frame.camera_meta["calibration"] = {
#                 "applied": False,
#                 "calib_id": str(prod.calib_id),
#                 "artifacts_dir": str(prod.artifacts_dir),
#                 "interpolation": self._interp,
#                 "error": repr(e),
#             }
#             return frame  # RAW frame unverändert
#
#
#
#         meta = dict(raw.camera_meta or {})
#         meta["calibration"] = {
#             "applied": True,
#             "calib_id": self._runtime.calib_id,
#             "artifacts_dir": self._runtime.artifacts_dir,
#             "interpolation": self._runtime.interpolation,
#         }
#
#         return Frame(
#             image=img_cal,
#             ts_host_s=raw.ts_host_s,
#             ts_device_ns=raw.ts_device_ns,
#             frame_id=raw.frame_id,
#             camera_meta=meta,
#         )
#
#     # -------------------------
#     # diagnostics
#     # -------------------------
#     def calibration_runtime(self) -> CalibrationRuntime:
#         return self._runtime


"""
camera_1.calibrated_device

Zweck
-----
Wrapper um ein beliebiges CameraDevice (BaslerDevice / Simulation), der optional
die aktive calibration_2 auf jedes Frame anwendet.

Designprinzipien (FDM/Best Practice)
-----------------------------------
- Default: kalibrierter Output, wenn eine aktive Kalibrierung vorhanden ist.
- Fail-open: Bei Fehlern (fehlende Artefakte, Shape/Dtype mismatch, cv2.remap Error)
  wird das RAW-Frame unverändert durchgereicht; Fehler wird in camera_meta dokumentiert.
- Keine Signaturänderungen am bestehenden Device/FrameGrabber-Protokoll:
    - grab()     -> calibrated-by-default
    - grab_raw() -> explizit raw
- Minimale Annahmen über calibration_2:
    load_calibration_product(calib_dir) liefert ein Objekt mit:
        - combined_map: np.ndarray (H,W,2), dtype float32 oder int16
        - calib_id: str
        - artifacts_dir: str|Path
        - metadata: dict (optional, mindestens interpolation)

Hinweis
-------
Wenn dein calibration_2 Contract abweicht, passe _load_product() entsprechend an.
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
    reason: Optional[str] = None  # z.B. "no_active_calibration", "shape_mismatch", "remap_error"


class CalibratedDevice:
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

        # Kalibrierungsquelle
        self._explicit_calib_dir = calib_dir
        self._calib_dir: Optional[Path] = None

        # Runtime calibration data
        self._combined_map: Optional[np.ndarray] = None
        self._interp: str = "linear"  # "linear" | "nearest"
        self._runtime = CalibrationRuntime(applied=False, reason="init")

        # Einmalig laden (später kann man optional „auto-reload“ ergänzen)
        self._init_calibration()

    # -------------------------
    # lifecycle passthrough
    # -------------------------
    def open(self) -> None:
        self._device.open()

    def close(self) -> None:
        self._device.close()

    def is_open(self) -> bool:
        return self._device.is_open()

    # -------------------------
    # public API
    # -------------------------
    def grab_raw(self, *args: Any, **kwargs: Any) -> Frame:
        return self._device.grab(*args, **kwargs)

    def grab(self, *args: Any, **kwargs: Any) -> Frame:
        raw = self._device.grab(*args, **kwargs)

        # Wenn Kalibrierung deaktiviert/fehlt: RAW durchreichen + meta markieren
        if not self._apply or self._combined_map is None or not self._runtime.applied:
            return self._with_calibration_meta(
                raw,
                applied=False,
                reason="calibration_disabled" if not self._apply else "no_active_calibration",
                error=None,
            )

        img = raw.image
        if img is None or (hasattr(img, "size") and img.size == 0):
            return self._with_calibration_meta(raw, applied=False, reason="empty_frame", error="empty_frame")

        # Safety: Contiguous für OpenCV
        if not img.flags["C_CONTIGUOUS"]:
            img_in = img.copy()
        else:
            img_in = img

        cm = self._combined_map
        assert cm is not None

        # Shape-Check: häufigste Ursache für "läuft raw, stirbt calibrated"
        h, w = img_in.shape[:2]
        mh, mw = cm.shape[:2]
        if (h, w) != (mh, mw):
            # Fail-open: RAW weiter, aber sauber dokumentieren
            return self._with_calibration_meta(
                raw,
                applied=False,
                reason="shape_mismatch",
                error=f"frame_shape={(h,w)} != combined_map_shape={(mh,mw)}",
            )

        # Interpolation
        interp_flag = cv2.INTER_LINEAR if self._interp == "linear" else cv2.INTER_NEAREST

        # Remap mit Fail-open
        try:
            img_cal = cv2.remap(img_in, cm, None, interp_flag)
        except Exception as e:
            return self._with_calibration_meta(
                raw,
                applied=False,
                reason="remap_error",
                error=repr(e),
            )

        # Erfolgsfall: calibrated Frame zurückgeben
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

    def calibration_runtime(self) -> CalibrationRuntime:
        return self._runtime

    # -------------------------
    # internal helpers
    # -------------------------
    def _init_calibration(self) -> None:
        """
        Lädt aktive Kalibrierung, setzt combined_map + runtime.
        """
        if not self._apply:
            self._runtime = CalibrationRuntime(applied=False, reason="apply_false")
            return

        calib_dir = self._resolve_calib_dir()
        self._calib_dir = calib_dir

        if calib_dir is None or not calib_dir.exists():
            self._combined_map = None
            self._runtime = CalibrationRuntime(applied=False, reason="no_active_calibration")
            return

        try:
            prod = self._load_product(calib_dir)
            combined_map = getattr(prod, "combined_map", None)
            if combined_map is None:
                raise RuntimeError("CalibrationProduct has no 'combined_map'")

            cm = np.asarray(combined_map)
            # dtype check für cv2.remap
            if cm.dtype not in (np.float32, np.int16):
                # Fail-open wäre möglich, aber besser deterministisch konvertieren:
                # default auf float32
                cm = cm.astype(np.float32, copy=False)

            # shape check: muss HxWx2 sein
            if cm.ndim != 3 or cm.shape[2] != 2:
                raise RuntimeError(f"combined_map must be (H,W,2), got shape={cm.shape}")

            if not cm.flags["C_CONTIGUOUS"]:
                cm = cm.copy()

            self._combined_map = cm

            # interpolation aus metadata, fallback linear
            meta = getattr(prod, "metadata", {}) or {}
            interp = str(meta.get("interpolation", "linear")).lower()
            if interp not in ("linear", "nearest"):
                interp = "linear"
            self._interp = interp

            self._runtime = CalibrationRuntime(
                applied=True,
                calib_id=str(getattr(prod, "calib_id", None)),
                artifacts_dir=str(getattr(prod, "artifacts_dir", calib_dir)),
                interpolation=self._interp,
                reason=None,
            )
        except Exception as e:
            # Fail-open: Kalibrierung deaktiviert, RAW weiter möglich
            self._combined_map = None
            self._runtime = CalibrationRuntime(applied=False, reason="load_failed")
            # Optional: hier könnte man loggen/printen, aber lieber deterministisch ohne Spam.

    def _resolve_calib_dir(self) -> Optional[Path]:
        """
        Priorität:
        1) explizit über factory (calib_dir)
        2) registry.resolve_active_calibration_dir() falls vorhanden
        3) registry.read_active_calibration_pointer() fallback + artifacts/calibrations/<calib_id>
        """
        if self._explicit_calib_dir is not None:
            return self._explicit_calib_dir

        # 2) resolve_active_calibration_dir (wenn vorhanden)
        try:
            from foosball_skill_sequencing.calibration_2.registry import resolve_active_calibration_dir  # type: ignore
            p = resolve_active_calibration_dir()
            if p is not None:
                return Path(p)
        except Exception:
            pass

        # 3) pointer fallback
        try:
            from foosball_skill_sequencing.calibration_2.registry import read_active_calibration_pointer  # type: ignore
            ptr = read_active_calibration_pointer()
            calib_id = ptr.get("calib_id") if isinstance(ptr, dict) else getattr(ptr, "calib_id", None)
            if calib_id:
                return Path("artifacts") / "calibrations" / str(calib_id)
        except Exception:
            pass

        return None

    def _load_product(self, calib_dir: Path):
        """
        Zentraler Adapter an calibration_2.io.
        """
        from foosball_skill_sequencing.calibration_2.io import load_calibration_product
        return load_calibration_product(calib_dir)

    def _with_calibration_meta(
        self,
        raw: Frame,
        *,
        applied: bool,
        reason: str,
        error: Optional[str],
    ) -> Frame:
        meta = dict(raw.camera_meta or {})
        cal_meta = {
            "applied": bool(applied),
            "reason": reason,
            "calib_id": self._runtime.calib_id,
            "artifacts_dir": self._runtime.artifacts_dir,
            "interpolation": self._runtime.interpolation,
        }
        if error is not None:
            cal_meta["error"] = error
        meta["calibration"] = cal_meta

        return Frame(
            image=raw.image,
            ts_host_s=raw.ts_host_s,
            ts_device_ns=raw.ts_device_ns,
            frame_id=raw.frame_id,
            camera_meta=meta,
        )
