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
