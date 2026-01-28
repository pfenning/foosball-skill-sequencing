"""
Device-Adapter (pypylon)
-> kapselt Zugriff auf eine Basler-Kamera via pypylon
-> stellt nach außen eine sehr kleine, stabile API bereit:
    open()
        Kamera finden, öffnen, konfigurieren, Grabbing starten
    grab()
        genau EIN Bild holen, als ``Frame```zurückgeben
    close()
        Grabbing stoppen, Kamera schließen
    is_open()
        Status
"""

from dataclasses import dataclass
import time
import numpy as np
from typing import Any, Callable, Optional, TypeVar

try:
    from pypylon import pylon as py
except Exception as e:  # pragma: no cover
    py = None  # type: ignore[assignment]
    _PYPYLON_IMPORT_ERROR = e

from foosball_skill_sequencing.acquisition.types import Frame

T = TypeVar("T")



@dataclass(frozen=True)
class BaslerRuntimeMeta:
    """
    Optional: additional metadata emitted by the adapter.
    Read-only Geräteinformationen, die man aus ``GetDeviceInfo()`` bekommt
    => PROVENANCE
    """
    device_model: Optional[str] = None
    device_vendor: Optional[str] = None
    device_serial: Optional[str] = None


class BaslerDevice:
    """
    Minimal Basler/Pylon device adapter that matches the CameraDevice protocol:

        open() / close() / is_open() / grab() -> Frame

    Design goals:
    - Use Basler camera as acquisition source without rewriting your legacy CV.
    - Provide a stable Frame object (image + timestamps + metadata).
    - Keep configuration via a lightweight dict-like object (works with your config models).

    Notes on timestamps:
    - Pylon GrabResult.TimeStamp exists, but its unit can be camera-dependent (often "camera ticks").
      To avoid mislabeling, this adapter stores it in camera_meta["device_timestamp"] and sets
      Frame.ts_device_ns = None unless you explicitly implement a validated conversion.
    """

    def __init__(self, cfg: Any) -> None:
        """
        cfg is expected to provide (attribute or dict-style) the following fields:
          - serial_number (optional)
          - pixel_format (e.g., "Mono8")
          - exposure_time_us (float)
          - acquisition_fps (float)
          - roi.width, roi.height, roi.offset_x, roi.offset_y
          - buffer_count (int)
          - debug_on (bool)

        This matches the CameraConfig shape you already use conceptually.

        'Any' in case a simple dict-structure will be submitted
        """
        if py is None:  # pragma: no cover
            raise ImportError(
                "pypylon is not available in the current environment."
            ) from _PYPYLON_IMPORT_ERROR

        self._cfg = cfg
        self._cam: Optional["py.InstantCamera"] = None
        self._is_open: bool = False
        self._frame_id: int = 0

        # Converter to numpy arrays
        #   Pylon liefert Rohformate
        #   für stabile Verarbeitung wird hier immer auf Mono8 konvertiert
        self._converter = py.ImageFormatConverter()
        # We default to Mono8 output for downstream stability.
        self._converter.OutputPixelFormat = py.PixelType_Mono8
        self._converter.OutputBitAlignment = py.OutputBitAlignment_MsbAligned

        self.runtime_meta = BaslerRuntimeMeta()

    # -------------------------
    # Public API
    # -------------------------
    def open(self) -> None:
        if self._is_open:
            return

        cam = self._create_camera()
        cam.Open()

        self._apply_config(cam)

        # try:
        #     print("[BASLER] Width/Height/OffsetX/OffsetY:",
        #           cam.Width.GetValue(), cam.Height.GetValue(),
        #           cam.OffsetX.GetValue(), cam.OffsetY.GetValue())
        # except Exception:
        #     pass

        buf = _get(self._cfg, "buffer_count", default=None)
        if buf is not None:
            try:
                cam.MaxNumBuffer = int(buf)
            except Exception:
                pass

        # Ensure no previous grabbing is active
        try:
            if cam.IsGrabbing():
                cam.StopGrabbing()
        except Exception:
            pass

        # CRITICAL: ProvidedByUser to avoid "already a thread waiting for a result"
        try:
            cam.StartGrabbing(py.GrabStrategy_LatestImageOnly, py.GrabLoop_ProvidedByUser)
        except Exception:
            cam.StartGrabbing(py.GrabStrategy_OneByOne, py.GrabLoop_ProvidedByUser)

        self._populate_runtime_meta(cam)

        self._cam = cam
        self._frame_id = 0
        self._is_open = True

    def close(self) -> None:
        if not self._is_open:
            return
        assert self._cam is not None

        try:
            if self._cam.IsGrabbing():
                self._cam.StopGrabbing()
        except Exception:
            pass

        try:
            if self._cam.IsOpen():
                self._cam.Close()
        except Exception:
            pass

        self._cam = None
        self._is_open = False

    def is_open(self) -> bool:
        return self._is_open

    def grab(self, timeout_ms: int = 2000) -> Frame:
        if not self._is_open or self._cam is None:
            raise RuntimeError("BaslerDevice is not open(). Call open() first.")

        ts_host_s = time.perf_counter()
        grab = self._cam.RetrieveResult(timeout_ms, py.TimeoutHandling_ThrowException)

        try:
            if not grab.GrabSucceeded():
                msg = (
                    f"Grab failed. ErrorCode={getattr(grab, 'ErrorCode', None)} "
                    f"ErrorDescription={getattr(grab, 'ErrorDescription', None)}"
                )
                raise RuntimeError(msg)

            img = self._to_numpy_mono8(grab)

            device_ts = None
            try:
                device_ts = int(grab.TimeStamp)  # unit may be camera ticks
            except Exception:
                device_ts = None

            camera_meta = self._build_camera_meta(device_ts_raw=device_ts)

            frame = Frame(
                image=img,
                ts_host_s=ts_host_s,
                ts_device_ns=None,
                frame_id=self._frame_id,
                camera_meta=camera_meta,
            )
            self._frame_id += 1
            return frame

        finally:
            try:
                grab.Release()
            except Exception:
                pass


    # -------------------------
    # Internals
    # -------------------------
    def _create_camera(self) -> "py.InstantCamera":
        """
        Ablauf:
            enumeriert alle devices
            wenn ``serial_number`` is set: focused selection
            else: choose first device
        :return:
        """
        serial = _get(self._cfg, "serial_number", default=None)

        tl_factory = py.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        if not devices:
            raise RuntimeError("No Basler/Pylon devices found.")

        if serial:
            for dev_info in devices:
                try:
                    if dev_info.GetSerialNumber() == serial:
                        return py.InstantCamera(tl_factory.CreateDevice(dev_info))
                except Exception:
                    continue
            raise RuntimeError(f"Basler device with serial_number='{serial}' not found.")

        # Default: first device
        return py.InstantCamera(tl_factory.CreateDevice(devices[0]))

    def _apply_config(self, cam: "py.InstantCamera") -> None:
        """
        trying to set typical Pylon-Properties, but errors will be "swallowed"
        enumeration ROI:
            - offset to 0 for a short time (so that width/height will be possible)
            - set width/height
            - reset offset

        config is supposed to give:
            - exposure time
            - acqusition frame rate
            - width/eight/offsetx/offsety
            - pixel_format

        :param cam:
        :return:
        """
        # Pixel format (best-effort)
        pixel_format = _get(self._cfg, "pixel_format", default="Mono8")
        try:
            cam.PixelFormat.SetValue(str(pixel_format))
        except Exception:
            # Some cameras require selecting from enum; ignore if unsupported
            pass

        # Exposure time (microseconds)
        exposure_us = _get(self._cfg, "exposure_time_us", default=None)
        if exposure_us is not None:
            try:
                cam.ExposureAuto.SetValue("Off")
            except Exception:
                pass
            try:
                cam.ExposureTime.SetValue(float(exposure_us))
            except Exception:
                pass

        # FPS
        fps = _get(self._cfg, "acquisition_fps", default=None)
        if fps is not None:
            # For many Basler cameras: enable AcquisitionFrameRate first.
            try:
                cam.AcquisitionFrameRateEnable.SetValue(True)
            except Exception:
                pass
            try:
                cam.AcquisitionFrameRate.SetValue(float(fps))
            except Exception:
                pass

        # ROI (careful with ordering: offsets typically depend on width/height constraints)
        roi = _get(self._cfg, "roi", default=None)
        if roi is not None:
            w = _get(roi, "width", default=None)
            h = _get(roi, "height", default=None)
            ox = _get(roi, "offset_x", default=0)
            oy = _get(roi, "offset_y", default=0)

            # Many cameras require offsets set after width/height; some require reset offsets to 0 before changing size.
            try:
                if hasattr(cam, "OffsetX"):
                    cam.OffsetX.SetValue(0)
                if hasattr(cam, "OffsetY"):
                    cam.OffsetY.SetValue(0)
            except Exception:
                pass

            if w is not None:
                try:
                    cam.Width.SetValue(int(w))
                except Exception:
                    pass
            if h is not None:
                try:
                    cam.Height.SetValue(int(h))
                except Exception:
                    pass
            try:
                if ox is not None and hasattr(cam, "OffsetX"):
                    cam.OffsetX.SetValue(int(ox))
                if oy is not None and hasattr(cam, "OffsetY"):
                    cam.OffsetY.SetValue(int(oy))
            except Exception:
                pass

    def _populate_runtime_meta(self, cam: "py.InstantCamera") -> None:
        try:
            info = cam.GetDeviceInfo()
            self.runtime_meta = BaslerRuntimeMeta(
                device_model=_safe_call(info.GetModelName),
                device_vendor=_safe_call(info.GetVendorName),
                device_serial=_safe_call(info.GetSerialNumber),
            )
        except Exception:
            pass

    def _build_camera_meta(self, device_ts_raw: Optional[int]) -> dict[str, Any]:
        roi = _get(self._cfg, "roi", default=None)
        roi_dict = None
        if roi is not None:
            roi_dict = {
                "width": _get(roi, "width", default=None),
                "height": _get(roi, "height", default=None),
                "offset_x": _get(roi, "offset_x", default=None),
                "offset_y": _get(roi, "offset_y", default=None),
            }

        return {
            "device": "basler_pylon",
            "serial_number": self.runtime_meta.device_serial or _get(self._cfg, "serial_number", default=None),
            "model": self.runtime_meta.device_model,
            "vendor": self.runtime_meta.device_vendor,
            "pixel_format_requested": _get(self._cfg, "pixel_format", default=None),
            "exposure_time_us": _get(self._cfg, "exposure_time_us", default=None),
            "acquisition_fps": _get(self._cfg, "acquisition_fps", default=None),
            "roi": roi_dict,
            "device_timestamp_raw": device_ts_raw,
            "device_timestamp_unit": "camera_ticks_or_device_units",
        }


    def _to_numpy_mono8(self, grab) -> np.ndarray:
        """
        Convert a Pylon GrabResult into a 2D uint8 numpy image (Mono8).

        Guarantees:
          - dtype uint8
          - shape (H, W)
        """
        # Preferred path: ImageFormatConverter
        try:
            converted = self._converter.Convert(grab)
            img = converted.GetArray()
        except Exception:
            # Fallback: direct access (may already be numpy)
            try:
                img = grab.Array  # some Pylon versions provide this
            except Exception as e:
                raise RuntimeError("Failed to extract image array from GrabResult.") from e

        if not isinstance(img, np.ndarray):
            img = np.asarray(img)

        # Convert dtype
        if img.dtype != np.uint8:
            img = img.astype(np.uint8, copy=False)

        # Ensure 2D
        if img.ndim == 3:
            # Common cases: (H, W, 1) -> (H, W)
            if img.shape[2] == 1:
                img = img[:, :, 0]
            else:
                # If color slips through, force grayscale by taking first channel
                # (or implement a proper conversion if needed)
                img = img[:, :, 0]

        if img.ndim != 2:
            raise RuntimeError(f"Expected 2D mono image, got shape {img.shape}")

        return img


def _get(obj: Any, key: str, default: Any = None) -> Any:
    """
    Robust getter for:
      - dict-like objects
      - pydantic models / dataclasses / objects with attributes
      - fallback to __getitem__
    """
    if obj is None:
        return default

    # dict-like
    if isinstance(obj, dict):
        return obj.get(key, default)

    # attribute access (pydantic model, dataclass, plain object)
    if hasattr(obj, key):
        return getattr(obj, key)

    # item access fallback
    try:
        return obj[key]  # type: ignore[index]
    except Exception:
        return default

def _safe_call(fn: Callable[[], T]) -> Optional[T]:
    try:
        return fn()
    except Exception:
        return None