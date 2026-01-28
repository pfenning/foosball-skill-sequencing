"""
Nicht benutzt, da das nur notwendig ist, um die Kamera zu kalibrieren!!
"""


"""camera_1.factory

Canonical construction helpers for camera devices.

Rationale
---------
Downstream modules should not directly instantiate the low-level BaslerDevice,
because that makes it difficult to:
  - attach cross-cutting concerns (calibration, profiling, tracing)
  - enforce project conventions (active calibration, metadata fields)
  - swap to simulation devices

The factory returns a device compatible with FrameGrabber.
"""

from pathlib import Path
from typing import Optional

from .basler_device import BaslerDevice
from .calibrated_device import CalibratedDevice
from .camera_config import CameraConfig


def build_device(
    camera_cfg: CameraConfig,
    *,
    calibrated: bool = True,
    calib_dir: Optional[Path] = None,
):
    """
    Build a camera device.

    Parameters
    ----------
    calibrated:
        If True (default), wrap the device with CalibratedDevice, which applies the
        active calibration_2 product when available.
    calib_dir:
        Optional explicit artifacts/calibrations/<CALIB_ID> directory override.
    """
    raw = BaslerDevice(camera_cfg)
    return CalibratedDevice(raw, calib_dir=calib_dir, apply_calibration=calibrated) if calibrated else raw