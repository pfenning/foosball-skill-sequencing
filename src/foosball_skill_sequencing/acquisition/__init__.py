"""
Zielzustand:
    > loop-lauffähig
    > deterministische Metadaten pro Frame
        - Host-/Device-Timestamps
        - Frame-ID
        - Kamera-Settings
    > Backpressure/Drop-Policy unterstützt
    > tests mit Basler/Pylon oder mit Mock-Kamera (Sim)
"""


from .types import Frame
from .frame_grabber import FrameGrabber, GrabberStats
# from .simulation import MockCameraDevice


__all__ = ["Frame", "FrameGrabber", "GrabberStats"] # "CalibratedDevice"
# from .calibrated_device import CalibratedDevice

from .basler_camera.factory import build_device
__all__.append("build_device")


# # src/foosball_skill_sequencing/acquisition/__init__.py
#
# """
# Acquisition package.
#
# Exports are intentionally explicit to avoid stale legacy names.
# """
#
# from .types import (
#     FrameRecord,
#     CameraRuntimeInfo,
#     RunStartRecord,
#     RunIntegrity,
#     utc_now_rfc3339_micro,
# )
#
# __all__ = [
#     "FrameRecord",
#     "CameraRuntimeInfo",
#     "RunStartRecord",
#     "RunIntegrity",
#     "utc_now_rfc3339_micro",
# ]
