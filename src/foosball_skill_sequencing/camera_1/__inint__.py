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
from .simulation import MockCameraDevice

self._producer_exc: Exception | None = None
self._producer_exc_str: str | None = None

__all__ = [
    "Frame",
    "FrameGrabber",
    "GrabberStats",
    "MockCameraDevice",
]