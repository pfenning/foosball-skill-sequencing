# """
# Zielzustand:
#     > loop-lauffähig
#     > deterministische Metadaten pro Frame
#         - Host-/Device-Timestamps
#         - Frame-ID
#         - Kamera-Settings
#     > Backpressure/Drop-Policy unterstützt
#     > tests mit Basler/Pylon oder mit Mock-Kamera (Sim)
# """
#
#
# from .types import Frame
# from .frame_grabber import FrameGrabber, GrabberStats
# # from .simulation import MockCameraDevice
#
#
# __all__ = [
#     "Frame",
#     "FrameGrabber",
#     "GrabberStats",
#     # "MockCameraDevice",
# ]
# from .calibrated_device import CalibratedDevice
#
# __all__.append("CalibratedDevice")
#
# from .factory import build_device
# __all__.append("build_device")