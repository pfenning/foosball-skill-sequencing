# src/foosball_skill_sequencing/acquisition/basler_camera/basler_device.py
from __future__ import annotations
from dataclasses import asdict
from typing import Iterator, Optional, Tuple

import numpy as np
import pypylon.pylon as py

from .basler_config import BaslerConfig

class BaslerDevice:
    """
    Deterministischer Device-Adapter:
    - Open, UserSetLoad(Default)
    - setzt Exposure, FPS, Pixelformat, ROI
    - liefert pro Frame: (img_mono_uint8, ts_cam_ns:int, ts_host_receive_s:float)
    """

    def __init__(self, cfg: BaslerConfig):
        self.cfg = cfg
        self._cam: Optional[py.InstantCamera] = None

    def open(self) -> None:
        factory = py.TlFactory.GetInstance()

        if self.cfg.serial_number:
            devices = factory.EnumerateDevices()
            dev = None
            for d in devices:
                if d.GetSerialNumber() == self.cfg.serial_number:
                    dev = d
                    break
            if dev is None:
                raise RuntimeError(f"Basler serial not found: {self.cfg.serial_number}")
            camera = py.InstantCamera(factory.CreateDevice(dev))
        else:
            camera = py.InstantCamera(factory.CreateFirstDevice())

        camera.Open()

        # >>> CRITICAL: set _cam immediately after Open()
        self._cam = camera

        # ab hier nur noch konfigurieren (darf _cam nicht mehr "verhindern")
        try:
            camera.UserSetSelector.Value = "Default"
            camera.UserSetLoad.Execute()
        except Exception:
            pass

        try:
            camera.ExposureTime.Value = float(self.cfg.exposure_time_us)
        except Exception:
            pass

        try:
            camera.AcquisitionFrameRateEnable.Value = True
            camera.AcquisitionFrameRate.Value = float(self.cfg.fps)
        except Exception:
            pass

        try:
            camera.PixelFormat.Value = self.cfg.pixel_format
        except Exception:
            pass

        # ROI
        try:
            camera.Width.Value = int(self.cfg.width)
            camera.Height.Value = int(self.cfg.height)
            camera.OffsetX.Value = int(self.cfg.offset_x)
            camera.OffsetY.Value = int(self.cfg.offset_y)
        except Exception:
            pass

        if self.cfg.max_num_buffer is not None:
            try:
                camera.MaxNumBuffer.Value = int(self.cfg.max_num_buffer)
            except Exception:
                pass

    def is_open(self) -> bool:
        return self._cam is not None

    def close(self) -> None:
        if self._cam is not None:
            try:
                if self._cam.IsGrabbing():
                    self._cam.StopGrabbing()
            finally:
                self._cam.Close()
                self._cam = None

    @property
    def cam(self) -> py.InstantCamera:
        if self._cam is None:
            raise RuntimeError("Camera not opened")
        return self._cam

    def start_grabbing(self) -> None:
        # wie in deinem funktionierenden RetrieveResult-Loop :contentReference[oaicite:2]{index=2}
        self.cam.StartGrabbing(py.GrabStrategy_OneByOne, py.GrabLoop_ProvidedByUser)

    def stop_grabbing(self) -> None:
        if self.cam.IsGrabbing():
            self.cam.StopGrabbing()

    def iter_frames(self) -> Iterator[Tuple[np.ndarray, int]]:
        """
        Yields: (img_uint8, ts_cam_ns)
        Host timestamp gehört in den Grabber (weil dort Host receive definiert wird).
        """
        timeout = int(self.cfg.retrieve_timeout_ms)
        while self.cam.IsGrabbing():
            grab = self.cam.RetrieveResult(timeout, py.TimeoutHandling_ThrowException)
            if not grab.IsValid():
                grab.Release()
                continue
            try:
                if not grab.GrabSucceeded():
                    continue
                ts_cam_ns = int(grab.TimeStamp)  # HW timestamp in ns :contentReference[oaicite:3]{index=3}
                img = np.array(grab.Array, copy=True)  # detach buffer :contentReference[oaicite:4]{index=4}
                yield img, ts_cam_ns
            finally:
                grab.Release()

    def to_dict(self) -> dict:
        return asdict(self.cfg)
