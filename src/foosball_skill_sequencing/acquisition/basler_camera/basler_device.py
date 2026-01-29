from dataclasses import asdict
from typing import Iterator, Optional, Tuple

import numpy as np
import pypylon.pylon as py  # Pylon-API by Basler for camera access

# camera specific config class
from .basler_config import BaslerConfig

class BaslerDevice:
    """
    Deterministischer Device-Adapter:
    - Open, UserSetLoad(Default)
    - setzt Exposure, FPS, Pixelformat, ROI
    - liefert pro Frame: (img_mono_uint8, ts_cam_ns:int, ts_host_receive_s:float)
    """

    def __init__(self, cfg: BaslerConfig):
        """
        :param cfg:
        """
        self.cfg = cfg
        self._cam: Optional[py.InstantCamera] = None  # internal camera reference, not open in the beginning

    def open(self) -> None:
        """

        :return:
        """
        factory = py.TlFactory.GetInstance()  # gets the Transport Layer Factory from Pylon (Device Management)

        # if serial number is configurable
        if self.cfg.serial_number:
            devices = factory.EnumerateDevices()  # lists all camera devices found
            dev = None  # placeholder for fitting camera
            # iterates through all found devices
            for d in devices:
                # if serial number matches the demanded then this device will be chosen
                if d.GetSerialNumber() == self.cfg.serial_number:
                    dev = d
                    break
            if dev is None:
                raise RuntimeError(f"Basler serial not found: {self.cfg.serial_number}")
            camera = py.InstantCamera(factory.CreateDevice(dev))  # creates camera object from the FOUND and matched device
        else:
            camera = py.InstantCamera(factory.CreateFirstDevice())  # creates camera object from the FIRST AVAILABLE camera

        camera.Open()  # opens camera-hardware
        self._cam = camera  # safes camera reference right after opening

        # ---------------
        #   configuration of camera
        # ---------------
        try:
            camera.UserSetSelector.Value = "Default"
            camera.UserSetLoad.Execute()
        except Exception:
            pass

        try:
            camera.ExposureTime.Value = float(self.cfg.exposure_time_micros)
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
                camera.MaxNumBuffer.Value = camera.MaxNumBuffer.GetValue() # falls das Probleme macht: int(self.cfg.max_num_buffer)
            except Exception:
                pass

    def is_open(self) -> bool:
        # returns True if camera is open
        return self._cam is not None

    def close(self) -> None:
        # if camera exists
        if self._cam is not None:
            try:
                if self._cam.IsGrabbing():  # if cam is currently delivering frames
                    self._cam.StopGrabbing()  # stop grab-process
            finally:
                self._cam.Close()  # closes camera hardware
                self._cam = None  # resets internal reference

    @property
    def cam(self) -> py.InstantCamera:
        if self._cam is None:
            raise RuntimeError("Camera not opened")  # error when accessing camera before it is open

        # returns camera reference
        return self._cam

    def start_grabbing(self) -> None:
        """
        image capture starts
            OneByOne:
                1) Empty buffers in queue
                2) Camera captures image, which is stored in empty buffer
                3) Camera grab engine thread is notified that filled buffer is available Buffer is retrieved by thread & placed in “output queue”
                4) RetrieveResult() ends waiting for grab result & retrieves filled buffer
                5) Image is held, processed & empty buffer is returned to queue
        :return:
        """
        # wie in deinem funktionierenden RetrieveResult-Loop :contentReference[oaicite:2]{index=2}
        self.cam.StartGrabbing(py.GrabStrategy_OneByOne, py.GrabLoop_ProvidedByUser)

    def stop_grabbing(self) -> None:
        if self.cam.IsGrabbing():  # checks if camera is currently grabbed
            self.cam.StopGrabbing()  # stops grabbing process

    def iter_frames(self) -> Iterator[Tuple[np.ndarray, int]]:
        """
        Yields: (img_uint8, ts_cam_ns)
        Host timestamp gehört in den Grabber (weil dort Host receive definiert wird).
        """
        timeout = int(self.cfg.retrieve_timeout_ms)  # timeout for RetrieveResult in milliseconds

        # as long as camera delivers frames
        while self.cam.IsGrabbing():
            grab = self.cam.RetrieveResult(timeout, py.TimeoutHandling_ThrowException)  # retrieves a frame from the driver (blocking until timeout)

            if not grab.IsValid():
                grab.Release()  # releases invalid buffer
                continue  # jumps to next iteration
            try:
                if not grab.GrabSucceeded():
                    continue  # skips failed frames
                ts_cam_ns = int(grab.TimeStamp)  # HW timestamp of camera in ns :contentReference[oaicite:3]{index=3}
                img = np.array(grab.Array, copy=True)  # copies image data from internal buffer into a separate NumPy Array, detach buffer :contentReference[oaicite:4]{index=4}
                yield img, ts_cam_ns  # delivers image and camera timestamp to the caller
            finally:
                grab.Release()  # returns internal buffer to the driver

    def to_dict(self) -> dict:
        # converts the configuration into a dictionary
        return asdict(self.cfg)
