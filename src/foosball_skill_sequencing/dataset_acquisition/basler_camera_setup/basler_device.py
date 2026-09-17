from dataclasses import asdict
from typing import Iterator

import numpy as np
import pypylon.pylon as py

from .basler_config import BaslerConfig


class BaslerDevice:
    """
    Adapter for configuring and operating a Basler ``InstantCamera``.

    The class handles device selection, camera configuration, frame retrieval and access to requested and applied runtime settings.
    """

    def __init__(self, cfg: BaslerConfig):
        self.cfg = cfg
        self._cam: py.InstantCamera | None = None

    @property
    def cam(self) -> py.InstantCamera:
        """
        Return the currently opened camera instance.

        :raise RuntimeError: If no camera is open.
        """
        if self._cam is None or not self._cam.IsOpen():
            raise RuntimeError("Camera is not open.")
        return self._cam

    def open(self) -> None:
        """
        Open the configured camera device and apply all requested settings.
        """
        factory = py.TlFactory.GetInstance()
        camera = py.InstantCamera(self._create_device(factory))

        camera.Open()
        self._cam = camera

        try:
            self._apply_configuration()
        except Exception:
            self.close()
            raise

    def _create_device(self, factory: py.TlFactory):
        """
        Resolve the Basler device specified by the current configuration.
        If no serial number is configured, the first available device is used.
        """
        if self.cfg.serial_number is None:
            return factory.CreateFirstDevice()

        for device in factory.EnumerateDevices():
            if device.GetSerialNumber() == self.cfg.serial_number:
                return factory.CreateDevice(device)

        raise RuntimeError(
            f"Basler camera with serial {self.cfg.serial_number!r} was not found."
        )

    def _apply_configuration(self) -> None:
        """
        Apply the configured camera settings to the opened device.
        """
        camera = self.cam

        if self.cfg.load_user_set:
            try:
                camera.UserSetSelector.Value = self.cfg.user_set_selector
                camera.UserSetLoad.Execute()
            except Exception as exc:
                raise RuntimeError(f"Could not load Basler user set {self.cfg.user_set_selector!r}.") from exc

        self._set_required("PixelFormat", self.cfg.pixel_format)
        self._set_required("AcquisitionFrameRateEnable",bool(self.cfg.acquisition_frame_rate_enable),)
        self._set_required("AcquisitionFrameRate", float(self.cfg.fps))
        self._set_required("ExposureTime", float(self.cfg.exposure_time_micros))

        if self.cfg.gain_db is not None:
            self._set_required("Gain", float(self.cfg.gain_db))

        if self.cfg.gamma is not None:
            self._set_required("Gamma", float(self.cfg.gamma))

        self._apply_roi()

        if self.cfg.max_num_buffer is not None:
            try:
                camera.MaxNumBuffer.Value = int(self.cfg.max_num_buffer)
            except Exception as exc:
                raise RuntimeError(f"Could not set MaxNumBuffer={self.cfg.max_num_buffer}.") from exc

    def _apply_roi(self) -> None:
        """
        Apply region-of-interest dimensions and offsets in a valid order.
        """
        camera = self.cam

        try:
            camera.OffsetX.Value = camera.OffsetX.Min
            camera.OffsetY.Value = camera.OffsetY.Min
        except Exception as exc:
            raise RuntimeError("Could not reset camera ROI offsets.") from exc

        self._set_required("Width", int(self.cfg.width))
        self._set_required("Height", int(self.cfg.height))
        self._set_required("OffsetX", int(self.cfg.offset_x))
        self._set_required("OffsetY", int(self.cfg.offset_y))

    def _set_required(self, node_name: str, value) -> None:
        """
        Set a required GenICam/Pylon parameter.

        :raise RuntimeError: If the parameter cannot be accessed or assigned.
        """
        try:
            node = getattr(self.cam, node_name)
            node.Value = value
        except Exception as exc:
            raise RuntimeError(f"Could not set camera parameter {node_name}={value!r}.") from exc

    def is_open(self) -> bool:
        """
        Return whether the camera is currently open.
        """
        return self._cam is not None and self._cam.IsOpen()

    def close(self) -> None:
        """
        Stop frame acquisition if required and close the camera connection.
        """
        if self._cam is None:
            return

        try:
            if self._cam.IsGrabbing():
                self._cam.StopGrabbing()
        finally:
            if self._cam.IsOpen():
                self._cam.Close()
            self._cam = None

    def start_grabbing(self) -> None:
        """
        Start sequential frame acquisition using user-provided retrieval.
        """
        self.cam.StartGrabbing(
            py.GrabStrategy_OneByOne,
            py.GrabLoop_ProvidedByUser,
        )

    def stop_grabbing(self) -> None:
        """
        Stop frame acquisition.
        """
        if self.cam.IsGrabbing():
            self.cam.StopGrabbing()

    def iter_frames(self) -> Iterator[tuple[np.ndarray, int]]:
        """
        Yield successfully acquired camera frames and timestamps.

        :yield tuple[np.ndarray, int]: Image array and corresponding camera timestamp in nanoseconds.
        """
        timeout_ms = int(self.cfg.retrieve_timeout_ms)

        while self.cam.IsGrabbing():
            grab = self.cam.RetrieveResult(timeout_ms,py.TimeoutHandling_ThrowException)

            try:
                if not grab.IsValid() or not grab.GrabSucceeded():
                    continue

                image = np.array(grab.Array, copy=True)
                timestamp_ns = int(grab.TimeStamp)
                yield image, timestamp_ns

            finally:
                grab.Release()

    def requested_config(self) -> dict:
        """
        Return the requested runtime configuration as a dictionary.
        """
        return asdict(self.cfg)

    def applied_config(self) -> dict:
        """
        Read back the main configuration values currently applied by the camera.

        :return dict: Selected device information and active acquisition settings.
        """
        camera = self.cam

        return {
            "serial_number": camera.GetDeviceInfo().GetSerialNumber(),
            "pixel_format": str(camera.PixelFormat.Value),
            "fps": float(camera.AcquisitionFrameRate.Value),
            "exposure_time_micros": float(camera.ExposureTime.Value),
            "width": int(camera.Width.Value),
            "height": int(camera.Height.Value),
            "offset_x": int(camera.OffsetX.Value),
            "offset_y": int(camera.OffsetY.Value),
            "max_num_buffer": int(camera.MaxNumBuffer.Value),
        }