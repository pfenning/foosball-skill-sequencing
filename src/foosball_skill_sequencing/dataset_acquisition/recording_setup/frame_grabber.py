"""
Camera frame acquisition and in-memory buffering.

Frames and timing information are acquired from the camera and retained in memory. Persistence is deliberately performed only after manual run validation.
"""

import threading
import time
from dataclasses import dataclass

import numpy as np

from src.foosball_skill_sequencing.dataset_acquisition.basler_camera_setup.basler_device import (
    BaslerDevice,
)

from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.camera_config import (
    AcquisitionConfig,
)

from .frame_buffer import (
    FrameBuffer,
)


# Acquisition-result containers.

@dataclass(frozen=True)
class RawAcqStats:
    """
    Summary statistics of one completed camera acquisition.

    :attribute frames_buffered: Number of successfully buffered frames.
    :attribute shape_hw: Frame shape given as height and width.
    :attribute max_frames: Maximum frame capacity allocated for the acquisition.
    """

    frames_buffered: int
    shape_hw: tuple[int, int]
    max_frames: int


@dataclass(frozen=True)
class AcquiredRun:
    """
    Completed camera acquisition retained in memory until validation.
    No raw acquisition data have been persisted at this stage.

    :attribute buffer: Frame buffer containing images and acquisition timing data.
    :attribute stats: Summary statistics of the completed acquisition.
    """

    buffer: FrameBuffer
    stats: RawAcqStats


class FrameGrabber:
    """
    Acquire camera frames and timing information into memory.

    The frame grabber handles acquisition timing and buffering only. File-system persistence is intentionally performed elsewhere after manual run validation.
    """

    def __init__(
        self,
        device: BaslerDevice,
        acq_cfg: AcquisitionConfig,
    ):
        self.device = device
        self.cfg = acq_cfg
        self._stop_flag = threading.Event()


    def request_stop(
        self,
    ) -> None:
        """
        Request early termination of the current acquisition.
        """

        self._stop_flag.set()


    def _start_enter_stop_thread(
        self,
    ) -> None:
        """
        Start a background input thread that allows ENTER to stop acquisition.
        """

        def wait_for_enter() -> None:
            try:
                input("Press ENTER to stop acquisition...\n")

            except EOFError:
                return

            self.request_stop()

        threading.Thread(target=wait_for_enter,daemon=True).start()


    def run(
        self,
    ) -> AcquiredRun:
        """
        Acquire one complete camera run and retain it in memory.

        Frames are acquired until the configured duration is reached or an early stop is requested. Images, camera timestamps and host-side
        timing measurements are stored in a preallocated frame buffer.

        :return AcquiredRun: Frame buffer and summary statistics of the completed acquisition.

        Notes: No raw acquisition files are written by this method.
        """

        max_frames = (int(np.ceil(self.cfg.fps* self.cfg.duration_s)) + int(self.cfg.max_frames_margin))
        if self.cfg.stop_on_enter: self._start_enter_stop_thread()
        self.device.start_grabbing()
        frames_iter = (self.device.iter_frames())

        buffer = None

        try:
            acquisition_start = (time.perf_counter())

            # Acquire the first frame and initialize the frame buffer.
            grab_start = (time.perf_counter())
            first_image, first_ts_cam_ns = next(frames_iter)
            grab_end = (time.perf_counter())

            height, width = (first_image.shape[:2])
            buffer = FrameBuffer(max_frames=max_frames,img_shape_hw=(int(height),int(width)))
            buffer.allocate()

            process_start = (time.perf_counter())

            index = buffer.append(first_image,
                                  ts_cam_ns=int(first_ts_cam_ns),
                                  ts_host_s=float(grab_end),
                                  delta_cam_ns=0,
                                  delta_host_s=0.0,
                                  host_proc_s=0.0,
                                  ts_host_grab_start_s=float(grab_start),
                                  ts_host_grab_end_s=float(grab_end),
                                  ts_host_process_start_s=float(process_start),
                                  ts_host_process_end_s=float(process_start),
            )

            process_end = (time.perf_counter())

            buffer.ts_host_process_end_s[index] = process_end

            buffer.host_proc_s[index] = (process_end - process_start)

            last_ts_cam_ns = int(first_ts_cam_ns)

            last_ts_host_s = float(grab_end)

            # Acquire and buffer all remaining frames.
            while self.device.cam.IsGrabbing() and not self._stop_flag.is_set():
                if time.perf_counter() - acquisition_start >= float(self.cfg.duration_s):
                    break

                # Measure the blocking camera-frame retrieval interval.
                grab_start = (time.perf_counter())
                image, ts_cam_ns = next(frames_iter)
                grab_end = (time.perf_counter())

                host_receive_s = float(grab_end)
                delta_host_s = (host_receive_s - last_ts_host_s)
                delta_cam_ns = (int(ts_cam_ns) - last_ts_cam_ns)

                # Measure the host-side frame-buffer copy interval.
                process_start = (time.perf_counter())

                index = buffer.append(image,
                                      ts_cam_ns=int(ts_cam_ns),
                                      ts_host_s=host_receive_s,
                                      delta_cam_ns=delta_cam_ns,
                                      delta_host_s=delta_host_s,
                                      host_proc_s=0.0,
                                      ts_host_grab_start_s=float(grab_start),
                                      ts_host_grab_end_s=float(grab_end),
                                      ts_host_process_start_s=float(process_start),
                                      ts_host_process_end_s=float(process_start),
                )

                process_end = (time.perf_counter())

                buffer.ts_host_process_end_s[index] = process_end
                buffer.host_proc_s[index] = (process_end - process_start)

                last_ts_cam_ns = int(ts_cam_ns)
                last_ts_host_s = host_receive_s

        finally:
            self.device.stop_grabbing()

        if buffer is None or buffer.count == 0:
            raise RuntimeError("Acquisition produced no frames.")

        stats = RawAcqStats(frames_buffered=int(buffer.count),
                            shape_hw=(int(buffer.img_shape_hw[0]),int(buffer.img_shape_hw[1])),
                            max_frames=int(max_frames),
        )

        return AcquiredRun(buffer=buffer,stats=stats)