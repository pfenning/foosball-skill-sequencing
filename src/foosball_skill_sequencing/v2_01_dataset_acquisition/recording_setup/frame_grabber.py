"""
Camera frame acquisition.

Frames are acquired and buffered in memory.
Persistence is deliberately performed only after manual run validation.
"""

import threading
import time
from dataclasses import dataclass

import numpy as np

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.basler_camera_setup.basler_device import (
    BaslerDevice,
)

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.recording_setup.camera_config import (
    AcquisitionConfig,
)

from .frame_buffer import (
    FrameBuffer,
)


# =============================================================================
# Acquisition result
# =============================================================================

@dataclass(frozen=True)
class RawAcqStats:
    """Summary of one completed camera acquisition."""

    frames_buffered: int
    shape_hw: tuple[int, int]
    max_frames: int


@dataclass(frozen=True)
class AcquiredRun:
    """
    Camera acquisition held in memory until validation.

    Nothing has been persisted yet.
    """

    buffer: FrameBuffer
    stats: RawAcqStats


# =============================================================================
# Frame grabber
# =============================================================================

class FrameGrabber:
    """
    Acquire camera frames and timing information into memory.

    The class intentionally performs no file-system persistence.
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
        """Request an early acquisition stop."""

        self._stop_flag.set()


    def _start_enter_stop_thread(
        self,
    ) -> None:
        """Allow ENTER to stop an acquisition early."""

        def wait_for_enter() -> None:

            try:
                input(
                    "Press ENTER to stop acquisition...\n"
                )

            except EOFError:
                return

            self.request_stop()

        threading.Thread(
            target=wait_for_enter,
            daemon=True,
        ).start()


    def run(
        self,
    ) -> AcquiredRun:
        """
        Acquire one run into RAM.

        Returns
        -------
        AcquiredRun
            Frame buffer and acquisition statistics.

        Notes
        -----
        No RAW files are written here.
        """

        max_frames = (
            int(
                np.ceil(
                    self.cfg.fps
                    * self.cfg.duration_s
                )
            )
            + int(
                self.cfg.max_frames_margin
            )
        )

        if self.cfg.stop_on_enter:
            self._start_enter_stop_thread()

        self.device.start_grabbing()

        frames_iter = (
            self.device.iter_frames()
        )

        buffer = None

        try:

            acquisition_start = (
                time.perf_counter()
            )

            # =============================================================
            # First frame
            # =============================================================

            grab_start = (
                time.perf_counter()
            )

            first_image, first_ts_cam_ns = next(
                frames_iter
            )

            grab_end = (
                time.perf_counter()
            )

            height, width = (
                first_image.shape[:2]
            )

            buffer = FrameBuffer(
                max_frames=max_frames,
                img_shape_hw=(
                    int(height),
                    int(width),
                ),
            )

            buffer.allocate()

            process_start = (
                time.perf_counter()
            )

            index = buffer.append(
                first_image,

                ts_cam_ns=int(
                    first_ts_cam_ns
                ),

                ts_host_s=float(
                    grab_end
                ),

                delta_cam_ns=0,

                delta_host_s=0.0,

                host_proc_s=0.0,

                ts_host_grab_start_s=float(
                    grab_start
                ),

                ts_host_grab_end_s=float(
                    grab_end
                ),

                ts_host_process_start_s=float(
                    process_start
                ),

                ts_host_process_end_s=float(
                    process_start
                ),
            )

            process_end = (
                time.perf_counter()
            )

            buffer.ts_host_process_end_s[
                index
            ] = process_end

            buffer.host_proc_s[
                index
            ] = (
                process_end
                - process_start
            )

            last_ts_cam_ns = int(
                first_ts_cam_ns
            )

            last_ts_host_s = float(
                grab_end
            )

            # =============================================================
            # Acquisition loop
            # =============================================================

            while (
                self.device.cam.IsGrabbing()
                and not self._stop_flag.is_set()
            ):

                if (
                    time.perf_counter()
                    - acquisition_start
                    >= float(
                        self.cfg.duration_s
                    )
                ):
                    break

                # ---------------------------------------------------------
                # Blocking frame retrieval
                # ---------------------------------------------------------

                grab_start = (
                    time.perf_counter()
                )

                image, ts_cam_ns = next(
                    frames_iter
                )

                grab_end = (
                    time.perf_counter()
                )

                host_receive_s = float(
                    grab_end
                )

                delta_host_s = (
                    host_receive_s
                    - last_ts_host_s
                )

                delta_cam_ns = (
                    int(ts_cam_ns)
                    - last_ts_cam_ns
                )

                # ---------------------------------------------------------
                # Host-side buffer copy
                # ---------------------------------------------------------

                process_start = (
                    time.perf_counter()
                )

                index = buffer.append(
                    image,

                    ts_cam_ns=int(
                        ts_cam_ns
                    ),

                    ts_host_s=host_receive_s,

                    delta_cam_ns=delta_cam_ns,

                    delta_host_s=delta_host_s,

                    host_proc_s=0.0,

                    ts_host_grab_start_s=float(
                        grab_start
                    ),

                    ts_host_grab_end_s=float(
                        grab_end
                    ),

                    ts_host_process_start_s=float(
                        process_start
                    ),

                    ts_host_process_end_s=float(
                        process_start
                    ),
                )

                process_end = (
                    time.perf_counter()
                )

                buffer.ts_host_process_end_s[
                    index
                ] = process_end

                buffer.host_proc_s[
                    index
                ] = (
                    process_end
                    - process_start
                )

                last_ts_cam_ns = int(
                    ts_cam_ns
                )

                last_ts_host_s = (
                    host_receive_s
                )

        finally:

            self.device.stop_grabbing()

        if (
            buffer is None
            or buffer.count == 0
        ):
            raise RuntimeError(
                "Acquisition produced no frames."
            )

        stats = RawAcqStats(
            frames_buffered=int(
                buffer.count
            ),

            shape_hw=(
                int(
                    buffer.img_shape_hw[0]
                ),
                int(
                    buffer.img_shape_hw[1]
                ),
            ),

            max_frames=int(
                max_frames
            ),
        )

        return AcquiredRun(
            buffer=buffer,
            stats=stats,
        )