from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class FrameBuffer:
    """
    Preallocated in-memory buffer for acquired frames and timing information.

    The buffer stores image data together with camera timestamps and host-side acquisition timing measurements for one complete run.

    :attribute max_frames: Maximum number of frames that can be stored.
    :attribute img_shape_hw: Frame dimensions given as height and width.
    :attribute dtype: NumPy data type used for frame storage.
    :attribute count: Number of frames currently stored in the buffer.
    """

    max_frames: int
    img_shape_hw: tuple[int, int]
    dtype: np.dtype = np.uint8

    frames: Optional[np.ndarray] = None
    ts_cam_ns: Optional[np.ndarray] = None
    ts_host_s: Optional[np.ndarray] = None
    delta_cam_ns: Optional[np.ndarray] = None
    delta_host_s: Optional[np.ndarray] = None
    host_proc_s: Optional[np.ndarray] = None
    ts_host_grab_start_s: Optional[np.ndarray] = None
    ts_host_grab_end_s: Optional[np.ndarray] = None
    ts_host_process_start_s: Optional[np.ndarray] = None
    ts_host_process_end_s: Optional[np.ndarray] = None

    count: int = 0

    def allocate(self) -> None:
        """
        Allocate memory for all frames and timing arrays of one acquisition.
        """
        height, width = self.img_shape_hw
        n = int(self.max_frames)

        self.frames = np.empty((n, height, width), dtype=self.dtype)
        self.ts_cam_ns = np.empty(n, dtype=np.int64)
        self.ts_host_s = np.empty(n, dtype=np.float64)
        self.delta_cam_ns = np.empty(n, dtype=np.int64)
        self.delta_host_s = np.empty(n, dtype=np.float64)
        self.host_proc_s = np.empty(n, dtype=np.float64)
        self.ts_host_grab_start_s = np.empty(n, dtype=np.float64)
        self.ts_host_grab_end_s = np.empty(n, dtype=np.float64)
        self.ts_host_process_start_s = np.empty(n, dtype=np.float64)
        self.ts_host_process_end_s = np.empty(n, dtype=np.float64)

        self.count = 0

    def append(
        self,
        image: np.ndarray,
        *,
        ts_cam_ns: int,
        ts_host_s: float,
        delta_cam_ns: int,
        delta_host_s: float,
        host_proc_s: float,
        ts_host_grab_start_s: float,
        ts_host_grab_end_s: float,
        ts_host_process_start_s: float,
        ts_host_process_end_s: float,
    ) -> int:
        """
        Append one acquired frame and its timing information to the buffer.

        :param image: Acquired camera frame.
        :param ts_cam_ns: Camera timestamp in nanoseconds.
        :param ts_host_s: Host timestamp associated with frame reception.
        :param delta_cam_ns: Difference to the previous camera timestamp in nanoseconds.
        :param delta_host_s: Difference to the previous host timestamp in seconds.
        :param host_proc_s: Host-side processing duration in seconds.
        :param ts_host_grab_start_s: Host timestamp immediately before frame retrieval.
        :param ts_host_grab_end_s: Host timestamp immediately after frame retrieval.
        :param ts_host_process_start_s: Host timestamp at the beginning of frame-buffer processing.
        :param ts_host_process_end_s: Host timestamp at the end of frame-buffer processing.

        :return int: Storage index assigned to the appended frame.
        """
        if self.frames is None:
            raise RuntimeError("FrameBuffer has not been allocated.")

        index = int(self.count)

        if index >= int(self.frames.shape[0]):
            raise BufferError("FrameBuffer overflow. Increase max_frames_margin or check actual FPS.")

        self.frames[index] = image
        self.ts_cam_ns[index] = int(ts_cam_ns)
        self.ts_host_s[index] = float(ts_host_s)
        self.delta_cam_ns[index] = int(delta_cam_ns)
        self.delta_host_s[index] = float(delta_host_s)
        self.host_proc_s[index] = float(host_proc_s)
        self.ts_host_grab_start_s[index] = float(ts_host_grab_start_s)
        self.ts_host_grab_end_s[index] = float(ts_host_grab_end_s)
        self.ts_host_process_start_s[index] = float(ts_host_process_start_s)
        self.ts_host_process_end_s[index] = float(ts_host_process_end_s)

        self.count += 1
        return index