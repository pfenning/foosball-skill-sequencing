from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class FrameBuffer:
    """
    Pre-allocated frame ring (linear) buffer for deterministic acquisition.

    Backwards-compatible fields (existing):
      - frames: (N,H,W)
      - ts_cam_ns: int64 camera timestamp (device clock)
      - ts_host_s: float64 host receive timestamp (perf_counter seconds)
      - delta_cam_ns: int64 delta of camera timestamps
      - delta_host_s: float64 delta of host receive timestamps
      - host_proc_s: float64 host processing duration per frame (seconds)

    Added fields (for stronger technical analysis):
      - ts_host_grab_start_s: host time before blocking grab/iter call
      - ts_host_grab_end_s: host time immediately after grab returned (image available)
      - ts_host_process_start_s: host time before local processing (buffer copy)
      - ts_host_process_end_s: host time after local processing
    """
    max_frames: int
    img_shape_hw: Tuple[int, int]   # (H,W)
    dtype: np.dtype = np.uint8

    # --- existing ---
    frames: Optional[np.ndarray] = None  # (N,H,W)
    ts_cam_ns: Optional[np.ndarray] = None
    ts_host_s: Optional[np.ndarray] = None
    delta_cam_ns: Optional[np.ndarray] = None
    delta_host_s: Optional[np.ndarray] = None
    host_proc_s: Optional[np.ndarray] = None

    # --- added ---
    ts_host_grab_start_s: Optional[np.ndarray] = None
    ts_host_grab_end_s: Optional[np.ndarray] = None
    ts_host_process_start_s: Optional[np.ndarray] = None
    ts_host_process_end_s: Optional[np.ndarray] = None

    count: int = 0

    def allocate(self) -> None:
        h, w = self.img_shape_hw
        n = int(self.max_frames)

        self.frames = np.empty((n, h, w), dtype=self.dtype)

        self.ts_cam_ns = np.empty((n,), dtype=np.int64)
        self.ts_host_s = np.empty((n,), dtype=np.float64)
        self.delta_cam_ns = np.empty((n,), dtype=np.int64)
        self.delta_host_s = np.empty((n,), dtype=np.float64)
        self.host_proc_s = np.empty((n,), dtype=np.float64)

        self.ts_host_grab_start_s = np.empty((n,), dtype=np.float64)
        self.ts_host_grab_end_s = np.empty((n,), dtype=np.float64)
        self.ts_host_process_start_s = np.empty((n,), dtype=np.float64)
        self.ts_host_process_end_s = np.empty((n,), dtype=np.float64)

        self.count = 0

    def append(
        self,
        img: np.ndarray,
        *,
        ts_cam_ns: int,
        ts_host_s: float,
        delta_cam_ns: int,
        delta_host_s: float,
        host_proc_s: float,
        # added (optional; if None, we store NaN)
        ts_host_grab_start_s: Optional[float] = None,
        ts_host_grab_end_s: Optional[float] = None,
        ts_host_process_start_s: Optional[float] = None,
        ts_host_process_end_s: Optional[float] = None,
    ) -> None:
        if self.frames is None:
            raise RuntimeError("Buffer not allocated")

        i = int(self.count)
        if i >= int(self.frames.shape[0]):
            raise BufferError("FrameBuffer overflow (increase duration or max_frames margin)")

        # Copy image into prealloc (deterministic memory behavior)
        self.frames[i, :, :] = img

        # existing fields
        self.ts_cam_ns[i] = int(ts_cam_ns)
        self.ts_host_s[i] = float(ts_host_s)
        self.delta_cam_ns[i] = int(delta_cam_ns)
        self.delta_host_s[i] = float(delta_host_s)
        self.host_proc_s[i] = float(host_proc_s)

        # added timing fields (NaN if not provided)
        self.ts_host_grab_start_s[i] = float(ts_host_grab_start_s) if ts_host_grab_start_s is not None else np.nan
        self.ts_host_grab_end_s[i] = float(ts_host_grab_end_s) if ts_host_grab_end_s is not None else np.nan
        self.ts_host_process_start_s[i] = float(ts_host_process_start_s) if ts_host_process_start_s is not None else np.nan
        self.ts_host_process_end_s[i] = float(ts_host_process_end_s) if ts_host_process_end_s is not None else np.nan

        self.count += 1

    def view(self) -> "FrameBuffer":
        # lightweight “view” over valid region (count indicates valid prefix)
        return self

    def valid_slice(self) -> slice:
        return slice(0, int(self.count))


# from dataclasses import dataclass
# from typing import Optional, Tuple
# import numpy as np
#
# @dataclass
# class FrameBuffer:
#     max_frames: int
#     img_shape_hw: Tuple[int, int]   # (H,W)
#     dtype: np.dtype = np.uint8
#
#     frames: Optional[np.ndarray] = None  # (N,H,W)
#     ts_cam_ns: Optional[np.ndarray] = None
#     ts_host_s: Optional[np.ndarray] = None
#     delta_cam_ns: Optional[np.ndarray] = None
#     delta_host_s: Optional[np.ndarray] = None
#     host_proc_s: Optional[np.ndarray] = None
#     count: int = 0
#
#     def allocate(self) -> None:
#         h, w = self.img_shape_hw
#         n = int(self.max_frames)
#         self.frames = np.empty((n, h, w), dtype=self.dtype)
#         self.ts_cam_ns = np.empty((n,), dtype=np.int64)
#         self.ts_host_s = np.empty((n,), dtype=np.float64)
#         self.delta_cam_ns = np.empty((n,), dtype=np.int64)
#         self.delta_host_s = np.empty((n,), dtype=np.float64)
#         self.host_proc_s = np.empty((n,), dtype=np.float64)
#         self.count = 0
#
#     def append(
#         self,
#         img: np.ndarray,
#         *,
#         ts_cam_ns: int,
#         ts_host_s: float,
#         delta_cam_ns: int,
#         delta_host_s: float,
#         host_proc_s: float,
#     ) -> None:
#         if self.frames is None:
#             raise RuntimeError("Buffer not allocated")
#         i = self.count
#         if i >= self.frames.shape[0]:
#             raise BufferError("FrameBuffer overflow (increase duration or max_frames margin)")
#         self.frames[i, :, :] = img  # copy into prealloc
#         self.ts_cam_ns[i] = ts_cam_ns
#         self.ts_host_s[i] = ts_host_s
#         self.delta_cam_ns[i] = delta_cam_ns
#         self.delta_host_s[i] = delta_host_s
#         self.host_proc_s[i] = host_proc_s
#         self.count += 1
#
#     def view(self) -> "FrameBuffer":
#         # lightweight “slice view” over valid region
#         return self
