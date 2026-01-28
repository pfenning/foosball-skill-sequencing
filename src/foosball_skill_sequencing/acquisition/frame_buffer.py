# src/foosball_skill_sequencing/acquisition/frame_buffer.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

@dataclass
class FrameBuffer:
    max_frames: int
    img_shape_hw: Tuple[int, int]   # (H,W)
    dtype: np.dtype = np.uint8

    frames: Optional[np.ndarray] = None  # (N,H,W)
    ts_cam_ns: Optional[np.ndarray] = None
    ts_host_s: Optional[np.ndarray] = None
    delta_cam_ns: Optional[np.ndarray] = None
    delta_host_s: Optional[np.ndarray] = None
    host_proc_s: Optional[np.ndarray] = None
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
    ) -> None:
        if self.frames is None:
            raise RuntimeError("Buffer not allocated")
        i = self.count
        if i >= self.frames.shape[0]:
            raise BufferError("FrameBuffer overflow (increase duration or max_frames margin)")
        self.frames[i, :, :] = img  # copy into prealloc
        self.ts_cam_ns[i] = ts_cam_ns
        self.ts_host_s[i] = ts_host_s
        self.delta_cam_ns[i] = delta_cam_ns
        self.delta_host_s[i] = delta_host_s
        self.host_proc_s[i] = host_proc_s
        self.count += 1

    def view(self) -> "FrameBuffer":
        # lightweight “slice view” over valid region
        return self
