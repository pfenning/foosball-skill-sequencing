# src/foosball_skill_sequencing/acquisition/frame_grabber.py
from __future__ import annotations
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Tuple
from dataclasses import dataclass

import numpy as np

# camera setup
from .camera_config import AcquisitionConfig
from .basler_camera.basler_device import BaslerDevice
# acquisition image loop
from .frame_buffer import FrameBuffer
# image commit to network
from .raw_chunk_writer import dump_raw_chunks_and_metadata, ChunkWriteConfig



@dataclass(frozen=True)
class RawAcqStats:
    frames_buffered: int
    run_dir: str
    shape_hw: Tuple[int, int]
    max_frames: int



class FrameGrabber:
    def __init__(self, device: BaslerDevice, acq_cfg: AcquisitionConfig):
        self.device = device
        self.cfg = acq_cfg
        self._stop_flag = threading.Event()

    def request_stop(self) -> None:
        self._stop_flag.set()
        try:
            self.device.stop_grabbing()
        except Exception:
            pass

    def _start_enter_stop_thread(self) -> None:
        def _wait():
            input("Press ENTER to stop grabbing...\n")
            self.request_stop()
        threading.Thread(target=_wait, daemon=True).start()

    def run(self, *, run_dir: Path, device_cfg_dump: dict, chunk_size: int = 500):
        # --- Determine max frames + allocate buffer
        max_frames = int(np.ceil(self.cfg.fps * self.cfg.duration_s)) + 10  # margin
        # We need image shape -> easiest: grab 1 frame quickly after StartGrabbing
        if self.cfg.stop_on_enter:
            self._start_enter_stop_thread()

        self.device.start_grabbing()
        frames_iter = self.device.iter_frames()

        # warmup: first frame to infer shape
        img0, ts0 = next(frames_iter)
        h, w = int(img0.shape[0]), int(img0.shape[1])

        buf = FrameBuffer(max_frames=max_frames, img_shape_hw=(h, w))
        buf.allocate()

        # store first frame
        t_start = time.perf_counter()
        host_receive0 = time.perf_counter()
        buf.append(
            img0,
            ts_cam_ns=int(ts0),
            ts_host_s=float(host_receive0),
            delta_cam_ns=0,
            delta_host_s=0.0,
            host_proc_s=0.0,
        )

        last_ts_cam = int(ts0)
        last_ts_host = float(host_receive0)

        try:
            while self.device.cam.IsGrabbing() and not self._stop_flag.is_set():
                # stop by duration
                if (time.perf_counter() - t_start) >= float(self.cfg.duration_s):
                    break

                host_receive = time.perf_counter()
                img, ts_cam_ns = next(frames_iter)

                delta_host = float(host_receive - last_ts_host)
                delta_cam = int(ts_cam_ns - last_ts_cam)

                t0 = time.perf_counter()
                buf.append(
                    img,
                    ts_cam_ns=int(ts_cam_ns),
                    ts_host_s=float(host_receive),
                    delta_cam_ns=int(delta_cam),
                    delta_host_s=float(delta_host),
                    host_proc_s=0.0,
                )
                # host_proc hier ist “buffer copy overhead”, nicht disk-write
                buf.host_proc_s[buf.count - 1] = float(time.perf_counter() - t0)

                last_ts_cam = int(ts_cam_ns)
                last_ts_host = float(host_receive)

        finally:
            try:
                self.device.stop_grabbing()
            except Exception:
                pass

            # --- After run: dump raw chunks + metadata to SSD
            acq_cfg_dump = asdict(self.cfg)
            dump_raw_chunks_and_metadata(
                run_dir,
                buf_frames=buf.frames,
                ts_cam_ns=buf.ts_cam_ns,
                ts_host_s=buf.ts_host_s,
                delta_cam_ns=buf.delta_cam_ns,
                delta_host_s=buf.delta_host_s,
                host_proc_s=buf.host_proc_s,
                count=buf.count,
                device_cfg_dump=device_cfg_dump,
                acq_cfg_dump=acq_cfg_dump,
                chunk_cfg=ChunkWriteConfig(chunk_size=int(chunk_size)),
            )

        return RawAcqStats(
            frames_buffered=int(buf.count),
            run_dir=str(run_dir),
            shape_hw=(h, w),
            max_frames=int(max_frames),
        )

