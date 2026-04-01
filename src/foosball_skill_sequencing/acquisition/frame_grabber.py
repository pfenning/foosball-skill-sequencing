from __future__ import annotations

import csv
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
from .basler_camera.basler_device import BaslerDevice
from .frame_buffer import FrameBuffer
from .raw_chunk_writer import dump_raw_chunks_and_metadata, ChunkWriteConfig


@dataclass(frozen=True)
class RawAcqStats:
    frames_buffered: int
    run_dir: str
    shape_hw: Tuple[int, int]
    max_frames: int


class FrameGrabber:
    """
    Deterministic acquisition loop.

    Key timing definitions (host clock = time.perf_counter()):
      - ts_host_grab_start_s: right before next(frames_iter)
      - ts_host_grab_end_s: right after next(frames_iter) returned (frame in host memory)
      - ts_host_s: alias of ts_host_grab_end_s (backwards-compatible)
      - ts_host_process_start_s/end_s: region that measures local overhead (buffer copy etc.)
      - host_proc_s: process_end - process_start (backwards-compatible)

    Notes:
      - Absolute camera->host latency is NOT directly computable because camera and host clocks differ.
        But host-side determinism, jitter, queueing, and overload can be analyzed very well.
    """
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

    def _write_extra_timing_csv(self, run_dir: Path, buf: FrameBuffer) -> None:
        """
        Writes additional timing channels that are not part of dump_raw_chunks_and_metadata signature,
        to avoid breaking existing pipeline. This is your “absolute” safety net for later analysis.
        """
        meta_dir = Path(run_dir) / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        out_path = meta_dir / "frame_timing_extra.csv"

        s = buf.valid_slice()

        header = [
            "frame_idx",
            "ts_host_grab_start_s",
            "ts_host_grab_end_s",
            "ts_host_process_start_s",
            "ts_host_process_end_s",
            "grab_block_s",
            "process_s",
        ]

        with out_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)

            # guard against None
            g0 = buf.ts_host_grab_start_s
            g1 = buf.ts_host_grab_end_s
            p0 = buf.ts_host_process_start_s
            p1 = buf.ts_host_process_end_s

            for i in range(int(buf.count)):
                grab0 = float(g0[i]) if g0 is not None else float("nan")
                grab1 = float(g1[i]) if g1 is not None else float("nan")
                proc0 = float(p0[i]) if p0 is not None else float("nan")
                proc1 = float(p1[i]) if p1 is not None else float("nan")

                grab_block = (grab1 - grab0) if np.isfinite(grab0) and np.isfinite(grab1) else float("nan")
                proc_s = (proc1 - proc0) if np.isfinite(proc0) and np.isfinite(proc1) else float("nan")

                w.writerow([i, grab0, grab1, proc0, proc1, grab_block, proc_s])

    def run(self, *, run_dir: Path, device_cfg_dump: dict, chunk_size: int = 500) -> RawAcqStats:
        run_dir = Path(run_dir)

        max_frames = int(np.ceil(self.cfg.fps * self.cfg.duration_s)) + 10  # margin

        if self.cfg.stop_on_enter:
            self._start_enter_stop_thread()

        self.device.start_grabbing()
        frames_iter = self.device.iter_frames()

        # Warm-up: infer shape with a single blocking grab (and record proper timing)
        t_start = time.perf_counter()

        grab0_start = time.perf_counter()
        img0, ts0 = next(frames_iter)
        grab0_end = time.perf_counter()  # host has the frame now

        h, w = int(img0.shape[0]), int(img0.shape[1])

        buf = FrameBuffer(max_frames=max_frames, img_shape_hw=(h, w))
        buf.allocate()

        # First frame: define ts_host_s as grab_end (receive time)
        last_ts_cam = int(ts0)
        last_ts_host = float(grab0_end)

        # For first frame, deltas are 0 by definition
        proc0_start = time.perf_counter()
        buf.append(
            img0,
            ts_cam_ns=int(ts0),
            ts_host_s=float(grab0_end),
            delta_cam_ns=0,
            delta_host_s=0.0,
            host_proc_s=0.0,
            ts_host_grab_start_s=float(grab0_start),
            ts_host_grab_end_s=float(grab0_end),
            ts_host_process_start_s=float(proc0_start),
            ts_host_process_end_s=float(proc0_start),
        )
        buf.host_proc_s[buf.count - 1] = 0.0

        try:
            while self.device.cam.IsGrabbing() and not self._stop_flag.is_set():
                # Stop by duration
                if (time.perf_counter() - t_start) >= float(self.cfg.duration_s):
                    break

                # --- blocking grab timing ---
                grab_start = time.perf_counter()
                img, ts_cam_ns = next(frames_iter)  # next(frames_iter) ist ein blockierender Call, der MAL genau bis zum nächsten Frame blockiert und MAL sofort zurückkommt, wenn bereits Frames im Treiber-/SDK-Buffer warten.
                # < 4ms: frames schon gepuffert, man "holt auf"
                # > 4ms: CPU war kurz blockiert, nächster grab returnt etwas später
                grab_end = time.perf_counter()

                # Backwards-compatible host receive time
                host_receive = float(grab_end)

                delta_host = float(host_receive - last_ts_host)
                delta_cam = int(int(ts_cam_ns) - int(last_ts_cam))

                # --- host-side processing timing (here: buffer copy overhead) ---
                proc_start = time.perf_counter()
                buf.append(
                    img,
                    ts_cam_ns=int(ts_cam_ns),
                    ts_host_s=float(host_receive),
                    delta_cam_ns=int(delta_cam),
                    delta_host_s=float(delta_host),
                    host_proc_s=0.0,  # filled below
                    ts_host_grab_start_s=float(grab_start),
                    ts_host_grab_end_s=float(grab_end),
                    ts_host_process_start_s=float(proc_start),
                    ts_host_process_end_s=float(proc_start),  # filled below
                )
                proc_end = time.perf_counter()
                buf.ts_host_process_end_s[buf.count - 1] = float(proc_end)
                buf.host_proc_s[buf.count - 1] = float(proc_end - proc_start)

                last_ts_cam = int(ts_cam_ns)
                last_ts_host = float(host_receive)

        finally:
            try:
                self.device.stop_grabbing()
            except Exception:
                pass

            # --- After run: dump raw chunks + existing metadata to SSD ---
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
                # --- NEU: übergeben ---
                ts_host_grab_start_s=buf.ts_host_grab_start_s,
                ts_host_grab_end_s=buf.ts_host_grab_end_s,
                ts_host_process_start_s=buf.ts_host_process_start_s,
                ts_host_process_end_s=buf.ts_host_process_end_s,
            )

            # --- Extra timing channels (absolute safety net for later analysis) ---
            self._write_extra_timing_csv(run_dir, buf)

        return RawAcqStats(
            frames_buffered=int(buf.count),
            run_dir=str(run_dir),
            shape_hw=(h, w),
            max_frames=int(max_frames),
        )






# import threading
# import time
# from dataclasses import asdict
# from pathlib import Path
# from typing import Optional, Tuple
# from dataclasses import dataclass
#
# import numpy as np
#
# # camera setup
# from .camera_config import AcquisitionConfig
# from .basler_camera.basler_device import BaslerDevice
# # acquisition image loop
# from .frame_buffer import FrameBuffer
# # image commit to network
# from .raw_chunk_writer import dump_raw_chunks_and_metadata, ChunkWriteConfig
#
#
#
# @dataclass(frozen=True)
# class RawAcqStats:
#     frames_buffered: int
#     run_dir: str
#     shape_hw: Tuple[int, int]
#     max_frames: int
#
#
#
# class FrameGrabber:
#     def __init__(self, device: BaslerDevice, acq_cfg: AcquisitionConfig):
#         self.device = device
#         self.cfg = acq_cfg
#         self._stop_flag = threading.Event()
#
#     def request_stop(self) -> None:
#         self._stop_flag.set()
#         try:
#             self.device.stop_grabbing()
#         except Exception:
#             pass
#
#     def _start_enter_stop_thread(self) -> None:
#         def _wait():
#             input("Press ENTER to stop grabbing...\n")
#             self.request_stop()
#         threading.Thread(target=_wait, daemon=True).start()
#
#     def run(self, *, run_dir: Path, device_cfg_dump: dict, chunk_size: int = 500):
#         # --- Determine max frames + allocate buffer
#         max_frames = int(np.ceil(self.cfg.fps * self.cfg.duration_s)) + 10  # margin
#         # We need image shape -> easiest: grab 1 frame quickly after StartGrabbing
#         if self.cfg.stop_on_enter:
#             self._start_enter_stop_thread()
#
#         self.device.start_grabbing()
#         frames_iter = self.device.iter_frames()
#
#         # warmup: first frame to infer shape
#         img0, ts0 = next(frames_iter)
#         h, w = int(img0.shape[0]), int(img0.shape[1])
#
#         buf = FrameBuffer(max_frames=max_frames, img_shape_hw=(h, w))
#         buf.allocate()
#
#         # store first frame
#         t_start = time.perf_counter()
#         host_receive0 = time.perf_counter()
#         buf.append(
#             img0,
#             ts_cam_ns=int(ts0),
#             ts_host_s=float(host_receive0),
#             delta_cam_ns=0,
#             delta_host_s=0.0,
#             host_proc_s=0.0,
#         )
#
#         last_ts_cam = int(ts0)
#         last_ts_host = float(host_receive0)
#
#         try:
#             while self.device.cam.IsGrabbing() and not self._stop_flag.is_set():
#                 # stop by duration
#                 if (time.perf_counter() - t_start) >= float(self.cfg.duration_s):
#                     break
#
#                 host_receive = time.perf_counter()
#                 img, ts_cam_ns = next(frames_iter)
#
#                 delta_host = float(host_receive - last_ts_host)
#                 delta_cam = int(ts_cam_ns - last_ts_cam)
#
#                 t0 = time.perf_counter()
#                 buf.append(
#                     img,
#                     ts_cam_ns=int(ts_cam_ns),
#                     ts_host_s=float(host_receive),
#                     delta_cam_ns=int(delta_cam),
#                     delta_host_s=float(delta_host),
#                     host_proc_s=0.0,
#                 )
#                 # host_proc hier ist “buffer copy overhead”, nicht disk-write
#                 buf.host_proc_s[buf.count - 1] = float(time.perf_counter() - t0)
#
#                 last_ts_cam = int(ts_cam_ns)
#                 last_ts_host = float(host_receive)
#
#         finally:
#             try:
#                 self.device.stop_grabbing()
#             except Exception:
#                 pass
#
#             # --- After run: dump raw chunks + metadata to SSD
#             acq_cfg_dump = asdict(self.cfg)
#             dump_raw_chunks_and_metadata(
#                 run_dir,
#                 buf_frames=buf.frames,
#                 ts_cam_ns=buf.ts_cam_ns,
#                 ts_host_s=buf.ts_host_s,
#                 delta_cam_ns=buf.delta_cam_ns,
#                 delta_host_s=buf.delta_host_s,
#                 host_proc_s=buf.host_proc_s,
#                 count=buf.count,
#                 device_cfg_dump=device_cfg_dump,
#                 acq_cfg_dump=acq_cfg_dump,
#                 chunk_cfg=ChunkWriteConfig(chunk_size=int(chunk_size)),
#             )
#
#         return RawAcqStats(
#             frames_buffered=int(buf.count),
#             run_dir=str(run_dir),
#             shape_hw=(h, w),
#             max_frames=int(max_frames),
#         )
#
