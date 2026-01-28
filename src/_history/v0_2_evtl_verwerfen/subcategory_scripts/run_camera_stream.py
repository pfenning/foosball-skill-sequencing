"""
ACHTUNG: SPÄTER ALS LIVESTREAM NUTZEN, MUSS DANN ABER NOCH ÜBERARBEITET WERDEN!!!


                                         ___
                                        |   |
                                        |   |
                                        |   |
                                        |   |
                                        |___|

                                          __
                                        /   \
                                        \___/


                    ---------------     ACHTUNG     -----------------

                                         ___
                                        |   |
                                        |   |
                                        |   |
                                        |   |
                                        |___|

                                          __
                                        /   \
                                        \___/









run_camera_stream.py — Legacy-nahe Acquisition mit "Batch-Saving" (RAM-Puffer)
===========================================================================
Ziel (nach deiner Vorgabe):
- Möglichst nahe an Legacy-Philosophie: Während der Aufnahme keine teuren Disk-Operationen.
- Default-Recording: PNGs + frames.csv + snapshots (camera_config + calibration_snapshot + manifest).
- Optional: zusätzlich Raw-Dump (sensor-/array-nah) für Audit/Debug, ohne Default-Overhead.
- Zusätzlich: Timestamp-/Budget-Messung (dt_host_ms, proc_ms, dt_dev_raw) wie bisher.

Warum Batch-Saving?
- Direkte PNG-Speicherung pro Frame killt 250 fps (Encoding + I/O).
- Batch-Saving entspricht dem Legacy-Muster (img_list sammeln, danach speichern), ist aber
  RAM-effizient als Chunk-Buffer implementiert (reduziert Python-Objekt-Overhead).

Voraussetzungen:
- OpenCV (cv2), NumPy, PyYAML
- Projektmodule wie in Existing_code.zip:
  - foosball_skill_sequencing.camera_1.*
  - foosball_skill_sequencing.common.config_loader
  - foosball_skill_sequencing.calibration_2.registry.read_active_calibration_pointer

Hinweis:
- Dieses Script nimmt MONO8 (uint8, 2D) an. Falls du später 16-bit nutzt, bitte anpassen.
"""

import argparse
import csv
import json
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List, Tuple
import threading
import sys


import cv2
import numpy as np
import yaml
from collections import deque
from statistics import mean


from foosball_skill_sequencing.common.config_loader import select_domain_config
from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
from foosball_skill_sequencing.camera_1.factory import build_device
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber

from foosball_skill_sequencing.calibration_2.registry import read_active_calibration_pointer


# -----------------------------
# Helpers
# -----------------------------

def now_iso_ms() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


def safe_mkdir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=False)


def encode_and_write(path: Path, img_u8: np.ndarray, fmt: str, jpg_quality: int) -> None:
    """
    Unicode/UNC-safe: cv2.imencode -> bytes write.
    fmt: "png" or "jpg"
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if fmt == "png":
        ok, buf = cv2.imencode(".png", img_u8)
    elif fmt == "jpg":
        ok, buf = cv2.imencode(".jpg", img_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
    else:
        raise ValueError(f"Unsupported fmt={fmt!r}")

    if not ok:
        raise RuntimeError(f"cv2.imencode failed (fmt={fmt})")
    path.write_bytes(buf.tobytes())


# -----------------------------
# RAM buffer (chunked)
# -----------------------------

@dataclass
class Block:
    frames: np.ndarray  # (block_size, H, W), uint8
    filled: int         # used slots


class ChunkBuffer:
    """
    Speicher-effizienter RAM-Puffer:
    - Speichert Frames in Blöcken fester Größe (zusammenhängender Speicher)
    - Minimiert Python-Listen- und Objekt-Overhead
    """

    def __init__(self, block_size: int, height: int, width: int) -> None:
        self.block_size = int(block_size)
        self.h = int(height)
        self.w = int(width)
        self.blocks: List[Block] = []
        self.total_frames = 0

    def append(self, img_u8: np.ndarray) -> int:
        if img_u8.dtype != np.uint8:
            raise ValueError("Expected uint8 image")
        if img_u8.shape != (self.h, self.w):
            raise ValueError(f"Unexpected shape {img_u8.shape}, expected {(self.h, self.w)}")
        if not img_u8.flags["C_CONTIGUOUS"]:
            img_u8 = img_u8.copy()

        if (not self.blocks) or (self.blocks[-1].filled >= self.block_size):
            arr = np.empty((self.block_size, self.h, self.w), dtype=np.uint8)
            self.blocks.append(Block(frames=arr, filled=0))

        b = self.blocks[-1]
        i = b.filled
        b.frames[i, :, :] = img_u8  # memcpy
        b.filled += 1
        idx = self.total_frames
        self.total_frames += 1
        return idx

    def iter_frames(self):
        for b in self.blocks:
            for i in range(b.filled):
                yield b.frames[i]



class RollingStats:
    """
    Rollendes Fenster für dt_host_ms, proc_ms, dt_dev_raw.
    Liefert robuste Kennzahlen (mean, p50, p90, p99, max) + Over-Budget-Rate.
    """
    def __init__(self, maxlen: int) -> None:
        self.dt_host_ms = deque(maxlen=maxlen)
        self.proc_ms = deque(maxlen=maxlen)
        self.dt_dev_raw = deque(maxlen=maxlen)

    def add(self, dt_host_ms: float | None, proc_ms: float, dt_dev_raw: int | None) -> None:
        if dt_host_ms is not None:
            self.dt_host_ms.append(float(dt_host_ms))
        self.proc_ms.append(float(proc_ms))
        if dt_dev_raw is not None:
            self.dt_dev_raw.append(int(dt_dev_raw))

def _quantiles(xs: list[float], ps: tuple[float, ...]) -> dict[float, float]:
    """
    Simple order-stat quantiles (nearest-rank over sorted list).
    """
    if not xs:
        return {p: float("nan") for p in ps}
    s = sorted(xs)
    n = len(s)
    out: dict[float, float] = {}
    for p in ps:
        idx = int(round((n - 1) * p))
        out[p] = float(s[idx])
    return out

def _summarize_float(xs_deque: deque[float]) -> dict[str, float]:
    xs = list(xs_deque)
    if not xs:
        return {"n": 0.0, "mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "max": float("nan")}
    qs = _quantiles(xs, (0.50, 0.90, 0.99))
    return {
        "n": float(len(xs)),
        "mean": float(mean(xs)),
        "p50": qs[0.50],
        "p90": qs[0.90],
        "p99": qs[0.99],
        "max": float(max(xs)),
    }

def _summarize_int(xs_deque: deque[int]) -> dict[str, float]:
    xs = list(xs_deque)
    if not xs:
        return {"n": 0.0, "mean": float("nan"), "p50": float("nan"), "p90": float("nan"), "p99": float("nan"), "max": float("nan")}
    xs_f = [float(v) for v in xs]
    qs = _quantiles(xs_f, (0.50, 0.90, 0.99))
    return {
        "n": float(len(xs)),
        "mean": float(mean(xs_f)),
        "p50": qs[0.50],
        "p90": qs[0.90],
        "p99": qs[0.99],
        "max": float(max(xs_f)),
    }

def _over_budget_rate(xs_deque: deque[float], budget_ms: float) -> float:
    xs = list(xs_deque)
    if not xs:
        return float("nan")
    over = sum(1 for v in xs if v > budget_ms)
    return 100.0 * over / len(xs)



# -----------------------------
# Raw-dump writer (optional)
# -----------------------------

def write_raw_dump(
    raw_path: Path,
    buf: ChunkBuffer,
    *,
    height: int,
    width: int,
) -> None:
    """
    Schreibt einen sehr einfachen Raw-Dump:
    - Header separat als JSON neben der .raw Datei
    - .raw enthält die Frame-by-frame uint8 Bytes in Aufnahme-Reihenfolge
    """
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with raw_path.open("wb") as f:
        for img in buf.iter_frames():
            f.write(img.tobytes(order="C"))

    header = {
        "format": "uint8_mono_frames",
        "height": int(height),
        "width": int(width),
        "dtype": "uint8",
        "layout": "frames_concatenated_C_order",
        "frames": int(buf.total_frames),
        "byte_order": "native",
    }
    raw_path.with_suffix(".raw.json").write_text(json.dumps(header, indent=2), encoding="utf-8")


# -----------------------------
# Stop-Event & Key-Listener
# -----------------------------
def _key_stop_listener(stop_event: threading.Event, stop_key: str = "q") -> None:
    """
    Einfacher Key-Listener für Terminal:
    - Windows: nutzt msvcrt.getwch()
    - Unix: nutzt sys.stdin.read(1) (blockierend); funktioniert gut in einem echten Terminal.
    Stoppt bei Taste `stop_key` oder bei ESC.
    """
    stop_key = (stop_key or "q").lower()

    # Windows
    try:
        import msvcrt  # type: ignore
        while not stop_event.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch:
                    c = ch.lower()
                    if c == stop_key or ord(ch) == 27:  # ESC
                        stop_event.set()
                        return
            time.sleep(0.01)
    except Exception:
        pass

    # Unix/Linux/macOS
    try:
        while not stop_event.is_set():
            ch = sys.stdin.read(1)  # blockierend
            if not ch:
                continue
            c = ch.lower()
            if c == stop_key or ord(ch) == 27:
                stop_event.set()
                return
    except Exception:
        # Wenn stdin nicht interaktiv ist, einfach nichts tun
        return





# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    # Camera selection
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--raw", action="store_true", help="Acquire raw (uncalibrated). Default: calibrated (if active).")

    # Run control (Legacy-like: finite run recommended)
    ap.add_argument("--duration-s", type=float, default=30.0, help="Record duration in seconds (default: 30).")
    ap.add_argument("--max-frames", type=int, default=0, help="Stop after N delivered frames (0 disables).")

    # Recording outputs (DEFAULT: PNG + frames.csv + snapshots)
    ap.add_argument("--record", action="store_true", help="Enable run folder + PNG + frames.csv + snapshots.")
    ap.add_argument("--runs-subdir", default="runs")
    ap.add_argument("--img-format", choices=["png", "jpg"], default="png")
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--block-size", type=int, default=256, help="Frames per RAM block (default: 256).")

    # Recording only csv, NO images
    ap.add_argument("--no-images", action="store_true", help="Record metadata CSV + snapshots, but do NOT save images (and do not buffer images in RAM).")
    ap.add_argument("--csv-only", action="store_true", help="Alias for --record --no-images (metadata-only run).")

    # Optional Raw dump (OFF by default)
    ap.add_argument("--raw-dump", action="store_true", help="Additionally write .raw dump after run (optional).")

    # Benchmark/timestamps (keine Disk-I/O während Run)
    ap.add_argument("--bench", action="store_true", help="Print periodic BENCH lines during acquisition.")
    ap.add_argument("--budget-ms", type=float, default=4.0)
    ap.add_argument("--report-every-s", type=float, default=2.0)
    ap.add_argument("--bench-window", type=int, default=2000,
                    help="Rolling window size for BENCH stats (default: 2000).")

    # Stop-Event + Key-Listener
    ap.add_argument("--stop-key", type=str, default="q", help="Press this key to stop early (default: q).")
    ap.add_argument("--stop-on-key", action="store_true", help="Enable key shortcut to stop early.")

    # Grabber
    ap.add_argument("--timeout-s", type=float, default=1.0)

    args = ap.parse_args()

    if args.csv_only:
        args.record = True
        args.no_images = True

    if not args.record:
        # In deinem Workflow ist "Trajektorien aufnehmen" praktisch immer record.
        # Trotzdem lassen wir die Option offen; ohne record läuft es als reiner Stream-Test.
        print("[INFO] --record is OFF: will not save any files, only (optional) bench output.")

    # ----------------------------
    # Stop-Event
    # ----------------------------
    stop_event = threading.Event()
    if args.stop_on_key:
        print(f"[INFO] Stop-on-key enabled. Press '{args.stop_key}' (or ESC) to stop early.")
        t = threading.Thread(target=_key_stop_listener, args=(stop_event, args.stop_key), daemon=True)
        t.start()

    # ----------------------------
    # Resolve data_root (wie im Project)
    # ----------------------------
    configs_root = Path("configs")
    paths_local_file = configs_root / "paths_local.yaml"
    with paths_local_file.open("r", encoding="utf-8") as f:
        paths_local = yaml.safe_load(f)

    repo_img = paths_local["local_repo_image"]
    data_root = Path(repo_img["data_root"])
    raw_root = data_root / repo_img.get("raw_subdir", "raw")
    runs_root = raw_root / args.runs_subdir
    runs_root.mkdir(parents=True, exist_ok=True)

    # ----------------------------
    # Resolve camera config
    # ----------------------------
    selection = select_domain_config(
        configs_root=configs_root,
        domain="camera",
        override_filename=args.camera_config,
        strict_active=True,
    )
    camera_cfg = load_camera_config(selection.resolved_file)

    calibrated = not args.raw
    device = build_device(camera_cfg, calibrated=calibrated)

    # ----------------------------
    # Acquisition buffers (RAM)
    # ----------------------------
    chunk_buf: Optional[ChunkBuffer] = None
    h = w = None  # set after first frame

    # Per-frame metadata (stored in RAM, written after run)
    frame_ids: List[int] = []
    ts_host_s_list: List[float] = []
    dev_raw_list: List[Optional[int]] = []
    calib_applied_list: List[int] = []
    calib_id_list: List[str] = []

    # Timing (optional)
    dt_host_ms_list: List[Optional[float]] = []
    dt_dev_raw_list: List[Optional[int]] = []
    proc_ms_list: List[float] = []

    prev_ts_host_s: Optional[float] = None
    prev_dev_raw: Optional[int] = None
    rolling = RollingStats(maxlen=int(args.bench_window)) if args.bench else None

    # ----------------------------
    # Acquire (no disk I/O)
    # ----------------------------
    run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"[RUN] id={run_id} mode={'raw' if args.raw else 'calibrated'} duration_s={args.duration_s}")

    t_start = time.perf_counter()
    t_last_report = t_start
    delivered = 0



    # ----------------------------
    # FRAME - LOOP
    # ----------------------------
    with FrameGrabber(
        device=device,
        buffer_count=int(camera_cfg.buffer_count),
        drop_policy=camera_cfg.drop_policy,
    ) as grabber:
        frames_iter = grabber.frames(timeout_s=float(args.timeout_s))

        while True:
            # Stop by key
            if stop_event.is_set():
                break

            # Stop by duration
            if args.duration_s > 0.0 and (time.perf_counter() - t_start) >= float(args.duration_s):
                break
            # Stop by max frames
            if args.max_frames > 0 and delivered >= int(args.max_frames):
                break

            try:
                frame = next(frames_iter)
            except TimeoutError:
                now = time.perf_counter()
                if now - t_last_report >= float(args.report_every_s):
                    snap = grabber.stats.snapshot()
                    print(f"[STATS] produced={snap['frames_produced']} delivered={snap['frames_delivered']} dropped={snap['frames_dropped']}")
                    t_last_report = now
                continue

            t0 = time.perf_counter()

            img = frame.image
            if img is None or getattr(img, "size", 0) == 0:
                continue

            # Expect mono8; ensure contiguous uint8
            if img.dtype != np.uint8:
                img_u8 = img.astype(np.uint8, copy=False)
            else:
                img_u8 = img
            if not img_u8.flags["C_CONTIGUOUS"]:
                img_u8 = img_u8.copy()

            if chunk_buf is None:
                if img_u8.ndim != 2:
                    raise RuntimeError(f"Expected mono image 2D, got shape={img_u8.shape}")
                h, w = img_u8.shape
                chunk_buf = ChunkBuffer(block_size=int(args.block_size), height=int(h), width=int(w))
                print(f"[RAM] buffer init H={h} W={w} block_size={args.block_size}")

            # Store frame pixels in RAM (critical path: memcpy only)
            frame_index = chunk_buf.append(img_u8)

            t1 = time.perf_counter()
            proc_ms = (t1 - t0) * 1000.0

            # Host dt
            dt_host_ms: Optional[float] = None
            if prev_ts_host_s is not None:
                dt_host_ms = (frame.ts_host_s - prev_ts_host_s) * 1000.0
            prev_ts_host_s = frame.ts_host_s

            # Device timestamp raw
            dev_raw = None
            try:
                dev_raw = (frame.camera_meta or {}).get("device_timestamp_raw", None)
            except Exception:
                dev_raw = None

            dt_dev_raw: Optional[int] = None
            if isinstance(dev_raw, int) and isinstance(prev_dev_raw, int):
                dt_dev_raw = dev_raw - prev_dev_raw
            if isinstance(dev_raw, int):
                prev_dev_raw = dev_raw

            # Calibration meta
            cal = (frame.camera_meta or {}).get("calibration", {})
            applied = int(bool(isinstance(cal, dict) and cal.get("applied", False)))
            cid = ""
            if isinstance(cal, dict):
                cid = str(cal.get("calib_id") or "")

            # Store meta in RAM (align by frame_index)
            # (frame_index ist fortlaufend; wir nutzen es später für img_file)
            frame_ids.append(int(frame.frame_id))
            ts_host_s_list.append(float(frame.ts_host_s))
            dev_raw_list.append(int(dev_raw) if isinstance(dev_raw, int) else None)
            calib_applied_list.append(applied)
            calib_id_list.append(cid)

            if args.bench:
                dt_host_ms_list.append(dt_host_ms)
                dt_dev_raw_list.append(dt_dev_raw)
                proc_ms_list.append(proc_ms)

            if rolling is not None:
                rolling.add(dt_host_ms=dt_host_ms, proc_ms=proc_ms, dt_dev_raw=dt_dev_raw)

            delivered += 1

            now = time.perf_counter()
            if now - t_last_report >= float(args.report_every_s):
                snap = grabber.stats.snapshot()

                if rolling is not None:
                    dt_sum = _summarize_float(rolling.dt_host_ms)
                    pr_sum = _summarize_float(rolling.proc_ms)
                    dv_sum = _summarize_int(rolling.dt_dev_raw)

                    over_rate = _over_budget_rate(rolling.dt_host_ms, float(args.budget_ms))

                    msg = (
                        "[BENCH] "
                        f"mode={'raw' if args.raw else 'calibrated'}"
                        f" | produced={snap['frames_produced']} delivered={snap['frames_delivered']} dropped={snap['frames_dropped']}"
                        f" | dt_host_ms(n={int(dt_sum['n'])} mean={dt_sum['mean']:.3f} p50={dt_sum['p50']:.3f} p90={dt_sum['p90']:.3f} p99={dt_sum['p99']:.3f} max={dt_sum['max']:.3f})"
                        f" | proc_ms(n={int(pr_sum['n'])} mean={pr_sum['mean']:.3f} p90={pr_sum['p90']:.3f} p99={pr_sum['p99']:.3f} max={pr_sum['max']:.3f})"
                        f" | over_budget(dt>{args.budget_ms:.2f}ms)={over_rate:.1f}%"
                    )

                    # Device timestamp delta ist optional; nur ausgeben, wenn vorhanden
                    if int(dv_sum["n"]) > 0:
                        msg += (
                            f" | dt_dev_raw(n={int(dv_sum['n'])} mean={dv_sum['mean']:.0f} "
                            f"p50={dv_sum['p50']:.0f} p90={dv_sum['p90']:.0f} p99={dv_sum['p99']:.0f} max={dv_sum['max']:.0f})"
                        )

                    print(msg)
                else:
                    print(
                        f"[STATS] produced={snap['frames_produced']} delivered={snap['frames_delivered']} dropped={snap['frames_dropped']}")

                t_last_report = now

    print(f"[DONE] acquired frames (RAM) = {delivered}")

    if not args.record:
        return

    if chunk_buf is None or chunk_buf.total_frames != delivered:
        # Should usually match; if not, still proceed with what we have.
        print(f"[WARN] chunk_buf_frames={0 if chunk_buf is None else chunk_buf.total_frames} meta_frames={delivered}")

    assert chunk_buf is not None and h is not None and w is not None

    # ----------------------------
    # Create run folder AFTER acquisition (disk I/O allowed now)
    # ----------------------------
    run_root = runs_root / run_id
    imgs_dir = run_root / "imgs"
    artifacts_dir = run_root / "artifacts"

    safe_mkdir(run_root)
    imgs_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Copy resolved camera config
    shutil.copy2(selection.resolved_file, artifacts_dir / "camera_config_resolved.yaml")

    # Calibration snapshot (if active)
    calib_info: Dict[str, Any] = {"active_pointer": None, "snapshot_copied": False, "calib_dir": None}
    try:
        ptr = read_active_calibration_pointer()
        calib_id = ptr.get("calib_id") if isinstance(ptr, dict) else getattr(ptr, "calib_id", None)
        calib_info["active_pointer"] = {"calib_id": calib_id}
        if calib_id:
            calib_dir = Path("artifacts") / "calibrations" / str(calib_id)
            calib_info["calib_dir"] = str(calib_dir)
            snapshot_dir = artifacts_dir / "calibration_snapshot"
            shutil.copytree(calib_dir, snapshot_dir)
            calib_info["snapshot_copied"] = True
    except Exception as e:
        calib_info["error"] = repr(e)

    # Manifest
    manifest = {
        "run_id": run_id,
        "created_local": datetime.now().isoformat(timespec="seconds"),
        "mode": {"raw": bool(args.raw), "calibrated": bool(calibrated)},
        "paths": {
            "data_root": str(data_root),
            "raw_root": str(raw_root),
            "run_root": str(run_root),
            "imgs_dir": str(imgs_dir),
            "artifacts_dir": str(artifacts_dir),
        },
        "camera_config": {
            "source": selection.source,
            "active_file": str(selection.active_file) if selection.active_file else None,
            "resolved_file": str(selection.resolved_file),
        },
        "calibration": calib_info,
        "recording": {
            "batch_to_ram": (not args.no_images),
            "frames": int(delivered),
            "height": int(h) if h is not None else None,
            "width": int(w) if w is not None else None,
            "dtype": "uint8",
            "img_format": None if args.no_images else args.img_format,
            "jpg_quality": int(args.jpg_quality),
            "raw_dump_enabled": bool(args.raw_dump),
            "images_saved": (not args.no_images),
            "csv_saved": True,
        },
        "benchmark": {"enabled": bool(args.bench), "budget_ms": float(args.budget_ms)},
    }
    (artifacts_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # frames.csv (nach Run; enthält Timing-Spalten, falls bench aktiv war)
    frames_csv = artifacts_dir / "frames.csv"
    with frames_csv.open("w", encoding="utf-8", newline="") as f:
        w_csv = csv.writer(f)
        w_csv.writerow([
            "frame_index",           # 0..N-1 (korrespondiert zu Bilddateinamen)
            "frame_id",              # original frame_id (Device/Grabber)
            "ts_host_s",
            "device_timestamp_raw",
            "dt_host_ms",
            "dt_dev_raw",
            "proc_ms",
            "calib_applied",
            "calib_id",
            # --- Trajectory / pose placeholders (to be filled later) ---
            "tx_m", "ty_m", "tz_m",
            "rx_rad", "ry_rad", "rz_rad",
            "vx_mps", "vy_mps", "vz_mps",
            "wx_radps", "wy_radps", "wz_radps",
            "quality_score",
            # --- link to image file (empty if --no-images) ---
            "img_file",
        ])

        n = chunk_buf.total_frames
        for i in range(n):
            img_file = "" if args.no_images else f"frame_{i:06d}.{args.img_format}"

            dt_host = "" if (not args.bench or i >= len(dt_host_ms_list) or dt_host_ms_list[i] is None) else f"{dt_host_ms_list[i]:.6f}"
            dt_dev = "" if (not args.bench or i >= len(dt_dev_raw_list) or dt_dev_raw_list[i] is None) else str(dt_dev_raw_list[i])
            proc = "" if (not args.bench or i >= len(proc_ms_list)) else f"{proc_ms_list[i]:.6f}"

            dev_raw = "" if dev_raw_list[i] is None else str(dev_raw_list[i])

            w_csv.writerow([
                i,
                frame_ids[i],
                f"{ts_host_s_list[i]:.9f}",
                "" if dev_raw_list[i] is None else str(dev_raw_list[i]),
                "" if (not args.bench or i >= len(dt_host_ms_list) or dt_host_ms_list[
                    i] is None) else f"{dt_host_ms_list[i]:.6f}",
                "" if (not args.bench or i >= len(dt_dev_raw_list) or dt_dev_raw_list[i] is None) else str(
                    dt_dev_raw_list[i]),
                "" if (not args.bench or i >= len(proc_ms_list)) else f"{proc_ms_list[i]:.6f}",
                calib_applied_list[i],
                calib_id_list[i],
                # placeholders:
                "", "", "",
                "", "", "",
                "", "", "",
                "", "", "",
                "",
                img_file,
            ])

    # Optional raw dump
    if args.raw_dump and args.no_images:
        print("[WARN] --raw-dump requested but --no-images is enabled; skipping raw dump.")
    elif args.raw_dump:
        raw_path = artifacts_dir / "frames.raw"
        print(f"[SAVE] writing raw dump: {raw_path}")
        write_raw_dump(raw_path, chunk_buf, height=int(h), width=int(w))

    # Batch save images (after run)
    if args.no_images:
        print("[SAVE] --no-images enabled: skipping image export.")
    else:
        assert chunk_buf is not None
        print(f"[SAVE] writing {chunk_buf.total_frames} images as {args.img_format} to: {imgs_dir}")

        i_img = 0
        for img_arr in chunk_buf.iter_frames():
            out_path = imgs_dir / f"frame_{i_img:06d}.{args.img_format}"
            encode_and_write(out_path, img_arr, args.img_format, int(args.jpg_quality))
            i_img += 1
            if i_img % 500 == 0:
                print(f"[SAVE] {i_img}/{chunk_buf.total_frames} written")

        print("[SAVE] done.")


if __name__ == "__main__":
    main()


# ------------------------
# DEFAULT THIS ONE
# ------------------------
#   python scripts/subcategory_scripts/run_camera_stream.py  --record --bench --duration-s 30 --stop-on-key --stop-key q

# run-struktur + csv + snapshots, OHNE IMAGES
#   --csv-only --duration-s 30 --bench

# PNG + CSV + snapshots + optional raw dump
#   --record --raw-dump --duration-s 30 --bench


# Standard (dein Default): PNG + frames.csv + snapshots, 30 s @ 250 fps
# python run_camera_stream.py --record --duration-s 30 --bench
#
# Optionaler Audit-Run mit zusätzlichem Raw-Dump
# python run_camera_stream.py --record --duration-s 30 --bench --raw-dump
#
# Falls du später Speicher/Schreibzeit reduzieren willst (ohne Informationsverlust für Geometrie meist okay):
# python run_camera_stream.py --record --duration-s 30 --bench --img-format jpg --jpg-quality 95