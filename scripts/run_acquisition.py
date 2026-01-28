"""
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
from foosball_skill_sequencing.common.registry import read_active_calibration_pointer

from foosball_skill_sequencing.acquisition.basler_camera.basler_config import load_camera_config
from foosball_skill_sequencing.acquisition.basler_camera.factory import build_device

from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber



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

    # calibrated = not args.raw
    device = build_device(camera_cfg, calibrated=False)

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
        "mode": {"raw": bool(args.raw), "calibrated": bool(False)},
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


# """
# (1) raw recording
#
# SSD-Staging + Commit ins Netzwerk!
#
# Während run:
#   - RAW frames sequentiell in eine Chunk-Datei schreiben (sehr schnell)
#   - CSV-Index schreiben (Offsets, Shape, dtype, device ids, timestamps)
#
# Nach run (Commit):
#   - Run-Ordner ins Netzwerk committen
#   - PNGs im Netzwerk aus der RAW-Chunk-Datei exportieren
#   - (Optional) staging kann danach gelöscht werden (commit_mode=move)
# """
#
# from __future__ import annotations
#
# import argparse
# import csv
# import hashlib
# import os
# import shutil
# from dataclasses import dataclass
# from datetime import datetime, timezone
# from pathlib import Path
# from typing import Any, Optional
#
# import cv2
# import numpy as np
# import yaml
#
# from foosball_skill_sequencing.acquisition.camera_config import (
#     load_active_acquisition_config,
#     load_stream_policy_config,
# )
# from foosball_skill_sequencing.acquisition.basler_camera.basler_config import load_basler_camera_config
# from foosball_skill_sequencing.acquisition.frame_grabber import BaslerFrameGrabber
# from foosball_skill_sequencing.acquisition.types import (
#     CameraRuntimeInfo,
#     RunIntegrity,
#     RunStartRecord,
#     utc_now_rfc3339_micro,
# )
#
# FRAME_BUDGET_MS = 4.0
# FRAME_BUDGET_NS = int(FRAME_BUDGET_MS * 1e6)
#
#
# def _utc_run_id() -> str:
#     return datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
#
#
# def _sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
#     h = hashlib.sha256()
#     with path.open("rb") as f:
#         while True:
#             b = f.read(chunk)
#             if not b:
#                 break
#             h.update(b)
#     return h.hexdigest()
#
#
# def _atomic_write_yaml(path: Path, obj: Any) -> None:
#     path.parent.mkdir(parents=True, exist_ok=True)
#     tmp = path.with_suffix(path.suffix + ".tmp")
#     with tmp.open("w", encoding="utf-8") as f:
#         yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)
#     os.replace(tmp, path)
#
#
# def _write_yaml(path: Path, obj: Any) -> None:
#     path.parent.mkdir(parents=True, exist_ok=True)
#     with path.open("w", encoding="utf-8") as f:
#         yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)
#
#
# def _load_final_data_root_from_paths_local(repo_root: Path) -> Path:
#     """
#     Source of truth:
#       configs/paths_local.yaml -> local_repo_image.data_root
#     """
#     paths_local = repo_root / "configs" / "paths_local.yaml"
#     if not paths_local.exists():
#         raise RuntimeError("configs/paths_local.yaml not found.")
#     obj = yaml.safe_load(paths_local.read_text(encoding="utf-8")) or {}
#     try:
#         return Path(obj["local_repo_image"]["data_root"])
#     except Exception as e:
#         raise RuntimeError(
#             "configs/paths_local.yaml must contain:\n"
#             "local_repo_image:\n"
#             "  data_root: <PATH>\n"
#         ) from e
#
#
# def _camera_runtime_info_from_grabber(grabber: BaslerFrameGrabber) -> CameraRuntimeInfo:
#     cam = grabber.cam
#     if cam is None:
#         return CameraRuntimeInfo(vendor=None, model=None, serial_number=None, firmware_version=None,
#                                  device_version=None)
#
#     vendor = model = serial = fw = devver = None
#     try:
#         info = cam.GetDeviceInfo()
#         try:
#             vendor = info.GetVendorName()
#         except Exception:
#             pass
#         try:
#             model = info.GetModelName()
#         except Exception:
#             pass
#         try:
#             serial = info.GetSerialNumber()
#         except Exception:
#             pass
#     except Exception:
#         pass
#
#     try:
#         fw = str(cam.DeviceFirmwareVersion.Value)
#     except Exception:
#         fw = None
#     try:
#         devver = str(cam.DeviceVersion.Value)
#     except Exception:
#         devver = None
#
#     return CameraRuntimeInfo(vendor=vendor, model=model, serial_number=serial, firmware_version=fw,
#                              device_version=devver)
#
#
# def _dir_size_bytes(root: Path) -> int:
#     total = 0
#     for p in root.rglob("*"):
#         if p.is_file():
#             try:
#                 total += p.stat().st_size
#             except OSError:
#                 pass
#     return total
#
#
# def _commit_run_to_final_root(*, staging_run_root: Path, final_data_root: Path, run_id: str, mode: str) -> Path:
#     dst = final_data_root / "runs" / run_id
#     dst.parent.mkdir(parents=True, exist_ok=True)
#     if dst.exists():
#         raise RuntimeError(f"Destination run folder already exists: {dst}")
#     if mode not in ("copy", "move"):
#         raise ValueError(f"Invalid commit mode: {mode!r} (expected 'copy' or 'move')")
#     if mode == "move":
#         shutil.move(str(staging_run_root), str(dst))
#     else:
#         shutil.copytree(staging_run_root, dst)
#     return dst
#
#
# def _compute_integrity(index_rows: list[dict[str, Any]]) -> RunIntegrity:
#     if not index_rows:
#         raise RuntimeError("No frames written; cannot compute integrity.")
#
#     # host-assigned frame_id (always monotonic if your loop runs)
#     ids = [int(r["frame_id"]) for r in index_rows]
#     ids_sorted = sorted(ids)
#     first_id, last_id = ids_sorted[0], ids_sorted[-1]
#     frames_written = len(ids_sorted)
#     expected = (last_id - first_id + 1)
#     dropped = expected - frames_written
#     drop_detected = dropped != 0
#
#     # Stronger hint: check device_block_id continuity if available
#     dev_ids = []
#     for r in index_rows:
#         v = r.get("device_block_id", "")
#         if v not in ("", None, "None"):
#             try:
#                 dev_ids.append(int(v))
#             except Exception:
#                 pass
#     device_drop_detected = False
#     device_dropped_frames = 0
#     if len(dev_ids) >= 2:
#         dev_sorted = sorted(dev_ids)
#         dev_expected = dev_sorted[-1] - dev_sorted[0] + 1
#         device_dropped_frames = dev_expected - len(dev_sorted)
#         device_drop_detected = device_dropped_frames != 0
#
#     ts_utc_first = index_rows[0]["ts_utc"]
#     ts_utc_last = index_rows[-1]["ts_utc"]
#
#     host_ns = [int(r["ts_host_ns"]) for r in index_rows]
#     dts_ns = [host_ns[i] - host_ns[i - 1] for i in range(1, len(host_ns))]
#     mean_dt_ms = (sum(dts_ns) / len(dts_ns)) / 1e6 if dts_ns else None
#     max_dt_ms = (max(dts_ns)) / 1e6 if dts_ns else None
#     min_dt_ms = (min(dts_ns)) / 1e6 if dts_ns else None
#
#     dev_raw = [r.get("ts_device_raw", "") for r in index_rows]
#     first_dev = None
#     last_dev = None
#     for v in dev_raw:
#         if v not in (None, "", "None"):
#             first_dev = int(v)
#             break
#     for v in reversed(dev_raw):
#         if v not in (None, "", "None"):
#             last_dev = int(v)
#             break
#
#     # NOTE: We map "drop_detected" to a conservative OR: host-id continuity OR device continuity.
#     # This is the dataset-correct behavior.
#     return RunIntegrity(
#         frames_written=frames_written,
#         first_frame_id=first_id,
#         last_frame_id=last_id,
#         dropped_frames=dropped,  # nur host-id Kontinuität
#         drop_detected=bool(drop_detected),  # nur host-id Kontinuität
#         first_ts_utc=ts_utc_first,
#         last_ts_utc=ts_utc_last,
#         first_ts_host_ns=int(index_rows[0]["ts_host_ns"]),
#         last_ts_host_ns=int(index_rows[-1]["ts_host_ns"]),
#         first_ts_device_raw=first_dev,
#         last_ts_device_raw=last_dev,
#         mean_dt_host_ms=mean_dt_ms,
#         max_dt_host_ms=max_dt_ms,
#         min_dt_host_ms=min_dt_ms,
#     )
#
#
# def _dt_percentiles_ms(dt_ns: list[int], ps: tuple[float, ...] = (50.0, 95.0, 99.0)) -> dict[str, float]:
#     """
#     Percentiles of dt list (ns) converted to ms.
#     Uses numpy for robustness.
#     """
#     if not dt_ns:
#         return {f"p{int(p)}_ms": 0.0 for p in ps}
#     arr = np.asarray(dt_ns, dtype=np.int64)
#     out: dict[str, float] = {}
#     for p in ps:
#         out[f"p{int(p)}_ms"] = float(np.percentile(arr, p) / 1e6)
#     return out
#
#
# def _continuity_stats_from_ids(ids: list[int]) -> dict[str, Any]:
#     """
#     Compute continuity stats for monotonically increasing integer IDs.
#     """
#     if len(ids) < 2:
#         return {"checked": False, "drop_detected": False, "dropped_frames": 0, "first": None, "last": None}
#
#     s = sorted(ids)
#     expected = s[-1] - s[0] + 1
#     dropped = expected - len(s)
#     return {
#         "checked": True,
#         "drop_detected": dropped != 0,
#         "dropped_frames": dropped,
#         "first": s[0],
#         "last": s[-1],
#     }
#
#
# def _device_integrity_stats(index_rows: list[dict[str, Any]]) -> dict[str, Any]:
#     """
#     Device-ground-truth-ish integrity:
#     - block_id continuity (often available)
#     - chunk frame counter continuity (if enabled)
#     """
#     block_ids: list[int] = []
#     chunk_fc: list[int] = []
#
#     for r in index_rows:
#         v = r.get("device_block_id", "")
#         if v not in ("", None, "None"):
#             try:
#                 block_ids.append(int(v))
#             except Exception:
#                 pass
#
#         v2 = r.get("device_frame_counter", "")
#         if v2 not in ("", None, "None"):
#             try:
#                 chunk_fc.append(int(v2))
#             except Exception:
#                 pass
#
#     return {
#         "block_id": _continuity_stats_from_ids(block_ids),
#         "chunk_frame_counter": _continuity_stats_from_ids(chunk_fc),
#         "note": "BlockID is common; ChunkFramecounter requires ChunkData enabled on camera.",
#     }
#
#
# # -----------------------------------------------------------------------------
# # RAW chunk writer/reader
# # -----------------------------------------------------------------------------
# @dataclass
# class RawChunkSpec:
#     rel_raw_path: str
#     rel_png_dir: str
#
#
# class RawChunkWriter:
#     """
#     Writes frames sequentially to one .raw file:
#       - no per-frame file overhead
#       - maximum throughput on SSD
#
#     Index stores offsets + nbytes + shape + dtype.
#     """
#
#     def __init__(self, raw_path: Path) -> None:
#         raw_path.parent.mkdir(parents=True, exist_ok=True)
#         self._f = raw_path.open("wb")
#         self._pos = 0
#
#     def write_frame(self, img: np.ndarray) -> tuple[int, int, str, int, int]:
#         if not isinstance(img, np.ndarray):
#             img = np.asarray(img)
#
#         if img.ndim != 2:
#             raise RuntimeError(f"Only 2D mono frames supported in acquisition. Got shape={img.shape}")
#
#         # Keep dtype as delivered. For PNG export we support uint8/uint16.
#         dtype_str = str(img.dtype)
#         h, w = int(img.shape[0]), int(img.shape[1])
#         b = img.tobytes(order="C")
#
#         offset = self._pos
#         nbytes = len(b)
#         self._f.write(b)
#         self._pos += nbytes
#         return offset, nbytes, dtype_str, w, h
#
#     def close(self) -> None:
#         try:
#             self._f.flush()
#         finally:
#             self._f.close()
#
#
# def _export_pngs_from_raw_chunk(
#         *,
#         raw_path: Path,
#         index_rows: list[dict[str, Any]],
#         dst_png_dir: Path,
#         compression: int = 0,
# ) -> dict[str, Any]:
#     """
#     Convert RAW chunk frames into PNGs at destination (network/UNC safe).
#
#     Robustness:
#     - ensure parent dirs exist
#     - use cv2.imencode + Path.tofile to handle Unicode/UNC paths on Windows
#     """
#     dst_png_dir.mkdir(parents=True, exist_ok=True)
#
#     supported = {"uint8", "uint16"}
#     exported = 0
#
#     encode_params = [cv2.IMWRITE_PNG_COMPRESSION, int(compression)]
#
#     with raw_path.open("rb") as f:
#         for r in index_rows:
#             frame_id = int(r["frame_id"])
#             offset = int(r["raw_offset_bytes"])
#             nbytes = int(r["raw_nbytes"])
#             w = int(r["width"])
#             h = int(r["height"])
#             dtype_str = str(r["dtype"])
#
#             f.seek(offset)
#             buf = f.read(nbytes)
#             if len(buf) != nbytes:
#                 raise RuntimeError(f"RAW read short: frame_id={frame_id} expected={nbytes} got={len(buf)}")
#
#             if dtype_str not in supported:
#                 raise RuntimeError(f"Unsupported dtype for PNG export: {dtype_str}. Use Mono8/Mono16 in acquisition.")
#
#             arr = np.frombuffer(buf, dtype=np.dtype(dtype_str))
#             img = arr.reshape((h, w))
#
#             out = dst_png_dir / f"frame_{frame_id:06d}.png"
#             out.parent.mkdir(parents=True, exist_ok=True)
#
#             # Robust write for UNC/Unicode:
#             ok, enc = cv2.imencode(".png", img, encode_params)
#             if not ok:
#                 raise RuntimeError(f"PNG encoding failed: frame_id={frame_id}")
#
#             try:
#                 enc.tofile(str(out))  # Windows-safe for UNC/unicode paths
#             except Exception as e:
#                 raise RuntimeError(f"Failed to write PNG bytes to: {out}") from e
#
#             exported += 1
#
#     return {
#         "exported_png_count": exported,
#         "png_compression": int(compression),
#         "writer": "cv2.imencode+tofile (UNC/unicode safe)",
#     }
#
#
# # -----------------------------------------------------------------------------
# # Main
# # -----------------------------------------------------------------------------
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--active", default="configs/acquisition/active.yaml")
#     ap.add_argument("--device", default="basler", choices=["basler"])
#     ap.add_argument("--max-frames", type=int, default=None)
#     ap.add_argument("--no-commit", action="store_true")
#     ap.add_argument("--commit-mode", choices=["copy", "move"], default=None)
#     ap.add_argument("--png-compression", type=int, default=0)  # export-time (commit), 0 fastest lossless
#     args = ap.parse_args()
#
#     repo_root = Path(__file__).resolve().parents[1]
#
#     active = load_active_acquisition_config(repo_root / args.active)
#     stream_cfg = load_stream_policy_config(repo_root / active.stream_config)
#     basler_cfg = load_basler_camera_config(repo_root / active.camera_config)
#
#     # StreamPolicyConfig is FLAT
#     staging_enabled = bool(stream_cfg.staging_enabled)
#     staging_root = Path(stream_cfg.staging_root)
#
#     commit_enabled = bool(stream_cfg.commit_enabled) and (not args.no_commit)
#     commit_mode = str(stream_cfg.commit_mode)
#     if args.commit_mode is not None:
#         commit_mode = args.commit_mode
#
#     if not staging_enabled:
#         raise RuntimeError("staging_enabled must be true.")
#     if not (0 <= int(args.png_compression) <= 9):
#         raise ValueError("--png-compression must be in [0..9].")
#
#     final_data_root: Optional[Path] = None
#     if commit_enabled:
#         final_data_root = _load_final_data_root_from_paths_local(repo_root)
#
#     run_id = _utc_run_id()
#     start_utc = utc_now_rfc3339_micro()
#
#     # outputs from config
#     frames_dir_rel = stream_cfg.outputs.frames_dir  # will be used on FINAL as PNG dir
#     index_csv_rel = stream_cfg.outputs.index_csv
#     run_start_rel = stream_cfg.outputs.run_start_yaml
#     manifest_rel = stream_cfg.outputs.manifest_yaml
#
#     # RAW chunk spec (project-specific)
#     # standard: STAC Asset href concept (adapted)
#     raw_spec = RawChunkSpec(
#         rel_raw_path="raw/chunks/frames.raw",
#         rel_png_dir=frames_dir_rel,  # e.g. raw/frames
#     )
#
#     # staging paths
#     staging_run_root = staging_root / "runs" / run_id
#     staging_index_path = staging_run_root / index_csv_rel
#     staging_run_start_path = staging_run_root / run_start_rel
#     staging_manifest_path = staging_run_root / manifest_rel
#     staging_raw_path = staging_run_root / raw_spec.rel_raw_path
#
#     staging_run_root.mkdir(parents=True, exist_ok=True)
#     staging_index_path.parent.mkdir(parents=True, exist_ok=True)
#     staging_raw_path.parent.mkdir(parents=True, exist_ok=True)
#
#     # provenance hashes
#     stream_cfg_abs = (repo_root / active.stream_config).resolve()
#     cam_cfg_abs = (repo_root / active.camera_config).resolve()
#     stream_cfg_sha = _sha256_file(stream_cfg_abs) if stream_cfg_abs.exists() else None
#     cam_cfg_sha = _sha256_file(cam_cfg_abs) if cam_cfg_abs.exists() else None
#
#     # acquisition
#     index_rows: list[dict[str, Any]] = []
#     loop_dt_ns: list[int] = []
#     over_budget_ns: list[int] = []
#
#     writer = RawChunkWriter(staging_raw_path)
#
#     try:
#         with BaslerFrameGrabber(basler_cfg) as grabber:
#             cam_rt = _camera_runtime_info_from_grabber(grabber)
#
#             # run_start.yaml (immediately)
#             run_start = RunStartRecord(
#                 run_id=run_id,
#                 start_time_utc=start_utc,  # standard: RFC 3339
#                 device_kind="basler_pylon",
#                 camera_runtime=cam_rt,
#                 stream_policy_path=str(active.stream_config),
#                 camera_config_path=str(active.camera_config),
#                 notes={"operator": "TODO", "purpose": "expert_trajectory_acquisition"},
#             )
#
#             _write_yaml(
#                 staging_run_start_path,
#                 {
#                     "run_id": run_start.run_id,
#                     "start_time_utc": run_start.start_time_utc,
#                     "device_kind": run_start.device_kind,
#                     "camera_runtime": {
#                         "vendor": cam_rt.vendor,
#                         "model": cam_rt.model,
#                         "serial_number": cam_rt.serial_number,
#                         "firmware_version": cam_rt.firmware_version,
#                         "device_version": cam_rt.device_version,
#                     },
#                     "configs": {
#                         "stream_policy": {"path": run_start.stream_policy_path, "sha256": stream_cfg_sha},
#                         "camera_config": {"path": run_start.camera_config_path, "sha256": cam_cfg_sha},
#                     },
#                     "notes": run_start.notes,
#                 },
#             )
#
#             # index CSV schema (expanded for raw chunks)
#             fieldnames = [
#                 "frame_id",
#                 "ts_utc",
#                 "ts_host_ns",
#                 "ts_device_raw",
#                 "device_block_id",
#                 "device_frame_counter",
#                 "pixel_format",
#                 "width",
#                 "height",
#                 "dtype",
#                 "raw_rel_path",
#                 "raw_offset_bytes",
#                 "raw_nbytes",
#             ]
#
#             with staging_index_path.open("w", newline="", encoding="utf-8") as fcsv:
#                 w = csv.DictWriter(fcsv, fieldnames=fieldnames)
#                 w.writeheader()
#
#                 prev_host_ns: Optional[int] = None
#
#                 while True:
#                     if args.max_frames is not None and len(index_rows) >= int(args.max_frames):
#                         break
#
#                     rec = grabber.grab(timeout_ms=2000)
#
#                     # LOOP budget measurement (host timestamp diff of delivered frames)
#                     if prev_host_ns is not None:
#                         dt = int(rec.ts_host_ns) - int(prev_host_ns)
#                         loop_dt_ns.append(dt)
#                         if dt > FRAME_BUDGET_NS:
#                             over_budget_ns.append(dt - FRAME_BUDGET_NS)
#                     prev_host_ns = int(rec.ts_host_ns)
#
#                     # RAW chunk write
#                     raw_offset, raw_nbytes, dtype_str, w_px, h_px = writer.write_frame(rec.image)
#
#                     row = {
#                         "frame_id": rec.frame_id,
#                         "ts_utc": rec.ts_utc,
#                         "ts_host_ns": rec.ts_host_ns,
#                         "ts_device_raw": "" if rec.ts_device_raw is None else rec.ts_device_raw,
#                         "device_block_id": "" if rec.device_block_id is None else rec.device_block_id,
#                         "device_frame_counter": "" if rec.device_frame_counter is None else rec.device_frame_counter,
#                         "pixel_format": rec.pixel_format or "",
#                         "width": w_px,
#                         "height": h_px,
#                         "dtype": dtype_str,
#                         "raw_rel_path": raw_spec.rel_raw_path,
#                         "raw_offset_bytes": raw_offset,
#                         "raw_nbytes": raw_nbytes,
#                     }
#                     w.writerow(row)
#                     index_rows.append(row)
#
#                     if rec.frame_id % 500 == 0:
#                         fcsv.flush()
#
#     finally:
#         writer.close()
#
#     # integrity + budget stats
#     integrity = _compute_integrity(index_rows)
#
#     over_budget_stats = {
#         "frame_budget_ms": FRAME_BUDGET_MS,
#         "over_budget_detected": len(over_budget_ns) > 0,
#         "over_budget_frame_count": len(over_budget_ns),
#         "over_budget_fraction": (len(over_budget_ns) / len(loop_dt_ns)) if loop_dt_ns else 0.0,
#         "max_over_budget_ms": (max(over_budget_ns) / 1e6) if over_budget_ns else 0.0,
#         "mean_over_budget_ms": ((sum(over_budget_ns) / len(over_budget_ns)) / 1e6) if over_budget_ns else 0.0,
#         "note": "This measures host loop interval between delivered frames (includes waiting + software).",
#     }
#
#     dt_percentiles = _dt_percentiles_ms(loop_dt_ns, ps=(50.0, 95.0, 99.0))
#     device_integrity = _device_integrity_stats(index_rows)
#
#     chunk_timestamp_logged = False
#     # if device_chunk_timestamp is not None:
#     #     chunk_timestamp_logged = True
#
#     if stream_cfg.require_no_drops:
#         if integrity.drop_detected:
#             raise RuntimeError(f"Host-id continuity drop detected: dropped_frames={integrity.dropped_frames}")
#         if device_integrity["block_id"]["checked"] and device_integrity["block_id"]["drop_detected"]:
#             raise RuntimeError(
#                 f"Device BlockID drop detected: dropped_frames={device_integrity['block_id']['dropped_frames']}"
#             )
#         if device_integrity["chunk_frame_counter"]["checked"] and device_integrity["chunk_frame_counter"][
#             "drop_detected"]:
#             raise RuntimeError(
#                 f"Device ChunkFramecounter drop detected: dropped_frames={device_integrity['chunk_frame_counter']['dropped_frames']}"
#             )
#
#     end_utc = utc_now_rfc3339_micro()
#
#     run_start_sha = _sha256_file(staging_run_start_path) if staging_run_start_path.exists() else None
#     index_sha = _sha256_file(staging_index_path) if staging_index_path.exists() else None
#     raw_sha = _sha256_file(staging_raw_path) if staging_raw_path.exists() else None
#
#     manifest_obj = {
#         "schema_version": "1",
#         "run_id": run_id,
#         "time": {
#             "start_time_utc": start_utc,
#             "end_time_utc": end_utc,
#             "host_timebase": "perf_counter_ns",  # standard: OpenTelemetry timing notion (adapted)
#             "device_timestamp": "pylon_raw",  # standard: GenICam/Pylon timestamp (raw)
#         },
#         "provenance": {
#             "activity": {"type": "acquisition"},  # standard: W3C PROV prov:type (adapted)
#             "used_configs": {
#                 "stream_policy": {"path": str(active.stream_config), "sha256": stream_cfg_sha},
#                 "camera_config": {"path": str(active.camera_config), "sha256": cam_cfg_sha},
#             },
#         },
#         "outputs": {
#             "run_start_yaml": {"path": run_start_rel, "sha256": run_start_sha},
#             "index_csv": {"path": index_csv_rel, "sha256": index_sha},
#             "raw_chunks": {
#                 "path": raw_spec.rel_raw_path,
#                 "sha256": raw_sha,
#                 "note": "raw frames are stored sequentially (staging); PNG export happens during commit.",
#             },
#             "png_frames": {
#                 "dir": raw_spec.rel_png_dir,
#                 "exported_during_commit": True,
#             },
#         },
#         "integrity": {
#             "frames_written": integrity.frames_written,
#             "first_frame_id": integrity.first_frame_id,
#             "last_frame_id": integrity.last_frame_id,
#             "dropped_frames": integrity.dropped_frames,
#             "drop_detected": integrity.drop_detected,
#             "mean_dt_host_ms": integrity.mean_dt_host_ms,
#             "max_dt_host_ms": integrity.max_dt_host_ms,
#             "min_dt_host_ms": integrity.min_dt_host_ms,
#         },
#         "timing_budget": {
#             "target_fps": 250,
#             "frame_budget_ms": FRAME_BUDGET_MS,
#             "host_clock": "perf_counter_ns",
#             "dt_host_percentiles_ms": dt_percentiles,  # p50/p95/p99 in ms
#             "over_budget": over_budget_stats,
#         },
#         "device_integrity": {
#             **device_integrity,
#             # explicit flag whether ChunkTimestamp was logged per-frame in index.csv
#             "chunk_timestamp_logged": bool(chunk_timestamp_logged),
#         },
#     }
#
#     _atomic_write_yaml(staging_manifest_path, manifest_obj)
#
#     # Commit
#     final_run_root = staging_run_root
#     if commit_enabled:
#         assert final_data_root is not None
#         final_run_root = _commit_run_to_final_root(
#             staging_run_root=staging_run_root,
#             final_data_root=final_data_root,
#             run_id=run_id,
#             mode=commit_mode,
#         )
#
#         # PNG export on FINAL (network) directly
#         final_raw_path = final_run_root / raw_spec.rel_raw_path
#         final_png_dir = final_run_root / raw_spec.rel_png_dir
#
#         try:
#             export_stats = _export_pngs_from_raw_chunk(
#                 raw_path=final_raw_path,
#                 index_rows=index_rows,
#                 dst_png_dir=final_png_dir,
#                 compression=int(args.png_compression),
#             )
#         except Exception as e:
#             export_stats = {"export_failed": True, "error": str(e)}
#
#         # Update manifest on FINAL to include export stats
#         final_manifest_path = final_run_root / manifest_rel
#         final_manifest = yaml.safe_load(final_manifest_path.read_text(encoding="utf-8")) or {}
#         final_manifest.setdefault("outputs", {}).setdefault("png_frames", {}).update(export_stats)
#         _atomic_write_yaml(final_manifest_path, final_manifest)
#
#         # Convenience pointer
#         active_run_ptr = repo_root / "data" / "ACTIVE_RUN.txt"
#         active_run_ptr.parent.mkdir(parents=True, exist_ok=True)
#         active_run_ptr.write_text(run_id + "\n", encoding="utf-8")
#
#     print(f"[OK] run_id={run_id}")
#     print(f"[STAGING] {staging_run_root}")
#     if commit_enabled:
#         print(f"[FINAL] {final_run_root}")
#     print(f"[FRAMES] written={integrity.frames_written} dropped={integrity.dropped_frames}")
#     print(f"[BUDGET] over_budget_detected={over_budget_stats['over_budget_detected']} "
#           f"mean_over_ms={over_budget_stats['mean_over_budget_ms']:.3f} "
#           f"max_over_ms={over_budget_stats['max_over_budget_ms']:.3f}")
#
#
# if __name__ == "__main__":
#     main()
