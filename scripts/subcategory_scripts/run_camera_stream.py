# #
# # # Nur Metadate + Calibration snapshot + Manifest #######################################
# # #     python scripts/subcategory_scripts/run_camera_stream.py --record
# # ########################################################################################
# #
# # # Zusätzliche Frames speicher (ACHTUNG DATENMENGE)
# # #     python scripts/subcategory_scripts/run_camera_stream.py --record --save-images --save-every-n 5
# # # Raw aufnehmen (inkl. Manifest/Provenance)
# # #     python scripts/subcategory_scripts/run_camera_stream.py --record --raw
# #
# # # SPEICHERORT ÄNDERN:
# # #     --out - root < PFAD >
# # # =>  python run_camera_stream.py --record --out-root artifacts/debug_runs
#
# from pathlib import Path
# import time
# import argparse
# import cv2
# import json
# import shutil
# from datetime import datetime
# import yaml
#
# from foosball_skill_sequencing.common.config_loader import select_domain_config
# from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
# from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
# from foosball_skill_sequencing.camera_1.factory import build_device
# from foosball_skill_sequencing.calibration_2.registry import read_active_calibration_pointer
#
#
# def save_png_unicode_safe(path: Path, img) -> None:
#     """
#     UNC/Unicode-safe writing: OpenCV encodes, Python writes bytes.
#     """
#     path.parent.mkdir(parents=True, exist_ok=True)
#     ok, buf = cv2.imencode(".png", img)
#     if not ok:
#         raise RuntimeError("cv2.imencode failed for PNG")
#     path.write_bytes(buf.tobytes())
#
#
# def main() -> None:
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--camera-config",
#         default=None,
#         help="Override filename inside configs/camera/, e.g. basler_fast.yaml",
#     )
#     ap.add_argument(
#         "--raw",
#         action="store_true",
#         help="Show raw (uncalibrated) frames. Default is calibrated output if an active calibration exists.",
#     )
#     ap.add_argument(
#         "--record",
#         action="store_true",
#         help="Record a run folder with manifest, calibration snapshot and per-frame metadata.",
#     )
#     ap.add_argument(
#         "--save-every-n",
#         type=int,
#         default=1,
#         help="Save every Nth frame (default: 1).",
#     )
#     ap.add_argument(
#         "--no-frames-abort-s",
#         type=float,
#         default=10.0,
#         help="Abort after N seconds without any frames (default: 10s).",
#     )
#     args = ap.parse_args()
#
#     configs_root = Path("configs")
#
#     # --- Resolve network run paths from configs/paths_local.yaml ---
#     paths_local_file = configs_root / "paths_local.yaml"
#     with paths_local_file.open("r", encoding="utf-8") as f:
#         paths_local = yaml.safe_load(f)
#
#     repo_img = paths_local["local_repo_image"]
#     data_root = Path(repo_img["data_root"])
#     raw_root = data_root / repo_img.get("raw_subdir", "raw")
#     runs_root = raw_root / "runs"
#
#     selection = select_domain_config(
#         configs_root,
#         "camera",
#         override_filename=args.camera_config,
#         strict_active=True,
#     )
#
#     print(f"[CONFIG] camera source   : {selection.source}")
#     print(f"[CONFIG] camera active   : {selection.active_file}")
#     print(f"[CONFIG] camera resolved : {selection.resolved_file}")
#
#     camera_cfg = load_camera_config(selection.resolved_file)
#
#     # Device bauen (kalibriert default, raw über --raw)
#     dev = build_device(camera_cfg, calibrated=not args.raw)
#
#     # --- Recording setup (FDM run folder) ---
#     run_root = None
#     run_artifacts_dir = None
#     run_imgs_dir = None
#     frames_csv = None
#
#     if args.record:
#         run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#         run_root = runs_root / run_id
#
#         run_artifacts_dir = run_root / "artifacts"
#         run_artifacts_dir.mkdir(parents=True, exist_ok=False)
#
#         run_imgs_dir = run_root / "imgs"
#         run_imgs_dir.mkdir(parents=True, exist_ok=True)
#
#         print(f"[RECORD] run_root      = {run_root}")
#         print(f"[RECORD] artifacts_dir = {run_artifacts_dir}")
#         print(f"[RECORD] imgs_dir      = {run_imgs_dir}")
#
#         # 1) Kamera-Config als Kopie sichern
#         camera_cfg_copy = run_artifacts_dir / "camera_config_resolved.yaml"
#         shutil.copy2(selection.resolved_file, camera_cfg_copy)
#
#         # 2) Calibration snapshot (wenn aktiv vorhanden)
#         calib_info = {"active_pointer": None, "snapshot_copied": False, "calib_dir": None}
#         try:
#             ptr = read_active_calibration_pointer()
#             calib_id = ptr.get("calib_id") if isinstance(ptr, dict) else getattr(ptr, "calib_id", None)
#             calib_info["active_pointer"] = {"calib_id": calib_id}
#
#             if not calib_id:
#                 raise RuntimeError("Active calibration pointer has no calib_id")
#
#             calib_dir = Path("artifacts") / "calibrations" / calib_id  # Repo: artifacts/calibrations/<calib_id>
#             calib_info["calib_dir"] = str(calib_dir)
#
#             snapshot_dir = run_artifacts_dir / "calibration_snapshot"
#             shutil.copytree(calib_dir, snapshot_dir)
#             calib_info["snapshot_copied"] = True
#         except Exception as e:
#             calib_info["error"] = repr(e)
#
#         # 3) Manifest schreiben
#         manifest = {
#             "run_id": run_id,
#             "created_local": datetime.now().isoformat(timespec="seconds"),
#             "mode": {"raw": bool(args.raw), "calibrated_default": not bool(args.raw)},
#             "paths": {
#                 "run_root": str(run_root),
#                 "artifacts_dir": str(run_artifacts_dir),
#                 "imgs_dir": str(run_imgs_dir),
#             },
#             "camera_config": {
#                 "source": selection.source,
#                 "active_file": str(selection.active_file) if selection.active_file else None,
#                 "resolved_file": str(selection.resolved_file),
#                 "copied_to": str(camera_cfg_copy),
#             },
#             "calibration": calib_info,
#         }
#
#         (run_artifacts_dir / "manifest.json").write_text(
#             json.dumps(manifest, indent=2),
#             encoding="utf-8",
#         )
#
#         # 4) frames.csv Header
#         frames_csv = run_artifacts_dir / "frames.csv"
#         frames_csv.write_text("wall_time_iso,frame_id,calib_applied,calib_id\n", encoding="utf-8")
#
#     # --- Acquire loop ---
#     try:
#         with FrameGrabber(
#             dev,
#             buffer_count=camera_cfg.buffer_count,
#             drop_policy=camera_cfg.drop_policy,
#         ) as grabber:
#             print("[DEBUG] entered FrameGrabber context")
#             print("[DEBUG] grabber.is_running() =", grabber.is_running())
#             print("[DEBUG] stats =", grabber.stats.snapshot())
#
#             if not grabber.is_running():
#                 print("[DEBUG] Grabber not running immediately after enter.")
#                 raise RuntimeError("FrameGrabber is not running. Device did not start grabbing.")
#
#             frames_iter = grabber.frames(timeout_s=2.0)
#
#             win = "Basler Preview (Mono8)"
#             cv2.namedWindow(win, cv2.WINDOW_NORMAL)
#             cv2.resizeWindow(win, 1200, 800)
#             cv2.moveWindow(win, 50, 50)
#             cv2.waitKey(1)
#
#             last_print = time.time()
#             first_frame_seen = False
#             t_no_frame_start = time.time()
#             timeout_count = 0
#
#             # if not grabber.is_running():
#             #     print("[DEBUG] Grabber not running immediately after enter.")
#             #     print("[DEBUG] stats =", grabber.stats.snapshot())
#             #     # Hard fail so we don't silently exit:
#             #     raise RuntimeError("FrameGrabber is not running. Device did not start grabbing.")
#
#             while True:
#                 if not grabber.is_running():
#                     print("[DEBUG] grabber stopped. stats=", grabber.stats.snapshot())
#                     break
#
#                 try:
#                     frame = next(frames_iter)
#                     if not first_frame_seen:
#                         first_frame_seen = True
#                         print("[FRAME] first frame:", frame.image.shape, frame.image.dtype)
#                 except TimeoutError as e:
#                     timeout_count += 1
#                     print(f"[TIMEOUT #{timeout_count}] {e} | stats={grabber.stats.snapshot()}")
#
#                     if not first_frame_seen and (time.time() - t_no_frame_start) > float(args.no_frames_abort_s):
#                         print(f"[ABORT] no frames for {args.no_frames_abort_s:.1f}s -> stopping")
#                         grabber.stop()
#                         break
#                     continue
#                 except RuntimeError as e:
#                     print(f"[RUNTIME ERROR] {e}")
#                     break
#                 except Exception as e:
#                     import traceback
#                     print("[UNEXPECTED ERROR]", repr(e))
#                     traceback.print_exc()
#                     break
#
#                 img = frame.image
#                 if img is None or (hasattr(img, "size") and img.size == 0):
#                     print("[WARN] empty frame received")
#                     continue
#
#                 # Optional: ensure uint8 contiguous for encoding
#                 if img.dtype != "uint8":
#                     img_to_save = img.astype("uint8", copy=False)
#                 else:
#                     img_to_save = img
#
#                 if not img_to_save.flags["C_CONTIGUOUS"]:
#                     img_to_save = img_to_save.copy()
#
#                 # Save images
#                 if args.record and run_imgs_dir is not None:
#                     if (frame.frame_id % max(1, args.save_every_n)) == 0:
#                         out_path = run_imgs_dir / f"frame_{frame.frame_id:06d}.png"
#                         try:
#                             save_png_unicode_safe(out_path, img_to_save)
#                         except Exception as e:
#                             print(f"[WRITE ERROR] {out_path} | {e!r}")
#
#                 # overlay minimal info (on displayed image)
#                 disp = img_to_save.copy()
#                 cv2.putText(disp, f"id={frame.frame_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
#                 cal = (frame.camera_meta or {}).get("calibration", {})
#                 if isinstance(cal, dict) and cal.get("applied", False):
#                     cv2.putText(disp, f"calib={cal.get('calib_id','?')}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
#                 else:
#                     cv2.putText(disp, "calib=OFF/NA", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
#
#                 # per-frame metadata
#                 if frames_csv is not None:
#                     wall_time = datetime.now().isoformat(timespec="milliseconds")
#                     cal = (frame.camera_meta or {}).get("calibration", {})
#                     calib_applied = int(bool(isinstance(cal, dict) and cal.get("applied", False)))
#                     calib_id = cal.get("calib_id", "") if isinstance(cal, dict) else ""
#                     with frames_csv.open("a", encoding="utf-8") as f:
#                         f.write(f"{wall_time},{frame.frame_id},{calib_applied},{calib_id}\n")
#
#                 cv2.imshow(win, disp)
#
#                 # 'q' to quit
#                 if (cv2.waitKey(1) & 0xFF) == ord("q"):
#                     grabber.stop()
#                     break
#
#                 # periodic stats
#                 if time.time() - last_print > 2.0:
#                     print("[STATS]", grabber.stats.snapshot())
#                     last_print = time.time()
#
#     except KeyboardInterrupt:
#         print("KeyboardInterrupt -> stopping.")
#     except RuntimeError as e:
#         print(f"[RUNTIME ERROR] {e}")
#     finally:
#         cv2.destroyAllWindows()
#
#
# if __name__ == "__main__":
#     main()

"""
run_camera_stream.py (angepasst, minimaler Overhead)

Ziele
-----
1) Reinen Kamera-Stream (raw oder kalibriert) laufen lassen, ohne Metadaten-I/O.
2) Wissenschaftlich sauberes Timing-Monitoring:
   - dt_host_ms: Interarrival-Zeit der beim Consumer ankommenden Frames (Host)
   - proc_ms: Processing-Zeit im Consumer (Host)
   - optional dt_dev_raw: Delta der device_timestamp_raw (Raw-Ticks, falls verfügbar)
   - GrabberStats: produced/delivered/dropped (Drop-Truth für die neue Architektur)
3) Display ist optional und standardmäßig AUS (weil UI jitter/overhead erzeugen kann).

Wichtig
-------
- Dieses Script schreibt standardmäßig NICHTS auf Disk (keine manifests, keine CSVs, keine PNGs).
- Für echte "4 ms @ 250 fps" Validierung ist proc_ms entscheidend:
  Wenn deine per-frame Operationen > 4 ms brauchen, ist 250 fps seriell nicht haltbar.
"""

from __future__ import annotations

import argparse
import threading
import time
from collections import deque
from pathlib import Path
from typing import Optional

import cv2

from foosball_skill_sequencing.common.config_loader import select_domain_config
from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
from foosball_skill_sequencing.camera_1.factory import build_device
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber


# ----------------------------
# Timing / Benchmark Utilities
# ----------------------------

class TimingStats:
    __slots__ = ("dt_host_ms", "proc_ms", "dt_dev_raw", "over_budget_dt", "over_budget_proc")

    def __init__(self, maxlen: int) -> None:
        self.dt_host_ms = deque(maxlen=maxlen)   # type: deque[float]
        self.proc_ms = deque(maxlen=maxlen)      # type: deque[float]
        self.dt_dev_raw = deque(maxlen=maxlen)   # type: deque[int]
        self.over_budget_dt = 0
        self.over_budget_proc = 0

    def add(
        self,
        *,
        dt_host_ms: Optional[float],
        proc_ms: float,
        dt_dev_raw: Optional[int],
        budget_ms: float,
    ) -> None:
        if dt_host_ms is not None:
            self.dt_host_ms.append(dt_host_ms)
            if dt_host_ms > budget_ms:
                self.over_budget_dt += 1

        self.proc_ms.append(proc_ms)
        if proc_ms > budget_ms:
            self.over_budget_proc += 1

        if dt_dev_raw is not None:
            self.dt_dev_raw.append(dt_dev_raw)


def _pct_over(n_over: int, n_total: int) -> float:
    return 0.0 if n_total <= 0 else (100.0 * n_over / n_total)


def _summarize_ms(xs: deque[float]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    n = len(s)

    def q(p: float) -> float:
        idx = int(round((n - 1) * p))
        return float(s[idx])

    mean = float(sum(s) / n)
    return {
        "n": n,
        "mean": mean,
        "p50": q(0.50),
        "p90": q(0.90),
        "p99": q(0.99),
        "max": float(s[-1]),
    }


def _summarize_int(xs: deque[int]) -> dict:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    n = len(s)

    def q(p: float) -> int:
        idx = int(round((n - 1) * p))
        return int(s[idx])

    mean = int(round(sum(s) / n))
    return {
        "n": n,
        "mean": mean,
        "p50": q(0.50),
        "p90": q(0.90),
        "p99": q(0.99),
        "max": int(s[-1]),
    }


# ----------------------------
# Stop handling (optional)
# ----------------------------

def _stop_on_enter(grabber: FrameGrabber) -> None:
    """
    Stoppt den Grabber, sobald ENTER gedrückt wird.
    Wenn stdin nicht verfügbar ist (z.B. manche IDE-Konstellationen), läuft es einfach weiter.
    """
    try:
        input("Press ENTER to stop streaming...\n")
    except EOFError:
        print("[INFO] No stdin available (EOF). Stop-on-enter disabled.")
        return
    grabber.stop()


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--camera-config",
        default=None,
        help="Override filename inside configs/camera/, e.g. basler_fast.yaml. If omitted, configs/camera/active.yaml is used.",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="Show raw (uncalibrated) frames. Default: calibrated output if active calibration exists.",
    )

    # Display: default OFF
    ap.add_argument(
        "--display",
        action="store_true",
        help="Enable OpenCV preview window (adds overhead). Default: off.",
    )
    ap.add_argument(
        "--display-every-n",
        type=int,
        default=10,
        help="Show only every Nth frame (default: 10).",
    )
    ap.add_argument(
        "--display-scale",
        type=float,
        default=1.0,
        help="Scale preview for display only (e.g. 0.5). Default: 1.0.",
    )

    # Benchmark: default OFF
    ap.add_argument(
        "--bench",
        action="store_true",
        help="Collect dt_host_ms/proc_ms + drop stats in RAM and print summary periodically.",
    )
    ap.add_argument(
        "--bench-window",
        type=int,
        default=2000,
        help="Number of samples kept for percentile summary (default: 2000).",
    )
    ap.add_argument(
        "--budget-ms",
        type=float,
        default=4.0,
        help="Realtime budget per frame in ms (default: 4.0).",
    )
    ap.add_argument(
        "--report-every-s",
        type=float,
        default=2.0,
        help="Print benchmark summary every N seconds (default: 2.0).",
    )

    # Run control
    ap.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="If >0, stop after this many seconds (default: 0 => run until stop).",
    )
    ap.add_argument(
        "--timeout-s",
        type=float,
        default=1.0,
        help="Consumer timeout for FrameGrabber.frames() (default: 1.0).",
    )
    ap.add_argument(
        "--stop-on-enter",
        action="store_true",
        help="Stop streaming when ENTER is pressed (if stdin available).",
    )

    # Safety: ensure no recording happens from this script
    ap.add_argument(
        "--no-record",
        action="store_true",
        help="Hard safety switch (this script never records anyway). Kept for clarity/consistency.",
    )

    args = ap.parse_args()

    # ----------------------------
    # Load configs (camera domain)
    # ----------------------------
    configs_root = Path("configs")
    selection = select_domain_config(
        configs_root=configs_root,
        domain="camera",
        override_filename=args.camera_config,
        strict_active=True,
    )
    camera_cfg = load_camera_config(selection.resolved_file)

    # ----------------------------
    # Build device + grabber
    # ----------------------------
    calibrated = not args.raw
    device = build_device(camera_cfg, calibrated=calibrated, calib_dir=None)

    grabber = FrameGrabber(
        device=device,
        buffer_count=int(camera_cfg.buffer_count),
        drop_policy=camera_cfg.drop_policy,
    )
    grabber.start()

    # Optional stop-on-enter thread
    if args.stop_on_enter:
        threading.Thread(target=_stop_on_enter, args=(grabber,), daemon=True).start()

    # Display window
    win = "camera_stream" if calibrated else "camera_stream_raw"
    if args.display:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    # Benchmark
    stats = TimingStats(maxlen=int(args.bench_window)) if args.bench else None

    # Loop state
    prev_ts_host_s: Optional[float] = None
    prev_dev_raw: Optional[int] = None
    frame_counter = 0

    t_start = time.perf_counter()
    t_last_report = t_start

    try:
        for frame in grabber.frames(timeout_s=float(args.timeout_s)):
            now = time.perf_counter()
            if args.duration_s and (now - t_start) >= float(args.duration_s):
                grabber.stop()
                break

            # ----------------------------
            # Consumer critical section:
            # keep minimal for fair timing
            # ----------------------------
            t0 = time.perf_counter()

            img = frame.image
            if img is None or getattr(img, "size", 0) == 0:
                continue

            # Place for future per-frame ops:
            # - calibration is already applied by CalibratedDevice when calibrated=True
            # - CV should be inserted here for measurement, but keep display/I/O separate

            t1 = time.perf_counter()
            proc_ms = (t1 - t0) * 1000.0

            # Host interarrival dt (what the consumer actually receives)
            dt_host_ms: Optional[float] = None
            if prev_ts_host_s is not None:
                dt_host_ms = (frame.ts_host_s - prev_ts_host_s) * 1000.0
            prev_ts_host_s = frame.ts_host_s

            # Device timestamp delta (raw ticks, if present)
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

            if stats is not None:
                stats.add(
                    dt_host_ms=dt_host_ms,
                    proc_ms=proc_ms,
                    dt_dev_raw=dt_dev_raw,
                    budget_ms=float(args.budget_ms),
                )

            # ----------------------------
            # Display (optional, decimated)
            # ----------------------------
            if args.display and (frame_counter % max(1, int(args.display_every_n)) == 0):
                disp = img
                if float(args.display_scale) != 1.0:
                    disp = cv2.resize(
                        disp,
                        dsize=None,
                        fx=float(args.display_scale),
                        fy=float(args.display_scale),
                        interpolation=cv2.INTER_NEAREST,
                    )

                cv2.imshow(win, disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    grabber.stop()
                    break

            frame_counter += 1

            # ----------------------------
            # Periodic report (no per-frame prints)
            # ----------------------------
            if stats is not None and (now - t_last_report) >= float(args.report_every_s):
                snap = grabber.stats.snapshot()

                dt_sum = _summarize_ms(stats.dt_host_ms)
                proc_sum = _summarize_ms(stats.proc_ms)
                dev_sum = _summarize_int(stats.dt_dev_raw)

                dt_over = _pct_over(stats.over_budget_dt, max(1, len(stats.dt_host_ms)))
                proc_over = _pct_over(stats.over_budget_proc, max(1, len(stats.proc_ms)))

                msg = (
                    "[BENCH] "
                    f"mode={'calibrated' if calibrated else 'raw'} | "
                    f"produced={snap['frames_produced']} delivered={snap['frames_delivered']} dropped={snap['frames_dropped']} | "
                    f"dt_host_ms(n={dt_sum.get('n',0)} mean={dt_sum.get('mean',0):.3f} p50={dt_sum.get('p50',0):.3f} "
                    f"p90={dt_sum.get('p90',0):.3f} p99={dt_sum.get('p99',0):.3f} max={dt_sum.get('max',0):.3f}) | "
                    f"proc_ms(n={proc_sum.get('n',0)} mean={proc_sum.get('mean',0):.3f} p50={proc_sum.get('p50',0):.3f} "
                    f"p90={proc_sum.get('p90',0):.3f} p99={proc_sum.get('p99',0):.3f} max={proc_sum.get('max',0):.3f}) | "
                    f"over_budget(dt={dt_over:.1f}% proc={proc_over:.1f}%)"
                )
                # Device timestamp summary is optional; only show if present
                if dev_sum.get("n", 0) > 0:
                    msg += (
                        f" | dt_dev_raw(n={dev_sum['n']} mean={dev_sum['mean']} p50={dev_sum['p50']} "
                        f"p90={dev_sum['p90']} p99={dev_sum['p99']} max={dev_sum['max']})"
                    )

                print(msg)
                t_last_report = now

    except KeyboardInterrupt:
        grabber.stop()
    finally:
        try:
            grabber.stop()
        except Exception:
            pass
        try:
            grabber.join(timeout_s=2.0)
        except Exception:
            pass
        try:
            if args.display:
                cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()
