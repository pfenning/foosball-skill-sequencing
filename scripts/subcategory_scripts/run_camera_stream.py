from pathlib import Path
import threading
import time
import argparse
import cv2
import json
import shutil
from datetime import datetime
import yaml

from foosball_skill_sequencing.common.config_loader import select_domain_config
from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber
from foosball_skill_sequencing.camera_1.factory import build_device
# from foosball_skill_sequencing.common.paths import artifacts_calibration_dir
from foosball_skill_sequencing.calibration_2.registry import read_active_calibration_pointer



def _stop_on_enter(grabber: FrameGrabber) -> None:
    input("Press 'q' to stop acquisition...\n")
    grabber.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--camera-config",
        default=None,
        help="Override filename inside configs/camera/, e.g. basler_fast.yaml",
    )
    ap.add_argument(
        "--raw",
        action="store_true",
        help="Show raw (uncalibrated) frames. Default is calibrated output if an active calibration exists.",
    )
    ap.add_argument(
        "--record",
        action="store_true",
        help="Record a run folder with manifest, calibration snapshot and per-frame metadata.",
    )
    ap.add_argument(
        "--out-root",
        default="artifacts/runs",
        help="Root folder for recorded runs (default: artifacts/runs).",
    )
    ap.add_argument(
        "--save-images",
        action="store_true",
        help="If set, also save frames as PNGs under images/ (can be large).",
    )
    ap.add_argument(
        "--save-every-n",
        type=int,
        default=1,
        help="Save every Nth frame when --save-images is enabled (default: 1).",
    )

    args = ap.parse_args()

    configs_root = Path("configs")

    # --- Resolve network run paths from configs/paths_local.yaml ---
    paths_local_file = configs_root / "paths_local.yaml"
    with paths_local_file.open("r", encoding="utf-8") as f:
        paths_local = yaml.safe_load(f)

    repo_img = paths_local["local_repo_image"]
    data_root = Path(repo_img["data_root"])
    raw_root = data_root / repo_img.get("raw_subdir", "raw")

    runs_root = raw_root / "runs"

    selection = select_domain_config(
        configs_root,
        "camera",
        override_filename=args.camera_config,
        strict_active=True,
    )

    print(f"[CONFIG] camera source   : {selection.source}")
    print(f"[CONFIG] camera active   : {selection.active_file}")
    print(f"[CONFIG] camera resolved : {selection.resolved_file}")

    camera_cfg = load_camera_config(selection.resolved_file)

    # Device bauen (kalibriert default, raw über --raw)
    dev = build_device(camera_cfg, calibrated=not args.raw)

    # --- Recording setup (FDM run folder) ---
    run_root = None
    run_artifacts_dir = None
    run_imgs_dir = None

    if args.record:
        run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_root = runs_root / run_id

        run_artifacts_dir = run_root / "artifacts"
        run_artifacts_dir.mkdir(parents=True, exist_ok=False)

        run_imgs_dir = run_root / "imgs"
        if args.save_images:
            run_imgs_dir.mkdir(parents=True, exist_ok=True)

        print(f"[RECORD] run_root      = {run_root}")
        print(f"[RECORD] artifacts_dir = {run_artifacts_dir}")
        if args.save_images:
            print(f"[RECORD] imgs_dir     = {run_imgs_dir}")

        # 1) Kamera-Config als Kopie sichern
        camera_cfg_copy = run_artifacts_dir / "camera_config_resolved.yaml"
        shutil.copy2(selection.resolved_file, camera_cfg_copy)

        # 2) Calibration snapshot (wenn aktiv vorhanden)
        calib_info = {"active_pointer": None, "snapshot_copied": False, "calib_dir": None}
        try:
            ptr = read_active_calibration_pointer()
            calib_id = getattr(ptr, "calib_id", None)
            calib_info["active_pointer"] = {"calib_id": calib_id}

            if not calib_id:
                raise RuntimeError("Active calibration pointer has no calib_id")

            calib_dir = Path("artifacts") / "calibrations" / calib_id  # Repo: artifacts/calibrations/<calib_id>
            calib_info["calib_dir"] = str(calib_dir)

            snapshot_dir = run_artifacts_dir / "calibration_snapshot"
            shutil.copytree(calib_dir, snapshot_dir)
            calib_info["snapshot_copied"] = True
        except Exception as e:
            calib_info["error"] = repr(e)

        # 3) Manifest schreiben
        manifest = {
            "run_id": run_id,
            "created_local": datetime.now().isoformat(timespec="seconds"),
            "mode": {"raw": bool(args.raw), "calibrated_default": not bool(args.raw)},
            "paths": {
                "run_root": str(run_root),
                "artifacts_dir": str(run_artifacts_dir),
                "imgs_dir": str(run_imgs_dir) if args.save_images else None,
            },
            "camera_config": {
                "source": selection.source,
                "active_file": str(selection.active_file) if selection.active_file else None,
                "resolved_file": str(selection.resolved_file),
                "copied_to": str(camera_cfg_copy),
            },
            "calibration": calib_info,
        }

        (run_artifacts_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

        # 4) frames.csv Header
        frames_csv = run_artifacts_dir / "frames.csv"
        frames_csv.write_text("wall_time_iso,frame_id,calib_applied,calib_id\n", encoding="utf-8")

        # # 5) Optional: Images
        # if args.save_images:
        #     out_path = run_imgs_dir / f"frame_{frame.frame_id:06d}.png"
        #     cv2.imwrite(str(out_path), img)
        #
        # print(f"[RECORD] run_dir = {run_dir}")

    try:
        with FrameGrabber(
            dev,
            buffer_count=camera_cfg.buffer_count,
            drop_policy=camera_cfg.drop_policy,
        ) as grabber:
            threading.Thread(target=_stop_on_enter, args=(grabber,), daemon=True).start()

            last_print = time.time()
            frames_iter = grabber.frames(timeout_s=2.0)

            win = "Basler Preview (Mono8)"
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 1200, 800)
            cv2.moveWindow(win, 50, 50)
            cv2.waitKey(1)

            while grabber.is_running():
                try:
                    frame = next(frames_iter)
                except TimeoutError as e:
                    print(f"[TIMEOUT] {e} | stats={grabber.stats.snapshot()}")
                    continue
                except RuntimeError as e:
                    print(f"[RUNTIME ERROR] {e}")
                    break

                img = frame.image

                # overlay minimal info
                cv2.putText(img, f"id={frame.frame_id}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
                cal = (frame.camera_meta or {}).get("calibration", {})
                if isinstance(cal, dict) and cal.get("applied", False):
                    cv2.putText(img, f"calib={cal.get('calib_id','?')}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)
                else:
                    cv2.putText(img, "calib=OFF/NA", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2)

                # --- recording per-frame metadata ---
                if frames_csv is not None:
                    wall_time = datetime.now().isoformat(timespec="milliseconds")
                    cal = (frame.camera_meta or {}).get("calibration", {})
                    calib_applied = int(bool(isinstance(cal, dict) and cal.get("applied", False)))
                    calib_id = cal.get("calib_id", "") if isinstance(cal, dict) else ""

                    with frames_csv.open("a", encoding="utf-8") as f:
                        f.write(f"{wall_time},{frame.frame_id},{calib_applied},{calib_id}\n")

                    # optional: save images
                    if args.save_images and run_imgs_dir is not None:
                        if (frame.frame_id % max(1, args.save_every_n)) == 0:
                            out_path = run_imgs_dir / f"frame_{frame.frame_id:06d}.png"
                            cv2.imwrite(str(out_path), img)

                cv2.imshow(win, img)

                # 'q' to quit
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    grabber.stop()
                    break

                # periodic stats
                if time.time() - last_print > 2.0:
                    print("[STATS]", grabber.stats.snapshot())
                    last_print = time.time()

    except KeyboardInterrupt:
        print("KeyboardInterrupt -> stopping.")
    except RuntimeError as e:
        print(f"[RUNTIME ERROR] {e}")
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

# Nur Metadate + Calibration snapshot + Manifest
#     python scripts/subcategory_scripts/run_camera_stream.py --record
# Zusätzliche Frames speicher (ACHTUNG DATENMENGE)
#     python scripts/subcategory_scripts/run_camera_stream.py --record --save-images --save-every-n 5
# Raw aufnehmen (inkl. Manifest/Provenance)
#     python scripts/subcategory_scripts/run_camera_stream.py --record --raw

# SPEICHERORT ÄNDERN:
#     --out - root < PFAD >
# =>  python run_camera_stream.py --record --out-root artifacts/debug_runs
