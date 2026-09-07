"""
Der Ablauf sollte exakt so sein:
    Config laden
        configs/camera/active.yaml
        configs/calibration/active.yaml (enthält z. B. “manual homography mode”)
    Kamera öffnen (Camera_1)
    Ein Frame aufnehmen → base_raw.png speichern
    Interaktiv:
        H bestimmen (4 Punkte klicken) → Preview (warped) anzeigen (wie Legacy show_img)
        x_lines bestimmen (n Linien klicken) → Preview anzeigen
    Maps berechnen
        map1/map2 (Undistort)
        combined_map (Undistort + Homographie)
    Base-Image kalibrieren
        base_calibrated.png = remap(base_raw, combined_map, …)
    Alles als Calibration-Artifact speichern (Ordner calib_<timestamp>)
    Registry aktualisieren
        ACTIVE auf diese calib_id setzen
    Exit-Code 0, und log: Pfade/IDs ausgeben

HOW-TO:
    python .\scripts\run_calibration.py --make-active
"""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

from src.foosball_skill_sequencing.common._old_legacy_config import load_legacy_config
from src.foosball_skill_sequencing.calibration.camera_cv_calibration.legacy_bridge_calib import load_legacy_calib_modules



REPO_ROOT = Path(__file__).resolve().parents[2]
# legacy_cfg = load_legacy_config(Path("configs"))
legacy_cfg = load_legacy_config(REPO_ROOT / "configs")

statedet, cvfuncs = load_legacy_calib_modules(
    cv_statedetection_path=legacy_cfg.legacy.cv_statedetection_py,
    cv_functions_path=legacy_cfg.legacy.cv_functions_py,
)



def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]

def _utc_timestamp_id(prefix: str = "calib") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{prefix}_{ts}_homography_manual_legacy"





def main(): # -> int:
    ap = argparse.ArgumentParser(description="Compute calibration artifacts using config-driven legacy interactive workflow.")
    ap.add_argument("--calib-id", type=str, default=None)
    ap.add_argument("--make-active", action="store_true")
    ap.add_argument("--notes", type=str, default=None, help="Optional override notes for metadata (otherwise from config).")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    try:
        from src.foosball_skill_sequencing.common._old_config_loader import select_domain_config

        # from src.foosball_skill_sequencing.acquisition.camera_config import load_camera_config
        from src.foosball_skill_sequencing.acquisition.basler_camera_setup.basler_device import BaslerDevice
        from src.foosball_skill_sequencing.acquisition.acquisition_config_loader import resolve_active_acquisition

        from src.foosball_skill_sequencing.calibration.camera_cv_calibration.calib_config import resolve_calibration_config
        from src.foosball_skill_sequencing.calibration.camera_cv_calibration.calibrator import run_calibration_producer

    except Exception as e:
        print("[ERROR] Import failed. Ensure your package is installed / PYTHONPATH correct.", file=sys.stderr)
        print(f"        {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    repo_root = _resolve_repo_root()
    calib_id = args.calib_id or _utc_timestamp_id()

    # --- Resolve configs (calibration + acquisition) ---
    calib_cfg = resolve_calibration_config(repo_root)
    acq = resolve_active_acquisition(repo_root)
    # Notes precedence: CLI override > config notes
    notes = args.notes if args.notes is not None else calib_cfg.notes

    dev = BaslerDevice(acq.basler_cfg)
    dev.open()
    try:
        dev.start_grabbing()
        frames_iter = dev.iter_frames()
        base_img, ts_cam_ns = next(frames_iter)
    finally:
        try:
            dev.stop_grabbing()
        except Exception:
            pass
        dev.close()

    camera_meta = {
        "ts_cam_ns": int(ts_cam_ns),
        "device_cfg_dump": acq.device_cfg_dump,
        "stream_cfg_dump": acq.stream_cfg_dump,
    }

    source_config_files = {
        "acquisition_active": str(acq.active_file),
        "acquisition_stream": str(acq.stream_file),
        "acquisition_camera": str(acq.camera_file),
        **calib_cfg.source_files,
    }

    out = run_calibration_producer(
        calib_id=calib_id,
        run_spec=calib_cfg.run_spec,
        base_frame_image=base_img,
        camera_meta=camera_meta,
        source_config_files=source_config_files,
        make_active=bool(args.make_active),
        notes=notes,
        legacy_import=calib_cfg.legacy_import,
        repo_root=repo_root,
    )

    if args.debug:
        print("loading legacy modules now")
        print("cvfuncs.__file__ =", cvfuncs.__file__)
        print("has pick_lines_cv2 =", hasattr(cvfuncs, "pick_lines_cv2"))
        print("statedet.__file__ =", statedet.__file__)

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())






# python scripts/run_camera_calibration.py \
#   --legacy-cv-statedetection src/foosball_skill_sequencing/calibration/legacy_leoni/CV_statedetection.py \
#   --legacy-cv-functions src/foosball_skill_sequencing/calibration/legacy_leoni/cv_functions.py \
#   --n-lines 5 \
#   --interpolation linear \
#   --make-active