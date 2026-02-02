"""
Default-Annahme: --input-calibrated ist True (kalibrierte Frames).

Optionaler Modus: --input-calibrated False (raw) → preprocessing.py remappt mit combined_map
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from foosball_skill_sequencing.common.config_loader import select_domain_config
from foosball_skill_sequencing.calibration_2.registry import resolve_active_calibration_dir

from foosball_skill_sequencing.camera_1.camera_config import load_camera_config
from foosball_skill_sequencing.camera_1.frame_grabber import FrameGrabber

# Prefer factory if your calibrated_device is implemented; otherwise fallback to BaslerDevice.
from foosball_skill_sequencing.camera_1.basler_device import BaslerDevice

from foosball_skill_sequencing.computer_vision_3 import CVEngine, CVFrameInput
from foosball_skill_sequencing.computer_vision_3.cv_config import load_cv_config_from_yaml
from foosball_skill_sequencing.computer_vision_3.io import cv_artifacts_dir_for_run, write_run_provenance


def _utc_timestamp_id(prefix: str = "cv") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{prefix}_{ts}"


def _resolve_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run computer vision (live) on the camera stream.")

    ap.add_argument(
        "--camera-config",
        default=None,
        help="Override filename inside configs/camera/ (e.g., basler_default.yaml). If omitted, configs/camera/active.yaml is used.",
    )
    ap.add_argument(
        "--cv-config",
        default=None,
        help="Override filename inside configs/cv/ (e.g., rods_and_markers.yaml). If omitted, configs/cv/active.yaml is used.",
    )

    # Default rule: input frames are already calibrated
    ap.add_argument(
        "--input-calibrated",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Assume input frames are already calibrated (default: True). Use --no-input-calibrated for raw frames.",
    )

    ap.add_argument(
        "--run-dir",
        type=str,
        required=True,
        help="Run directory where artifacts/cv/<cv_run_id>/ will be created (next to raw data).",
    )
    ap.add_argument("--cv-run-id", default=None, help="Optional explicit CV run id. Default: utc timestamp.")
    ap.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (debug).")
    ap.add_argument("--buffer", type=int, default=10, help="FrameGrabber queue size (default: 10).")
    ap.add_argument("--timeout-s", type=float, default=1.0, help="Consumer timeout waiting for frames (default: 1.0).")
    ap.add_argument("--write-jsonl", action="store_true", help="Write per-frame results as JSONL into artifacts.")
    ap.add_argument("--quiet", action="store_true", help="Reduce stdout logging.")

    args = ap.parse_args()

    repo_root = _resolve_repo_root()
    configs_root = repo_root / "configs"
    run_dir = Path(args.run_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- load configs ----
    cam_sel = select_domain_config(configs_root, "camera", override_filename=args.camera_config, strict_active=True)
    camera_cfg = load_camera_config(cam_sel.resolved_file)

    cv_sel = select_domain_config(configs_root, "cv", override_filename=args.cv_config, strict_active=True)
    cv_cfg = load_cv_config_from_yaml(cv_sel.resolved_file)

    # CLI override (single source of truth)
    cv_cfg = cv_cfg.model_copy(
        update={
            "input": cv_cfg.input.model_copy(
                update={
                    "input_is_calibrated": bool(args.input_calibrated),
                }
            )
        }
    )

    # ---- resolve calibration assets only if needed ----
    combined_map = None
    calib_id = None
    if not args.input_calibrated:
        calib_dir = resolve_active_calibration_dir()
        if calib_dir is None:
            print("[ERROR] --no-input-calibrated requires an active calibration, but none is set.", file=sys.stderr)
            return 3
        calib_id = calib_dir.name
        combined_map_path = calib_dir / "arrays" / "combined_map.npy"
        if not combined_map_path.exists():
            print(f"[ERROR] combined_map.npy not found: {combined_map_path}", file=sys.stderr)
            return 3
        import numpy as np
        combined_map = np.load(combined_map_path, allow_pickle=False)

    engine = CVEngine.build(cv_cfg, combined_map=combined_map)

    cv_run_id = args.cv_run_id or _utc_timestamp_id("cv_live")
    artifacts_dir = cv_artifacts_dir_for_run(run_dir, cv_run_id)

    write_run_provenance(
        artifacts_dir,
        cv_config_resolved_path=cv_sel.resolved_file,
        cv_config_dict=cv_cfg.model_dump(mode="json"),
        calib_id=calib_id or "input_already_calibrated",
    )

    jsonl_f = None
    if args.write_jsonl:
        jsonl_f = (artifacts_dir / "cv_results.jsonl").open("w", encoding="utf-8")

    if not args.quiet:
        print(f"[INFO] run_dir: {run_dir}")
        print(f"[INFO] artifacts: {artifacts_dir}")
        print(f"[INFO] input_calibrated={args.input_calibrated}")
        print(f"[INFO] camera_cfg={cam_sel.resolved_file.name} cv_cfg={cv_sel.resolved_file.name}")

    # ---- live loop ----
    dev = BaslerDevice(camera_cfg)  # works even if camera_1.factory is not fully implemented
    max_frames = args.max_frames

    n = 0
    n_ok = 0
    n_err = 0
    t0 = time.perf_counter()

    try:
        with FrameGrabber(dev, buffer_count=int(args.buffer), drop_policy="drop_oldest") as grabber:
            for frame in grabber.frames(timeout_s=float(args.timeout_s)):
                res = engine.process_frame(
                    CVFrameInput(
                        frame=frame.image,
                        timestamp_s=float(frame.ts_host_s) if frame.ts_host_s is not None else None,
                        frame_index=n,
                        meta={"ts_device_ns": frame.ts_device_ns, "frame_id": frame.frame_id},
                    )
                )

                if res.status.value == "ok":
                    n_ok += 1
                else:
                    n_err += 1

                if jsonl_f is not None:
                    payload = {
                        "frame_index": n,
                        "status": res.status.value,
                        "ts_host_s": frame.ts_host_s,
                        "ts_device_ns": frame.ts_device_ns,
                        "frame_id": frame.frame_id,
                        "preprocess_meta": res.preprocess_meta,
                        "rods": [asdict(r) for r in res.rods],
                        "error": res.error,
                    }
                    jsonl_f.write(json.dumps(payload, ensure_ascii=False) + "\n")

                n += 1
                if max_frames is not None and n >= int(max_frames):
                    break

    finally:
        if jsonl_f is not None:
            jsonl_f.close()

    dt = time.perf_counter() - t0
    summary = {
        "cv_run_id": cv_run_id,
        "n_frames": n,
        "n_ok": n_ok,
        "n_err": n_err,
        "elapsed_s": dt,
        "fps_effective": (n / dt) if dt > 0 else None,
        "input_calibrated": bool(args.input_calibrated),
        "calib_id": calib_id,
        "camera_config_file": str(cam_sel.resolved_file),
        "cv_config_file": str(cv_sel.resolved_file),
    }
    (artifacts_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    if not args.quiet:
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# Live: minimal, artifacts neben raw
#     python scripts/subcategory_scripts/run_cv_live.py.py
#         --run-dir "PATH/TO/RUN"
#         --max-frames 200
#         --write-jsonl


# Live: falls Kamera aktuell raw liefert (remap aktivieren)
#     python scripts/subcategory_scripts/run_cv_live.py.py
#         --run-dir "PATH/TO/RUN"
#         --no-imput-calibrated
#         --max-frames 200
#         --write-jsonl