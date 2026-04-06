from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foosball_skill_sequencing.calibration.rod_range_calib.calibrator import (
    run_rod_range_calibration,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts-root", type=str, default="artifacts")
    ap.add_argument("--rod-config", type=str, default="configs/calibration/calib_rods_config.yaml")
    ap.add_argument("--cv-config", type=str, default="configs/computer_vision/cv_config.yaml")
    ap.add_argument(
        "--source-dir",
        type=str,
        required=True,
        default="data/calibration_base_DO-NOT-DELETE/rod_range_calibration_2026_02_12",
    )
    ap.add_argument("--camera-calib-id", type=str, default=None)
    ap.add_argument("--output-calib-id", type=str, default=None)
    ap.add_argument("--make-active", action="store_true")
    ap.add_argument(
        "--black-only",
        action="store_true",
        help="Kalibriert nur die schwarzen Stangen (rod-1 bis rod-4). Standard: alle 5 sichtbaren Stangen.",
    )
    args = ap.parse_args()

    result = run_rod_range_calibration(
        artifacts_root=(REPO_ROOT / args.artifacts_root).resolve(),
        rod_config_path=(REPO_ROOT / args.rod_config).resolve(),
        cv_config_path=(REPO_ROOT / args.cv_config).resolve(),
        source_dir=(REPO_ROOT / args.source_dir).resolve(),
        camera_calib_id=args.camera_calib_id,
        output_calib_id=args.output_calib_id,
        make_active=args.make_active,
        black_only=args.black_only,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())