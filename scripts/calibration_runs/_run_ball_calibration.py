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

from src.foosball_skill_sequencing.calibration.ball_range_calib.calibrator import (  # noqa: E402
    run_ball_range_calibration,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--artifacts-root",
        type=str,
        default="artifacts",
    )
    ap.add_argument(
        "--config",
        type=str,
        default="configs/calibration/calib_ball_config.yaml",
    )
    ap.add_argument(
        "--source-dir",
        type=str,
        default="data/calibration_base_DO-NOT-DELETE/ball_range_calibration_2026_02_12",
    )
    ap.add_argument(
        "--camera-calib-id",
        type=str,
        default=None,
        help="Optional explizite Kamera-Kalibrierung. Sonst aktiver Pointer.",
    )
    ap.add_argument(
        "--output-calib-id",
        type=str,
        default=None,
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )
    ap.add_argument(
        "--make-active",
        action="store_true",
    )
    args = ap.parse_args()

    result = run_ball_range_calibration(
        repo_root=REPO_ROOT,
        artifacts_root=(REPO_ROOT / args.artifacts_root).resolve(),
        config_path=(REPO_ROOT / args.config).resolve(),
        source_dir=(REPO_ROOT / args.source_dir).resolve(),
        camera_calib_id=args.camera_calib_id,
        output_calib_id=args.output_calib_id,
        device=args.device,
        make_active=args.make_active,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())