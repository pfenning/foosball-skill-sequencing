"""Main orchestrator: Block 1-4 wired together

Goal
----
- Keep the legacy handover as-is, but expose a clean structure for your thesis.
- Only 4 extracted modules + this main.

Execution modes
---------------
1) Offline: read images from folder
   python main.py --legacy-dir <path_to_legacy> --calib <calib.json> --offline <img_folder> --out <out_dir>
2) Live (Basler pypylon):
   python main.py --legacy-dir <path_to_legacy> --calib <calib.json> --out <out_dir>
   Stop with Enter.

Notes
-----
- The state estimation reuses legacy CV_statedetection.CV_stange(...) via adapter.
- mapping.py is separately executable; here we only call ImageMapper.apply().
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any

import numpy as np

from legacy_blocks.mapping import ImageMapper
from legacy_blocks.acquisition import iter_frames_offline, PylonCameraSource
from legacy_blocks.state_estimation import LegacyStateEstimator
from legacy_blocks.output_logging import MeasurementStore


def _load_overrides(path: str | None) -> Dict[str, Any]:
    if not path:
        return {}
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def run(
    legacy_dir: str | Path,
    calib_json: str | Path,
    out_dir: str | Path,
    offline_folder: str | None = None,
    overrides_json: str | None = None,
    max_frames: int | None = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Block 1
    mapper = ImageMapper.from_json(calib_json)

    # Block 3 (legacy adapter)
    estimator = LegacyStateEstimator(legacy_dir=legacy_dir)
    estimator.load()
    overrides = _load_overrides(overrides_json)
    if overrides:
        estimator.configure(overrides)

    # Block 4
    store = MeasurementStore()

    # Block 2
    if offline_folder:
        frame_iter = iter_frames_offline(offline_folder)
    else:
        frame_iter = PylonCameraSource().iter_frames()

    frame_count = 0
    t0 = time.perf_counter()

    for frame in frame_iter:
        mapped = mapper.apply(frame.img)
        measurements = estimator.estimate_frame(mapped, frame.timestamp)
        store.add_frame(measurements)

        frame_count += 1
        if max_frames is not None and frame_count >= max_frames:
            break

    dt = time.perf_counter() - t0

    csv_dir = out_dir / "csv"
    written = store.save_csv_per_rod(csv_dir)

    meta = {
        "frames": frame_count,
        "duration_s": dt,
        "fps_effective": (frame_count / dt) if dt > 0 else None,
        "csv_files": {k: str(v) for k, v in written.items()},
    }
    with (out_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Run extracted 4-block pipeline using legacy state estimation")
    ap.add_argument("--legacy-dir", required=True, help="Folder that contains CV_statedetection.py (+ deps)")
    ap.add_argument("--calib", required=True, help="Calibration JSON for mapping (mtx/dist/H)")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--offline", default=None, help="Offline folder with images (if omitted: live pypylon)")
    ap.add_argument(
        "--overrides",
        default=None,
        help="Optional JSON with legacy global overrides, e.g. {\"stangen_namen_arr\": [...], \"x_lines\": [...]}",
    )
    ap.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (debug)")
    args = ap.parse_args()

    run(
        legacy_dir=args.legacy_dir,
        calib_json=args.calib,
        out_dir=args.out,
        offline_folder=args.offline,
        overrides_json=args.overrides,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    _cli()