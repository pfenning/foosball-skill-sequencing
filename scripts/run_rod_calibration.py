"""Rod-Range-/Nullwinkel-Kalibrierung.

Liest 10 Raw-Frames aus data/calibration_base/...:
  - rod_0_min.png .. rod_4_min.png
  - rod_0_max.png .. rod_4_max.png

Wendet die aktuell aktive Kamera-Kalibrierung (combined_map) an, detektiert
pro Rod die Translatorik (y_min/y_max in px) sowie den Nullwinkel (angle_zero_deg),
speichert alles als Artifact in artifacts/calibrations/<calib_rod_id>/...
und aktualisiert artifacts/registry/active_calibration_pointer.json um "rod_calib_id"
hinzuzufügen/zu aktualisieren, ohne "camera_calib_id" zu überschreiben.
"""

#TODO
# die mm Werte aus config laden!

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute rod translation range + angle zero calibration from 10 images.")
    ap.add_argument("--rod-calib-id", type=str, default=None)
    ap.add_argument(
        "--calibration-base-dir",
        type=str,
        default=str(REPO_ROOT / "data" / "calibration_base"),
        help="Directory containing rod_<idx>_min.png and rod_<idx>_max.png",
    )
    ap.add_argument("--make-active", action="store_true", help="Write rod_calib_id into the active pointer.")
    args = ap.parse_args()

    try:
        from foosball_skill_sequencing.calibration.rod_range_calibration import run_rod_range_calibration
        from foosball_skill_sequencing.common.registry import write_active_calibration_pointer
    except Exception as e:
        print("[ERROR] Import failed. Ensure your package is installed / PYTHONPATH correct.", file=sys.stderr)
        print(f"        {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    prod = run_rod_range_calibration(
        repo_root=REPO_ROOT,
        calibration_base_dir=Path(args.calibration_base_dir),
        rod_calib_id=args.rod_calib_id,
        make_active=bool(args.make_active),
    )

    pointer_path = None
    if args.make_active:
        pointer_path = str(write_active_calibration_pointer(rod_calib_id=prod.rod_calib_id))

    out = prod.to_dict()
    out["active_pointer_path"] = pointer_path
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())