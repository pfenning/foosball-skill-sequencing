"""
Ziel: Live-Loop lädt “aktive” Kalibrierung ohne Pfad-Hardcoding.
    set_active(calibration_id)
    get_active() -> calibration_id
    schreibt/liest z. B. artifacts/calibrations/ACTIVE oder configs/calibration/active.yaml (wie in README vorgesehen)

RUN:
     python .\src\foosball_skill_sequencing\tests\test_calibration.py --calib-dir artifacts/calibrations/<CALIB_ID>
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

from foosball_skill_sequencing.common.paths import (
    active_calibration_pointer_path,
    calibration_artifacts_dir,
    ensure_dir,
)


@dataclass(frozen=True)
class ActiveCalibrationPointer:
    calib_id: str

from pathlib import Path
import json

def active_pointer_path() -> Path:
    # Repo-konventionell: artifacts/calibrations/ACTIVE.json
    # Falls du einen zentralen Path-Resolver hast, kannst du den hier verwenden.
    return Path("artifacts") / "calibrations" / "ACTIVE.json"

def write_active_calibration_pointer(calib_id: str) -> Path:
    p = active_pointer_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"calib_id": calib_id}, indent=2), encoding="utf-8")
    return p


def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
    p = active_calibration_pointer_path()
    if not p.exists():
        return None
    payload = json.loads(p.read_text(encoding="utf-8"))
    cid = payload.get("calib_id")
    return ActiveCalibrationPointer(calib_id=str(cid)) if cid else None


def list_calibration_ids() -> List[str]:
    root = calibration_artifacts_dir()
    if not root.exists():
        return []
    return sorted([d.name for d in root.iterdir() if d.is_dir()])


def resolve_active_calibration_dir() -> Optional[Path]:
    ptr = read_active_calibration_pointer()
    if ptr is None:
        return None
    d = calibration_artifacts_dir() / ptr.calib_id
    return d if d.exists() else None
