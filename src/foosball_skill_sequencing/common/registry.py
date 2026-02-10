"""
Ziel: Live-Loop lädt “aktive” Kalibrierung ohne Pfad-Hardcoding.

Konvention (Turnover / FDM)
---------------------------
- artifacts/calibrations/<CALIB_ID>/ ... (Kalibrierungsprodukt)
- artifacts/registry/active_calibration_pointer.json  (Pointer auf aktive Kalibrierung)

Wichtig:
- Schreiben und Lesen müssen dieselbe Pointer-Datei verwenden.
  (Historisch gab es hier im Repo zwei konkurrierende Pfade.)
"""

from __future__ import annotations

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


def write_active_calibration_pointer(calib_id: str) -> Path:
    """Setzt die aktive Kalibrierung (Pointer-Datei)."""
    p = active_calibration_pointer_path()
    ensure_dir(p.parent)
    p.write_text(json.dumps({"camera_calib_id": str(calib_id)}, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
    """Liest die aktive Kalibrierung aus der Pointer-Datei."""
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
    """Gibt artifacts/calibrations/<calib_id> zurück, falls gesetzt und existent."""
    ptr = read_active_calibration_pointer()
    if ptr is None:
        return None
    d = calibration_artifacts_dir() / ptr.calib_id
    return d if d.exists() else None