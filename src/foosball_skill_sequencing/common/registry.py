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
    """Pointer auf "aktive" Kalibrierungsartefakte.

    Konvention (neu):
      - camera_calib_id: ID der Kamera-/Homographie-Kalibrierung
      - rod_calib_id:    ID der Stangen-(Translation/Nullwinkel)-Kalibrierung

    Backward compatibility:
      - akzeptiert auch "calib_id" / "active_calib_id" als Kamera-Kalibrierung.
    """

    camera_calib_id: Optional[str] = None
    rod_calib_id: Optional[str] = None
    ball_calib_id: Optional[str] = None
    world_scaling_id: Optional[str] = None

def write_active_calibration_pointer(
    *,
    camera_calib_id: Optional[str] = None,
    rod_calib_id: Optional[str] = None,
    ball_calib_id: Optional[str] = None,
    world_scaling_id: Optional[str] = None,
) -> Path:
    p = active_calibration_pointer_path()
    ensure_dir(p.parent)

    payload: dict = {}
    if p.exists():
        try:
            payload = json.loads(p.read_text(encoding="utf-8")) or {}
        except Exception:
            payload = {}

    if camera_calib_id is not None:
        payload["camera_calib_id"] = str(camera_calib_id)
        payload.pop("calib_id", None)
        payload.pop("active_calib_id", None)

    if rod_calib_id is not None:
        payload["rod_calib_id"] = str(rod_calib_id)

    if ball_calib_id is not None:
        payload["ball_calib_id"] = str(ball_calib_id)

    if world_scaling_id is not None:
        payload["world_scaling_id"] = str(world_scaling_id)

    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p

# def write_active_calibration_pointer(*, camera_calib_id: Optional[str] = None, rod_calib_id: Optional[str] = None) -> Path:
#     """Schreibt die Pointer-Datei.
#
#     Wichtig: überschreibt *nicht* blind vorhandene Keys, sondern merged.
#     Damit können Kamera- und Rod-Kalibrierung unabhängig aktualisiert werden.
#     """
#     p = active_calibration_pointer_path()
#     ensure_dir(p.parent)
#
#     payload: dict = {}
#     if p.exists():
#         try:
#             payload = json.loads(p.read_text(encoding="utf-8")) or {}
#         except Exception:
#             payload = {}
#
#     if camera_calib_id is not None:
#         payload["camera_calib_id"] = str(camera_calib_id)
#         # legacy keys (optional) -> nicht mehr aktiv pflegen, aber tolerant lesen
#         payload.pop("calib_id", None)
#         payload.pop("active_calib_id", None)
#
#     if rod_calib_id is not None:
#         payload["rod_calib_id"] = str(rod_calib_id)
#
#     p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
#     return p


def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
    p = active_calibration_pointer_path()
    if not p.exists():
        return None

    payload = json.loads(p.read_text(encoding="utf-8"))

    cam = payload.get("camera_calib_id")
    if not cam:
        cam = payload.get("active_calib_id") or payload.get("calib_id")

    rod = payload.get("rod_calib_id")
    ball = payload.get("ball_calib_id")
    world = payload.get("world_scaling_id")

    if not cam and not rod and not ball and not world:
        return None

    return ActiveCalibrationPointer(
        camera_calib_id=str(cam) if cam else None,
        rod_calib_id=str(rod) if rod else None,
        ball_calib_id=str(ball) if ball else None,
        world_scaling_id=str(world) if world else None,
    )

# def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
#     """Liest die aktive Kalibrierung aus der Pointer-Datei."""
#     p = active_calibration_pointer_path()
#     if not p.exists():
#         return None
#     payload = json.loads(p.read_text(encoding="utf-8"))
#
#     cam = payload.get("camera_calib_id")
#     if not cam:
#         cam = payload.get("active_calib_id") or payload.get("calib_id")
#     rod = payload.get("rod_calib_id")
#
#     if not cam and not rod:
#         return None
#     return ActiveCalibrationPointer(
#         camera_calib_id=str(cam) if cam else None,
#         rod_calib_id=str(rod) if rod else None,
#     )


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
    if not ptr.camera_calib_id:
        return None
    d = calibration_artifacts_dir() / ptr.camera_calib_id
    return d if d.exists() else None


# """
# Ziel: Live-Loop lädt “aktive” Kalibrierung ohne Pfad-Hardcoding.
#
# Konvention (Turnover / FDM)
# ---------------------------
# - artifacts/calibrations/<CALIB_ID>/ ... (Kalibrierungsprodukt)
# - artifacts/registry/active_calibration_pointer.json  (Pointer auf aktive Kalibrierung)
#
# Wichtig:
# - Schreiben und Lesen müssen dieselbe Pointer-Datei verwenden.
#   (Historisch gab es hier im Repo zwei konkurrierende Pfade.)
# """
#
# from __future__ import annotations
#
# import json
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Optional, List
#
# from foosball_skill_sequencing.common.paths import (
#     active_calibration_pointer_path,
#     calibration_artifacts_dir,
#     ensure_dir,
# )
#
#
# @dataclass(frozen=True)
# class ActiveCalibrationPointer:
#     calib_id: str
#
#
# def write_active_calibration_pointer(calib_id: str) -> Path:
#     """Setzt die aktive Kalibrierung (Pointer-Datei)."""
#     p = active_calibration_pointer_path()
#     ensure_dir(p.parent)
#     p.write_text(json.dumps({"camera_calib_id": str(calib_id)}, indent=2, ensure_ascii=False), encoding="utf-8")
#     return p
#
#
# def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
#     """Liest die aktive Kalibrierung aus der Pointer-Datei."""
#     p = active_calibration_pointer_path()
#     if not p.exists():
#         return None
#     payload = json.loads(p.read_text(encoding="utf-8"))
#     cid = payload.get("calib_id")
#     return ActiveCalibrationPointer(calib_id=str(cid)) if cid else None
#
#
# def list_calibration_ids() -> List[str]:
#     root = calibration_artifacts_dir()
#     if not root.exists():
#         return []
#     return sorted([d.name for d in root.iterdir() if d.is_dir()])
#
#
# def resolve_active_calibration_dir() -> Optional[Path]:
#     """Gibt artifacts/calibrations/<calib_id> zurück, falls gesetzt und existent."""
#     ptr = read_active_calibration_pointer()
#     if ptr is None:
#         return None
#     d = calibration_artifacts_dir() / ptr.calib_id
#     return d if d.exists() else None