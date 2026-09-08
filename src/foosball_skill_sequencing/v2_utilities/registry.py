"""
Utilities for managing the active calibration registry.

Calibration results are stored as separate artifacts under ``artifacts/calibrations/<CALIB_ID>/``. The registry file ``artifacts/registry/active_calibration_pointer.json`` stores the IDs of the calibrations that are currently considered active.

The pointer separates calibration selection from the actual calibration data. This allows acquisition and processing code to resolve calibration artifacts without hard-coded calibration paths.

Writing and reading must always use the same registry file. Earlier repository versions used different pointer locations, which is why legacy calibration keys are still supported when reading the file.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.foosball_skill_sequencing.v2_utilities.paths import (
    active_calibration_pointer_path,
    calibration_artifacts_dir,
    ensure_dir,
)


@dataclass(frozen=True)
class ActiveCalibrationPointer:
    """
    IDs of the calibration artifacts currently marked as active.

    Each calibration type is stored independently so that individual calibrations can be updated without changing the remaining entries.

    :param camera_calib_id: ID of the active camera calibration.
    :param rod_calib_id: ID of the active rod calibration.
    :param ball_calib_id: ID of the active ball calibration.
    :param world_scaling_id: ID of the active world-scaling calibration.

    Notes:
        Older registry files may use ``calib_id`` or ``active_calib_id`` instead of ``camera_calib_id``. These legacy keys are handled when reading the registry.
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
    """
    Update the active calibration registry.

    Existing entries are preserved unless a new ID for the corresponding calibration type is provided. This allows camera, rod, ball, and
    world-scaling calibrations to be updated independently.

    :param camera_calib_id: New active camera calibration ID.
    :param rod_calib_id: New active rod calibration ID.
    :param ball_calib_id: New active ball calibration ID.
    :param world_scaling_id: New active world-scaling calibration ID.
    :return: Path to the updated active calibration pointer file.
    """
    p = active_calibration_pointer_path()
    ensure_dir(p.parent)

    # Preserve existing calibration entries so individual calibration types can be updated independently.
    payload: dict = {}
    if p.exists():
        try:
            payload = json.loads(p.read_text(encoding="utf-8")) or {}
        except Exception:
            # An unreadable pointer file is treated as an empty registry.
            payload = {}

    if camera_calib_id is not None:
        payload["camera_calib_id"] = str(camera_calib_id)

        # Remove historical camera-calibration keys when writing the current format. They remain supported when reading older registry files.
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



def read_active_calibration_pointer() -> Optional[ActiveCalibrationPointer]:
    """
    Read the currently active calibration IDs from the registry.

    Legacy camera-calibration keys are accepted to maintain compatibility with pointer files created by earlier versions of the repository.

    :return: Active calibration IDs, or ``None`` if the pointer file does not exist or contains no calibration entries.
    """
    p = active_calibration_pointer_path()
    if not p.exists():
        return None

    payload = json.loads(p.read_text(encoding="utf-8"))

    # Prefer the current camera-calibration key, but support historical names when older pointer files are encountered.
    cam = payload.get("camera_calib_id")
    if not cam:
        cam = payload.get("active_calib_id") or payload.get("calib_id")

    rod = payload.get("rod_calib_id")
    ball = payload.get("ball_calib_id")
    world = payload.get("world_scaling_id")

    # An existing but empty registry is treated the same as no active calibration being defined.
    if not cam and not rod and not ball and not world:
        return None

    return ActiveCalibrationPointer(
        camera_calib_id=str(cam) if cam else None,
        rod_calib_id=str(rod) if rod else None,
        ball_calib_id=str(ball) if ball else None,
        world_scaling_id=str(world) if world else None,
    )


def resolve_active_calibration_dir() -> Optional[Path]:
    """
    Resolve the directory of the currently active camera calibration.

    :return: Path  to ``artifacts/calibrations/<camera_calib_id>`` if an active camera calibration is defined and its directory exists. Otherwise,
        ``None`` is returned.
    """
    ptr = read_active_calibration_pointer()
    if ptr is None:
        return None
    if not ptr.camera_calib_id:
        return None
    d = calibration_artifacts_dir() / ptr.camera_calib_id
    return d if d.exists() else None

