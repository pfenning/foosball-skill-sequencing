"""
active config + active calibration + artifacts
"""
# src/foosball_skill_sequencing/computer_vision_3/io.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np

from foosball_skill_sequencing.common.config_loader import resolve_active_config
from foosball_skill_sequencing.common.paths import ensure_dir, calibration_artifacts_dir
from foosball_skill_sequencing.calibration_2.registry import read_active_calibration_pointer


@dataclass(frozen=True)
class CalibrationAssets:
    calib_id: str
    combined_map: np.ndarray


def resolve_active_cv_config_path(project_root: Path) -> Path:
    # Domain "cv": configs/cv/active.yaml -> concrete YAML
    res = resolve_active_config(project_root, domain="cv")
    return res.resolved_file


def load_active_calibration_assets() -> CalibrationAssets:
    ptr = read_active_calibration_pointer()
    if ptr is None:
        raise FileNotFoundError("No active calibration pointer found (artifacts/registry/active_calibration_pointer.json).")

    calib_id = ptr.calib_id
    calib_dir = calibration_artifacts_dir(calib_id)

    # Convention: arrays/combined_map.npy
    combined_map_path = calib_dir / "arrays" / "combined_map.npy"
    if not combined_map_path.exists():
        raise FileNotFoundError(f"combined_map.npy not found in calibration artifacts: {combined_map_path}")

    combined_map = np.load(combined_map_path, allow_pickle=False)
    return CalibrationAssets(calib_id=calib_id, combined_map=combined_map)


def cv_artifacts_dir_for_run(run_dir: Path, cv_run_id: str) -> Path:
    """
    Stores derived quantities (NOT raw data) next to the raw data in the run folder.
    Convention: <run_dir>/artifacts/cv/<cv_run_id>/
    """
    p = run_dir / "artifacts" / "cv" / cv_run_id
    ensure_dir(p)
    return p


def write_run_provenance(
    artifacts_dir: Path,
    *,
    cv_config_resolved_path: Path,
    cv_config_dict: Dict[str, Any],
    calib_id: str,
) -> None:
    ensure_dir(artifacts_dir)

    (artifacts_dir / "provenance").mkdir(parents=True, exist_ok=True)

    # Store resolved config snapshot
    (artifacts_dir / "provenance" / "cv_config_resolved.yaml").write_text(
        cv_config_resolved_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (artifacts_dir / "provenance" / "cv_config_resolved.json").write_text(
        json.dumps(cv_config_dict, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (artifacts_dir / "provenance" / "active_calibration.json").write_text(
        json.dumps({"calib_id": calib_id}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
