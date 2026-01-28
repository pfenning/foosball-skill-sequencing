from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import yaml
import numpy as np

from .types import CalibrationRunSpec, LegacyImportSpec


@dataclass(frozen=True)
class ResolvedCalibrationConfig:
    """
    Ergebnis der Config-Auflösung:
      - run_spec: Parameter für CalibrationRunner
      - legacy_import: absolute Pfade auf Legacy-Dateien
      - notes: default notes aus config
      - source_files: provenance (welche config files wurden genutzt)
    """
    run_spec: CalibrationRunSpec
    legacy_import: LegacyImportSpec
    notes: Optional[str]
    source_files: Dict[str, str]


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML top-level structure in {path} (expected mapping).")
    return data


def _validate_intrinsics_values(mtx_val: Any, dist_val: Any) -> Tuple[List[List[float]], List[float]]:
    """
    intrinsics:
      mtx: 3x3 list
      dist: list
    Returns JSON-serializable python lists.
    """
    mtx = np.asarray(mtx_val, dtype=float)
    dist = np.asarray(dist_val, dtype=float).reshape(-1)

    if mtx.shape != (3, 3):
        raise ValueError(f"intrinsics.mtx must be 3x3, got shape {mtx.shape}")
    if dist.ndim != 1:
        raise ValueError(f"intrinsics.dist must be 1D after reshape, got ndim={dist.ndim}")

    return mtx.tolist(), dist.tolist()


def resolve_calibration_config(repo_root: Path) -> ResolvedCalibrationConfig:
    """
    Lädt:
      configs/calibration/active.yaml -> active_config -> configs/calibration/<file>.yaml
    und resolvt alle relativen Pfade gegen repo_root.
    """
    active_path = repo_root / "configs" / "calibration" / "active.yaml"
    active = _load_yaml(active_path)

    active_name = active.get("active_config")
    if not active_name:
        raise ValueError(f"Missing 'active_config' in {active_path}")

    cfg_path = repo_root / "configs" / "calibration" / str(active_name)
    cfg = _load_yaml(cfg_path)

    method = str(cfg.get("method", "homography_manual_legacy"))
    n_lines = int(cfg.get("n_lines", 5))
    interpolation = str(cfg.get("interpolation", "linear")).lower()

    # --- intrinsics: values-only ---
    intr = cfg.get("intrinsics", {}) or {}
    mtx_val = intr.get("mtx", None)
    dist_val = intr.get("dist", None)
    if mtx_val is None or dist_val is None:
        raise ValueError("intrinsics must define both 'mtx' (3x3) and 'dist' (list).")

    intrinsics_mtx, dist = _validate_intrinsics_values(mtx_val, dist_val)

    # # --- legacy paths (relative to repo_root) ---
    # legacy = cfg.get("legacy", {}) or {}
    # cv_state_rel = legacy.get("cv_statedetection_py")
    # cv_func_rel = legacy.get("cv_functions_py")
    # if not cv_state_rel or not cv_func_rel:
    #     raise ValueError("Missing legacy.cv_statedetection_py or legacy.cv_functions_py in calibration config.")
    #
    # legacy_import: LegacyImportSpec = LegacyImportSpec(
    #     cv_statedetection_path=str((repo_root / str(cv_state_rel)).resolve()),
    #     cv_functions_path=str((repo_root / str(cv_func_rel)).resolve()),
    # )

    notes = cfg.get("notes")
    notes_str = str(notes) if notes is not None else None

    run_spec = CalibrationRunSpec(
        method=method,
        interpolation=interpolation,
        n_lines=n_lines,
        intrinsics_mtx=intrinsics_mtx,
        dist=dist,
        # legacy=legacy_import,
    )

    source_files = {
        "calibration_active": str(active_path),
        "calibration_config": str(cfg_path),
    }

    return ResolvedCalibrationConfig(
        run_spec=run_spec,
        # legacy_import=legacy_import,
        notes=notes_str,
        source_files=source_files,
    )
