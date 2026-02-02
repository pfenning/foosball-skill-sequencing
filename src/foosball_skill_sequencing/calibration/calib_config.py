from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import yaml
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from foosball_skill_sequencing.common.legacy_config import load_legacy_config

from .types import CalibrationRunSpec, LegacyImportSpec


@dataclass(frozen=True)
class ResolvedCalibrationConfig:
    run_spec: CalibrationRunSpec
    legacy_import: LegacyImportSpec
    notes: Optional[str]
    source_files: Dict[str, str]


class _ActiveCalibrationSelector(BaseModel):
    model_config = ConfigDict(extra="forbid")
    active_config: str = Field(..., description="Filename under configs/calibration/")


class _IntrinsicsCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mtx: List[List[float]]
    dist: List[float]


class _LegacyCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # repo-relative paths unless absolute
    cv_statedetection_py: Optional[str] = None
    cv_functions_py: Optional[str] = None

    # alternative: importable module paths
    cv_statedetection_module: Optional[str] = None
    cv_functions_module: Optional[str] = None


class _CalibrationCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Optional[str] = None
    name: Optional[str] = None

    method: str = "homography_manual_legacy"
    n_lines: int = 5
    interpolation: str = "linear"
    intrinsics: _IntrinsicsCfg

    notes: Optional[str] = None
    legacy: Optional[_LegacyCfg] = None


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML top-level structure in {path} (expected mapping).")
    return data


def _validate_intrinsics_values(mtx_val: Any, dist_val: Any) -> Tuple[List[List[float]], List[float]]:
    mtx = np.asarray(mtx_val, dtype=float)
    dist = np.asarray(dist_val, dtype=float).reshape(-1)

    if mtx.shape != (3, 3):
        raise ValueError(f"intrinsics.mtx must be 3x3, got shape {mtx.shape}")
    if dist.ndim != 1:
        raise ValueError(f"intrinsics.dist must be 1D after reshape, got ndim={dist.ndim}")

    return mtx.tolist(), dist.tolist()


def _resolve_legacy_import(repo_root: Path, cfg: _CalibrationCfg) -> LegacyImportSpec:
    """
    Precedence:
      1) configs/calibration/<active>.yaml: legacy: {...}
      2) configs/legacy.yaml (repo convention)
    """
    if cfg.legacy is not None:
        legacy: LegacyImportSpec = {}

        if cfg.legacy.cv_statedetection_py and cfg.legacy.cv_functions_py:
            legacy["cv_statedetection_path"] = str((repo_root / cfg.legacy.cv_statedetection_py).resolve())
            legacy["cv_functions_path"] = str((repo_root / cfg.legacy.cv_functions_py).resolve())
            return legacy

        if cfg.legacy.cv_statedetection_module and cfg.legacy.cv_functions_module:
            legacy["cv_statedetection_module"] = str(cfg.legacy.cv_statedetection_module)
            legacy["cv_functions_module"] = str(cfg.legacy.cv_functions_module)
            return legacy

        raise ValueError(
            "calibration config: 'legacy' must specify either both *_py paths or both *_module strings."
        )

    # fallback: repo-level legacy.yaml
    legacy_cfg = load_legacy_config(repo_root / "configs")
    return {
        "cv_statedetection_path": str(legacy_cfg.legacy.cv_statedetection_py),
        "cv_functions_path": str(legacy_cfg.legacy.cv_functions_py),
    }


def resolve_calibration_config(repo_root: Path) -> ResolvedCalibrationConfig:
    active_path = repo_root / "configs" / "calibration" / "active.yaml"
    active_payload = _load_yaml(active_path)
    active = _ActiveCalibrationSelector(**active_payload)

    cfg_path = repo_root / "configs" / "calibration" / active.active_config
    cfg_payload = _load_yaml(cfg_path)
    cfg = _CalibrationCfg(**cfg_payload)

    method = str(cfg.method)
    n_lines = int(cfg.n_lines)
    interpolation = str(cfg.interpolation).lower()

    intrinsics_mtx, dist = _validate_intrinsics_values(cfg.intrinsics.mtx, cfg.intrinsics.dist)

    legacy_import = _resolve_legacy_import(repo_root, cfg)

    run_spec = CalibrationRunSpec(
        method=method,
        interpolation=interpolation,
        n_lines=n_lines,
        intrinsics_mtx=intrinsics_mtx,
        dist=dist,
        legacy=legacy_import,
    )

    source_files = {
        "calibration_active": str(active_path),
        "calibration_config": str(cfg_path),
    }

    return ResolvedCalibrationConfig(
        run_spec=run_spec,
        legacy_import=legacy_import,
        notes=cfg.notes,
        source_files=source_files,
    )



# from __future__ import annotations
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Dict, Optional, Tuple, List
#
# import yaml
# import numpy as np
#
#
# from foosball_skill_sequencing.common.legacy_config import load_legacy_config
# from .types import CalibrationRunSpec, LegacyImportSpec
#
#
# @dataclass(frozen=True)
# class ResolvedCalibrationConfig:
#     """
#     Ergebnis der Config-Auflösung:
#       - run_spec: Parameter für CalibrationRunner
#       - legacy_import: absolute Pfade auf Legacy-Dateien
#       - notes: default notes aus config
#       - source_files: provenance (welche config files wurden genutzt)
#     """
#     run_spec: CalibrationRunSpec
#     # legacy_import: LegacyImportSpec
#     notes: Optional[str]
#     source_files: Dict[str, str]
#
#
# def _load_yaml(path: Path) -> Dict[str, Any]:
#     if not path.exists():
#         raise FileNotFoundError(f"Config not found: {path}")
#     with path.open("r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)
#     if not isinstance(data, dict):
#         raise ValueError(f"Invalid YAML top-level structure in {path} (expected mapping).")
#     return data
#
#
# def _validate_intrinsics_values(mtx_val: Any, dist_val: Any) -> Tuple[List[List[float]], List[float]]:
#     """
#     intrinsics:
#       mtx: 3x3 list
#       dist: list
#     Returns JSON-serializable python lists.
#     """
#     mtx = np.asarray(mtx_val, dtype=float)
#     dist = np.asarray(dist_val, dtype=float).reshape(-1)
#
#     if mtx.shape != (3, 3):
#         raise ValueError(f"intrinsics.mtx must be 3x3, got shape {mtx.shape}")
#     if dist.ndim != 1:
#         raise ValueError(f"intrinsics.dist must be 1D after reshape, got ndim={dist.ndim}")
#
#     return mtx.tolist(), dist.tolist()
#
#
# def resolve_calibration_config(repo_root: Path) -> ResolvedCalibrationConfig:
#     """
#     Lädt:
#       configs/calibration/active.yaml -> active_config -> configs/calibration/<file>.yaml
#     und resolvt alle relativen Pfade gegen repo_root.
#     """
#     active_path = repo_root / "configs" / "calibration" / "active.yaml"
#     active = _load_yaml(active_path)
#
#     active_name = active.get("active_config")
#     if not active_name:
#         raise ValueError(f"Missing 'active_config' in {active_path}")
#
#     cfg_path = repo_root / "configs" / "calibration" / str(active_name)
#     cfg = _load_yaml(cfg_path)
#
#     method = str(cfg.get("method", "homography_manual_legacy"))
#     n_lines = int(cfg.get("n_lines", 5))
#     interpolation = str(cfg.get("interpolation", "linear")).lower()
#
#     # --- intrinsics: values-only ---
#     intr = cfg.get("intrinsics", {}) or {}
#     mtx_val = intr.get("mtx", None)
#     dist_val = intr.get("dist", None)
#     if mtx_val is None or dist_val is None:
#         raise ValueError("intrinsics must define both 'mtx' (3x3) and 'dist' (list).")
#
#     intrinsics_mtx, dist = _validate_intrinsics_values(mtx_val, dist_val)
#
#     # # --- legacy paths (relative to repo_root) ---
#     # legacy = cfg.get("legacy", {}) or {}
#     # cv_state_rel = legacy.get("cv_statedetection_py")
#     # cv_func_rel = legacy.get("cv_functions_py")
#     # if not cv_state_rel or not cv_func_rel:
#     #     raise ValueError("Missing legacy.cv_statedetection_py or legacy.cv_functions_py in calibration config.")
#     #
#     # legacy_import: LegacyImportSpec = LegacyImportSpec(
#     #     cv_statedetection_path=str((repo_root / str(cv_state_rel)).resolve()),
#     #     cv_functions_path=str((repo_root / str(cv_func_rel)).resolve()),
#     # )
#
#     notes = cfg.get("notes")
#     notes_str = str(notes) if notes is not None else None
#
#     run_spec = CalibrationRunSpec(
#         method=method,
#         interpolation=interpolation,
#         n_lines=n_lines,
#         intrinsics_mtx=intrinsics_mtx,
#         dist=dist,
#         # legacy=legacy_import,
#     )
#
#     source_files = {
#         "calibration_active": str(active_path),
#         "calibration_config": str(cfg_path),
#     }
#
#     return ResolvedCalibrationConfig(
#         run_spec=run_spec,
#         # legacy_import=legacy_import,
#         notes=notes_str,
#         source_files=source_files,
#     )
