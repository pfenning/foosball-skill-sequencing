"""
Pydantic: Run-Config
    Imput calibrated default
    Legacy-Import
    Calibration-Zugriff
"""
# src/foosball_skill_sequencing/computer_vision_3/run_config.py
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, ConfigDict


class LegacyImportSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cv_statedetection_path: Path
    cv_functions_path: Path

    cv_statedetection_module: str = "CV_statedetection"
    cv_functions_module: str = "cv_functions"

    # Optional: enable patched safe-import (depends on your existing legacy_bridge implementation)
    use_legacy_bridge: bool = True


class InputPolicySpec(BaseModel):
    """
    IMPORTANT DEFAULT:
      - input_is_calibrated = True
    Optional:
      - input_is_calibrated = False -> preprocessing will apply combined_map
    """
    model_config = ConfigDict(extra="forbid")

    input_is_calibrated: bool = True
    fail_on_preprocess_error: bool = False


class CalibrationPolicySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Use ACTIVE calibration pointer by default (FDM)
    use_active_calibration: bool = True

    # If you want, you can later add:
    # calibration_id_override: Optional[str] = None


class CVRunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    name: str = Field(default="cv_run")

    input_policy: InputPolicySpec
    calibration_policy: CalibrationPolicySpec
    legacy: LegacyImportSpec


def load_cv_run_config_from_yaml(path: Path) -> CVRunConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CVRunConfig.model_validate(data)
