"""
Pydantic
"""
# src/foosball_skill_sequencing/computer_vision_3/config.py
from pathlib import Path
from typing import List, Optional, Literal

import yaml
from pydantic import BaseModel, Field, ConfigDict


class LegacySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cv_statedetection_path: Path
    cv_functions_path: Path
    cv_statedetection_module: str = "CV_statedetection"
    cv_functions_module: str = "cv_functions"


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_is_calibrated: bool = True
    fail_on_preprocess_error: bool = False
    roi: Optional[tuple[int, int, int, int]] = None
    normalize_to_uint8: bool = False
    gaussian_blur_ksize: Optional[int] = None


class RodSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rod_name: str
    x_line: int = Field(ge=0)
    line_width_px: int = Field(gt=0)


class TranslationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Literal["legacy", "cross_correlation"] = "legacy"
    corr_interpolation: bool = True


class RotationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Literal["legacy_graycode_phase"] = "legacy_graycode_phase"
    enabled: bool = True


class QCSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    min_corr_peak: float = 0.0


class CVConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    name: str

    input: InputSpec
    legacy: LegacySpec

    rods: List[RodSpec]

    translation: TranslationSpec
    rotation: RotationSpec
    qc: QCSpec


def load_cv_config_from_yaml(path: Path) -> CVConfig:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return CVConfig.model_validate(data)
