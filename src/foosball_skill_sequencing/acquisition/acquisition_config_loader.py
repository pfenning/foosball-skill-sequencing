# src/foosball_skill_sequencing/acquisition/acquisition_config_loader.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, ConfigDict

from .basler_camera_setup.basler_config import BaslerConfig


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing YAML: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML mapping in {path}")
    return data


class ActiveAcquisitionYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream_config: str
    camera_config: str


class _Roi(BaseModel):
    model_config = ConfigDict(extra="ignore")
    width: int
    height: int
    offset_x: int
    offset_y: int


class _Acquisition(BaseModel):
    model_config = ConfigDict(extra="ignore")
    pixel_format: str = "Mono8"
    exposure_time_micros: float = 3500.0
    acquisition_fps: float = 250.0
    roi: _Roi
    retrieve_timeout_ms: int = 5000
    max_num_buffer: Optional[int] = None


class _Identification(BaseModel):
    model_config = ConfigDict(extra="ignore")
    serial_number: Optional[str] = None


class BaslerCameraYaml(BaseModel):
    model_config = ConfigDict(extra="ignore")
    identification: _Identification
    acquisition: _Acquisition


@dataclass(frozen=True)
class ResolvedAcquisition:
    active_file: Path
    stream_file: Path
    camera_file: Path
    basler_cfg: BaslerConfig
    device_cfg_dump: Dict[str, Any]   # kompletter YAML-dump (Provenance)
    stream_cfg_dump: Dict[str, Any]   # kompletter YAML-dump (Provenance)


def resolve_active_acquisition(repo_root: Path) -> ResolvedAcquisition:
    configs_root = (repo_root / "configs").resolve()
    active_file = (configs_root / "acquisition" / "active.yaml").resolve()

    active = ActiveAcquisitionYaml(**_load_yaml(active_file))

    stream_file = (repo_root / active.stream_config).resolve()
    camera_file = (repo_root / active.camera_config).resolve()

    stream_dump = _load_yaml(stream_file)
    camera_dump = _load_yaml(camera_file)

    cam = BaslerCameraYaml(**camera_dump)
    acq = cam.acquisition
    roi = acq.roi

    basler_cfg = BaslerConfig(
        serial_number=cam.identification.serial_number,
        fps=float(acq.acquisition_fps),
        exposure_time_micros=float(acq.exposure_time_micros),
        pixel_format=str(acq.pixel_format),
        width=int(roi.width),
        height=int(roi.height),
        offset_x=int(roi.offset_x),
        offset_y=int(roi.offset_y),
        retrieve_timeout_ms=int(acq.retrieve_timeout_ms),
        max_num_buffer=acq.max_num_buffer,
    )

    return ResolvedAcquisition(
        active_file=active_file,
        stream_file=stream_file,
        camera_file=camera_file,
        basler_cfg=basler_cfg,
        device_cfg_dump=camera_dump,
        stream_cfg_dump=stream_dump,
    )
