from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any, Dict #Literal,
import yaml
from pydantic import BaseModel, ConfigDict #, Field, field_validator, model_validator

from src.foosball_skill_sequencing.acquisition.basler_camera_setup.basler_config import BaslerConfig



@dataclass(frozen=True)
class AcquisitionConfig:
    fps: float = 250.0
    duration_s: float = 10.0  # hard constraint
    # save_png: bool = True     # raw frames as PNG
    # png_compression: int = 3  # 0..9 (tradeoff speed vs size)
    stop_on_enter: bool = True

    # bookkeeping
    run_id: Optional[str] = None  # if None: generated



# ---------- Pydantic models matching configs/acquisition/* ----------

class ActiveAcquisitionYaml(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream_config: str
    camera_config: str


class BaslerCameraIdentification(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: Optional[str] = None
    serial_number: Optional[str] = None
    sensor: Optional[str] = None


class BaslerCameraRoi(BaseModel):
    model_config = ConfigDict(extra="ignore")
    width: int
    height: int
    offset_x: int
    offset_y: int


class BaslerCameraAcquisition(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pixel_format: str = "Mono8"
    exposure_time_micros: float = 3500.0
    acquisition_fps: float = 250.0
    roi: BaslerCameraRoi

    retrieve_timeout_ms: int = 5000
    max_num_buffer: Optional[int] = None


class BaslerCameraYaml(BaseModel):
    """
    Matches configs/acquisition/basler_camera.yaml (top-level sections).
    We ignore sections not required by runtime mapping (sensor_characteristics, transport, timestamps, ...).
    """
    model_config = ConfigDict(extra="ignore")

    schema_version: Optional[str] = None
    kind: str = "basler_pylon"
    identification: BaslerCameraIdentification
    acquisition: BaslerCameraAcquisition


class StreamYaml(BaseModel):
    """
    Matches configs/acquisition/stream.yaml broadly. For calibration we mainly need provenance.
    """
    model_config = ConfigDict(extra="ignore")

    schema_version: Optional[str] = None
    image_format: Optional[str] = None
    lossless_required: Optional[bool] = None
    outputs: Optional[Dict[str, Any]] = None
    staging_enabled: Optional[bool] = None
    staging_root: Optional[str] = None
    commit_enabled: Optional[bool] = None
    commit_mode: Optional[str] = None
    network_data_root: Optional[str] = None


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing YAML: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid YAML mapping in: {path}")
    return data


@dataclass(frozen=True)
class ResolvedAcquisitionConfig:
    active_file: Path
    stream_file: Path
    camera_file: Path

    stream: StreamYaml
    basler_yaml: BaslerCameraYaml
    basler_cfg: BaslerConfig

    # for logging / metadata
    basler_cfg_dump: Dict[str, Any]
    stream_dump: Dict[str, Any]


def resolve_active_acquisition(repo_root: Path) -> ResolvedAcquisitionConfig:
    configs_root = (repo_root / "configs").resolve()
    active_file = (configs_root / "acquisition" / "active.yaml").resolve()

    active = ActiveAcquisitionYaml(**_load_yaml(active_file))

    stream_file = (repo_root / active.stream_config).resolve()
    camera_file = (repo_root / active.camera_config).resolve()

    stream_dump = _load_yaml(stream_file)
    camera_dump = _load_yaml(camera_file)

    stream = StreamYaml(**stream_dump)
    basler_yaml = BaslerCameraYaml(**camera_dump)

    # ---- Mapping Basler YAML -> BaslerConfig dataclass expected by BaslerDevice
    acq = basler_yaml.acquisition
    roi = acq.roi

# identisch
    basler_cfg = BaslerConfig(
        serial_number=basler_yaml.identification.serial_number,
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

    # etwas anders
    return ResolvedAcquisitionConfig(
        active_file=active_file,
        stream_file=stream_file,
        camera_file=camera_file,
        stream=stream,
        basler_yaml=basler_yaml,
        basler_cfg=basler_cfg,
        basler_cfg_dump=camera_dump,
        stream_dump=stream_dump,
    )
