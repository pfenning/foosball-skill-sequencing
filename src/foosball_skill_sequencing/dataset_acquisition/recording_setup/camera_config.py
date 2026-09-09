from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from src.foosball_skill_sequencing.dataset_acquisition.basler_camera_setup.basler_config import (
    BaslerConfig,
    PixelFormat,
)


@dataclass(frozen=True)
class AcquisitionConfig:
    """
    Runtime configuration of one acquisition run.

    :attribute fps: Acquisition frame rate in frames per second.
    :attribute duration_s: Maximum acquisition duration in seconds.
    :attribute chunk_size: Number of frames stored per raw NumPy chunk.
    :attribute stop_on_enter: Whether the acquisition can be stopped manually by pressing ENTER.
    :attribute max_frames_margin: Additional frame-buffer capacity beyond the nominal acquisition size.
    :attribute run_id: Identifier of the current acquisition run.
    """

    fps: float
    duration_s: float
    chunk_size: int
    stop_on_enter: bool
    max_frames_margin: int
    run_id: str


class ActiveAcquisitionYaml(BaseModel):
    """
    References the YAML files defining the active acquisition setup.
    """

    model_config = ConfigDict(extra="forbid")

    camera_config: str
    recording_config: str


class RecordingYaml(BaseModel):
    """
    Software-side recording parameters loaded from the recording YAML file.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str | None = None
    duration_s: float = 30.0
    chunk_size: int = 500
    stop_on_enter: bool = True
    max_frames_margin: int = 10


class BaslerCameraIdentification(BaseModel):
    """
    Identification information of the configured Basler camera.
    """

    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    serial_number: str | None = None
    sensor: str | None = None


class BaslerCameraUserSet(BaseModel):
    """
    Basler camera user-set configuration.
    """

    model_config = ConfigDict(extra="ignore")

    selector: str = "Default"
    load: bool = True


class BaslerCameraRoi(BaseModel):
    """
    Region-of-interest configuration of the Basler camera.
    """

    model_config = ConfigDict(extra="forbid")

    width: int
    height: int
    offset_x: int
    offset_y: int


class BaslerCameraAcquisition(BaseModel):
    """
    Runtime-relevant Basler camera acquisition parameters.
    """

    model_config = ConfigDict(extra="ignore")

    user_set: BaslerCameraUserSet = Field(default_factory=BaslerCameraUserSet)

    pixel_format: PixelFormat = "Mono8"
    exposure_time_micros: float = 3500.0
    gain_db: float | None = None
    gamma: float | None = None

    acquisition_frame_rate_enable: bool = True
    acquisition_fps: float = 250.0

    roi: BaslerCameraRoi

    retrieve_timeout_ms: int = 5000
    max_num_buffer: int | None = None


class BaslerCameraYaml(BaseModel):
    """
    Runtime-relevant configuration loaded from ``basler_camera.yaml``.
    """

    model_config = ConfigDict(extra="ignore")

    schema_version: str | None = None
    kind: str = "basler_pylon"
    identification: BaslerCameraIdentification
    acquisition: BaslerCameraAcquisition


@dataclass(frozen=True)
class ResolvedAcquisitionConfig:
    """
    Fully resolved acquisition configuration and runtime camera mapping.

    :attribute active_file: Path to the active acquisition configuration file.
    :attribute camera_file: Path to the resolved Basler camera configuration file.
    :attribute recording_file: Path to the resolved recording configuration file.
    :attribute recording: Validated software-side recording configuration.
    :attribute basler_yaml: Validated Basler camera YAML configuration.
    :attribute basler_cfg: Runtime Basler camera configuration.
    :attribute camera_dump: Raw camera configuration loaded from YAML.
    :attribute recording_dump: Raw recording configuration loaded from YAML.
    """

    active_file: Path
    camera_file: Path
    recording_file: Path

    recording: RecordingYaml
    basler_yaml: BaslerCameraYaml
    basler_cfg: BaslerConfig

    camera_dump: dict[str, Any]
    recording_dump: dict[str, Any]


def _load_yaml(path: Path) -> dict[str, Any]:
    """
    Load a YAML file and validate that its root element is a mapping.

    :param path: Path to the YAML configuration file.

    :return dict[str, Any]: Parsed YAML mapping.
    """
    if not path.exists():
        raise FileNotFoundError(f"Missing YAML configuration: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")

    return data


def resolve_active_acquisition(repo_root: Path) -> ResolvedAcquisitionConfig:
    """
    Resolve and validate the YAML files of the active acquisition setup.

    The active configuration references the camera and recording YAML files. Their contents are validated and mapped to the corresponding runtime configuration objects.

    :param repo_root: Root directory of the repository.

    :return ResolvedAcquisitionConfig: Resolved YAML paths, validated configuration models and runtime Basler camera configuration.
    """
    repo_root = Path(repo_root).resolve()
    active_file = repo_root / "configs" / "acquisition" / "active.yaml"

    active = ActiveAcquisitionYaml(**_load_yaml(active_file))

    camera_file = (repo_root / active.camera_config).resolve()
    recording_file = (repo_root / active.recording_config).resolve()

    camera_dump = _load_yaml(camera_file)
    recording_dump = _load_yaml(recording_file)

    basler_yaml = BaslerCameraYaml(**camera_dump)
    recording = RecordingYaml(**recording_dump)

    acq = basler_yaml.acquisition
    roi = acq.roi

    basler_cfg = BaslerConfig(
        serial_number=basler_yaml.identification.serial_number,
        user_set_selector=acq.user_set.selector,
        load_user_set=acq.user_set.load,
        fps=float(acq.acquisition_fps),
        acquisition_frame_rate_enable=bool(acq.acquisition_frame_rate_enable),
        exposure_time_micros=float(acq.exposure_time_micros),
        pixel_format=acq.pixel_format,
        gain_db=acq.gain_db,
        gamma=acq.gamma,
        width=int(roi.width),
        height=int(roi.height),
        offset_x=int(roi.offset_x),
        offset_y=int(roi.offset_y),
        retrieve_timeout_ms=int(acq.retrieve_timeout_ms),
        max_num_buffer=acq.max_num_buffer,
    )

    return ResolvedAcquisitionConfig(
        active_file=active_file,
        camera_file=camera_file,
        recording_file=recording_file,
        recording=recording,
        basler_yaml=basler_yaml,
        basler_cfg=basler_cfg,
        camera_dump=camera_dump,
        recording_dump=recording_dump,
    )


def build_runtime_configs(
    *,
    resolved: ResolvedAcquisitionConfig,
    run_id: str,
    fps_override: float | None = None,
    duration_s_override: float | None = None,
    serial_number_override: str | None = None,
    chunk_size_override: int | None = None,
) -> tuple[AcquisitionConfig, BaslerConfig]:
    """
    Build runtime acquisition and camera configurations.

    Values from the resolved YAML configuration are used as defaults.
    Optional explicit overrides take precedence over the corresponding
    YAML values.

    :param resolved: Resolved acquisition configuration.
    :param run_id: Identifier of the current acquisition run.
    :param fps_override: Optional frame-rate override.
    :param duration_s_override: Optional acquisition-duration override.
    :param serial_number_override: Optional camera serial-number override.
    :param chunk_size_override: Optional raw-chunk-size override.

    :return tuple[AcquisitionConfig, BaslerConfig]: Runtime acquisition configuration and Basler camera configuration.
    """

    # Explicit runtime overrides take precedence over YAML configuration values.
    basler_cfg = resolved.basler_cfg

    if fps_override is not None:
        basler_cfg = replace(basler_cfg, fps=float(fps_override))

    if serial_number_override is not None:
        basler_cfg = replace(basler_cfg,serial_number=str(serial_number_override))

    recording = resolved.recording

    acq_cfg = AcquisitionConfig(
        fps=float(basler_cfg.fps),
        duration_s=(float(duration_s_override) if duration_s_override is not None else float(recording.duration_s)),
        chunk_size=(int(chunk_size_override) if chunk_size_override is not None else int(recording.chunk_size)),
        stop_on_enter=bool(recording.stop_on_enter),
        max_frames_margin=int(recording.max_frames_margin),
        run_id=run_id,
    )

    return acq_cfg, basler_cfg