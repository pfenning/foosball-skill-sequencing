# src/foosball_skill_sequencing/acquisition/camera_config.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field


class ActiveAcquisitionConfig(BaseModel):
    """
    Pointer config used by scripts/run_acquisition.py.

    This file must only reference the concrete stream + camera configs.
    # standard: W3C PROV (prov:used config artifact) (adapted)
    """
    model_config = ConfigDict(extra="forbid")

    stream_config: Path  # project-specific: pointer
    camera_config: Path  # project-specific: pointer


class VideoPreviewConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True  # project-specific: convenience output
    path: str = "raw/preview.mp4"  # standard: STAC Asset href concept (adapted, relative)
    never_as_only_source: bool = True  # project-specific: your rule


class StreamOutputsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frames_dir: str = "raw/frames"  # standard: STAC Asset href concept (adapted, relative)
    index_csv: str = "raw/index.csv"  # project-specific: tabular index
    run_start_yaml: str = "run_start.yaml"  # project-specific (two-phase manifest)
    manifest_yaml: str = "manifest.yaml"  # standard: W3C PROV result artifact (adapted)
    video_preview: VideoPreviewConfig = VideoPreviewConfig()


class TimestampPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host_timestamp: Literal["perf_counter_ns"] = "perf_counter_ns"  # standard: OpenTelemetry timing notion (adapted)
    utc_wallclock: bool = True  # standard: RFC 3339 (ISO 8601 profile)
    device_timestamp: bool = True  # standard: GenICam/Pylon timestamp concept (raw)
    delta_time_compute: bool = True  # project-specific derived metric
    drop_flags_explicit: bool = True  # project-specific derived metric


class StreamPolicyConfig(BaseModel):
    """
    Device-agnostic acquisition policy (format, integrity, time model, staging/commit).

    # standard: W3C PROV (prov:Activity parameters) (adapted)
    """
    model_config = ConfigDict(extra="forbid")

    schema_version: str = Field(default="1")  # project-specific: fsss schema versioning

    image_format: Literal["png"] = "png"  # project-specific choice; requirement: lossless
    lossless_required: bool = True  # project-specific requirement flag

    require_strict_monotonic_ids: bool = True  # project-specific
    require_no_drops: bool = True  # project-specific (validated post-run)

    timestamps: TimestampPolicy = TimestampPolicy()
    outputs: StreamOutputsConfig = StreamOutputsConfig()

    # staging (fast local SSD) + commit (network)
    staging_enabled: bool = True  # project-specific
    staging_root: Path = Path("TODO_LOCAL_SSD_PATH")  # project-specific; e.g. D:/fsss_staging

    commit_enabled: bool = True  # project-specific
    commit_mode: Literal["copy", "move"] = "copy"  # project-specific

    # if not provided, resolved from configs/paths_local.yaml or data/ACTIVE_DATA_ROOT.txt
    network_data_root: Optional[Path] = None  # project-specific pointer resolution


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f) or {}
    if not isinstance(obj, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return obj


def load_active_acquisition_config(path: Path) -> ActiveAcquisitionConfig:
    return ActiveAcquisitionConfig.model_validate(_load_yaml(path))


def load_stream_policy_config(path: Path) -> StreamPolicyConfig:
    return StreamPolicyConfig.model_validate(_load_yaml(path))
