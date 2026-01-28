"""
Pydantic/Dataclasses für Config-Schemas
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, model_validator, field_validator


# -------------------------
# Utilities
# -------------------------

def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise ValueError(f"YAML root must be a mapping/dict: {path}")
    return obj


def save_yaml(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


class BaseCfg(BaseModel):
    """Common base for all configs."""
    schema_version: str = Field(default="1.0.0", description="Semantic schema version")
    name: str = Field(default="default", description="Human-readable config name")

    model_config = dict(extra="forbid")  # forbid unknown fields for safety


# -------------------------
# Camera
# -------------------------

class CameraROI(BaseModel):
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    offset_x: int = Field(ge=0, default=0)
    offset_y: int = Field(ge=0, default=0)

    model_config = dict(extra="forbid")


class CameraConfig(BaseCfg):
    kind: Literal["basler_pylon", "mock"] = "basler_pylon"

    # Identification / selection
    serial_number: Optional[str] = Field(default=None, description="If None: first matching device")

    # Acquisition parameters
    pixel_format: str = Field(default="Mono8")
    exposure_time_us: float = Field(gt=0, default=2500.0)
    acquisition_fps: float = Field(gt=0, default=70.0)

    # ROI
    roi: CameraROI = Field(default_factory=lambda: CameraROI(width=1432, height=900, offset_x=0, offset_y=0))

    # Timestamping
    timestamp_source: Literal["device", "host"] = Field(default="host")

    # Buffers / drops
    buffer_count: int = Field(ge=1, default=10)
    drop_policy: Literal["drop_oldest", "drop_newest", "block"] = Field(default="drop_oldest")

    # Preview / debug
    preview: bool = False
    debug_on: bool = False

    @field_validator("pixel_format")
    @classmethod
    def _validate_pixel_format(cls, v: str) -> str:
        # Keep flexible; enforce non-empty
        v = v.strip()
        if not v:
            raise ValueError("pixel_format must be non-empty")
        return v


# -------------------------
# Calibration
# -------------------------

class CalibrationArtifactsRef(BaseModel):
    """Pointer to a calibration artifact bundle (e.g., artifacts/calibrations/<calib_id>/...)."""
    calib_id: str = Field(min_length=3)
    artifacts_dir: Path = Field(default=Path("artifacts/calibrations"))

    model_config = dict(extra="forbid")

    @model_validator(mode="after")
    def _normalize(self):
        self.artifacts_dir = Path(self.artifacts_dir)
        return self


class CalibrationConfig(BaseCfg):
    active: CalibrationArtifactsRef = Field(
        default_factory=lambda: CalibrationArtifactsRef(calib_id="calib_default")
    )

    # Rectification / warp flags (reflecting your legacy switches)
    undistort: bool = True
    apply_homography: bool = True
    interpolation: Literal["nearest", "linear"] = "linear"


# -------------------------
# CV - rods / markers / graycode
# -------------------------

class RodDefinition(BaseModel):
    rod_name: str = Field(min_length=1)
    x_line: int = Field(ge=0)
    line_width_px: int = Field(gt=0, default=5)

    model_config = dict(extra="forbid")


class TranslationConfig(BaseModel):
    method: Literal["cross_correlation", "none"] = "cross_correlation"
    corr_interpolation: bool = True
    ref_marker: Literal["mid", "top", "bottom"] = "mid"

    model_config = dict(extra="forbid")


class GraycodeConfig(BaseModel):
    enabled: bool = True

    # Mirrors the conceptual parameters in your legacy (names slightly normalized)
    n_bits: int = Field(gt=0, default=7, description="Graycode bits")
    n_phases: int = Field(gt=0, default=3, description="Number of phase steps")
    s_m: int = Field(gt=0, default=1, description="Stripe multiplier / scaling factor (if applicable)")

    # Offsets per rod (e.g., o_m_list_mid)
    offsets_mid: list[int] = Field(default_factory=list)

    # DFT windowing / temporal sampling (legacy: N_f, N_f_1, T_s_1, n_p)
    dft_window: int = Field(gt=0, default=64)
    dft_window_phase: int = Field(gt=0, default=64)
    sample_period_s: float = Field(gt=0, default=0.014)
    n_periods: int = Field(gt=0, default=1)

    model_config = dict(extra="forbid")

    @model_validator(mode="after")
    def _validate_offsets(self):
        # offsets_mid may be empty if not used; otherwise validated against rods elsewhere
        return self


class ObjectDetectionConfig(BaseModel):
    enabled: bool = False
    kind: Literal["yolo", "none"] = "none"

    # Only used if enabled + yolo
    weights_path: Optional[Path] = None
    conf_threshold: float = Field(ge=0, le=1, default=0.25)
    iou_threshold: float = Field(ge=0, le=1, default=0.45)
    classes: list[str] = Field(default_factory=lambda: ["ball"])

    model_config = dict(extra="forbid")

    @model_validator(mode="after")
    def _validate_weights(self):
        if self.enabled and self.kind == "yolo":
            if self.weights_path is None:
                raise ValueError("weights_path must be set when enabled=True and kind='yolo'")
            self.weights_path = Path(self.weights_path)
        return self


class CVConfig(BaseCfg):
    rods: list[RodDefinition] = Field(default_factory=list)

    translation: TranslationConfig = Field(default_factory=TranslationConfig)
    graycode: GraycodeConfig = Field(default_factory=GraycodeConfig)
    detection: ObjectDetectionConfig = Field(default_factory=ObjectDetectionConfig)

    # Plot / QC switches (legacy: plot_on, plot_corr_on etc.)
    qc_enabled: bool = True
    save_debug_images: bool = False
    plot_enabled: bool = False
    plot_corr_enabled: bool = False

    @model_validator(mode="after")
    def _validate_cross_fields(self):
        if not self.rods:
            raise ValueError("CVConfig.rods must contain at least one rod definition")

        # If graycode offsets provided, must match number of rods (common failure mode)
        if self.graycode.enabled and self.graycode.offsets_mid:
            if len(self.graycode.offsets_mid) != len(self.rods):
                raise ValueError(
                    f"graycode.offsets_mid length ({len(self.graycode.offsets_mid)}) "
                    f"must match number of rods ({len(self.rods)})"
                )
        return self


# -------------------------
# Acquisition / Storage (FDM)
# -------------------------

class StoragePolicy(BaseModel):
    store_raw_frames: bool = False
    raw_format: Literal["png", "jpg", "tiff"] = "png"
    store_annotated_preview: bool = True

    # Derived tables
    store_tables: bool = True
    table_format: Literal["parquet", "csv"] = "parquet"

    # Chunking / performance
    chunk_size_frames: int = Field(gt=0, default=500)

    # Integrity
    write_checksums: bool = True

    model_config = dict(extra="forbid")


class AcquisitionConfig(BaseCfg):
    mode: Literal["live", "offline"] = "live"

    # Live controls
    duration_s: Optional[float] = Field(default=None, gt=0)
    max_frames: Optional[int] = Field(default=None, gt=0)

    # Offline input
    offline_input_dir: Optional[Path] = None

    # Run identity / labeling
    project: str = Field(default="foosball_skill_sequencing")
    operator: Optional[str] = None
    experiment_label: Optional[str] = None

    # Output base dirs
    data_root: Path = Field(default=Path("data"))
    artifacts_root: Path = Field(default=Path("artifacts"))

    storage: StoragePolicy = Field(default_factory=StoragePolicy)

    model_config = dict(extra="forbid")

    @model_validator(mode="after")
    def _validate_mode(self):
        self.data_root = Path(self.data_root)
        self.artifacts_root = Path(self.artifacts_root)

        if self.mode == "offline":
            if self.offline_input_dir is None:
                raise ValueError("offline_input_dir must be set when mode='offline'")
            self.offline_input_dir = Path(self.offline_input_dir)
        return self


# -------------------------
# Top-level Experiment Config (single object passed around)
# -------------------------

class ExperimentConfig(BaseCfg):
    camera: CameraConfig
    calibration: CalibrationConfig
    cv: CVConfig
    acquisition: AcquisitionConfig

    @classmethod
    def from_yaml(cls, path: Path) -> "ExperimentConfig":
        obj = load_yaml(path)
        return cls.model_validate(obj)

    def to_frozen_snapshot_dict(self) -> dict[str, Any]:
        """Canonical JSON/YAML serializable snapshot (no runtime fields)."""
        return self.model_dump(mode="json", exclude_none=True)

    def save_snapshot_yaml(self, path: Path) -> None:
        save_yaml(self.to_frozen_snapshot_dict(), path)
