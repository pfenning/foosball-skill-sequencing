
from typing import List, Literal, Optional
from pathlib import Path
from pydantic import BaseModel, ConfigDict


class RefMarkerCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    values: List[float]
    dtype: str = "float64"


class RodCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rod_name: str
    x_line_index: int
    line_width_px: int
    o_m_mid_px: float


class TranslationCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    method: Literal["cross_correlation"]
    corr_interpolation: bool = True
    o_c_px: float = 40.0


class GraycodeCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    n_bits_graycode: int = 3
    n_bits_phasecode: int = 5
    s_m_px: int = 13
    d_y_phase_px: int = 3
    d_x_phase_px: int = 20
    T_s_1_px: int = 16
    phase_shift: float = 3.7197203970856743
    wrap_min: float = -8.0
    wrap_max: float = 8.0


class CvRodsAndMarkersCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    name: str
    ref_marker: RefMarkerCfg
    rods: List[RodCfg]
    translation: TranslationCfg
    graycode: GraycodeCfg
    qc_enabled: bool = True


class DetectionCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    enabled: bool
    kind: Literal["legacy_object_detector", "none"] = "none"
    object_detection: Optional[dict] = None


class IoCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str

    # Dokumentation / Outputs
    save_arrays: bool = True

    save_frame_by_frame_docs: bool = True
    docs_every_n: int = 1

    save_processed_frames: bool = False
    save_summary_json: bool = True

    # Lokale CV-Registry/Previews
    write_local_registry: bool = True
    write_local_previews: bool = True
    local_preview_jpeg_quality: int = 70
    local_preview_max_width: int = 1280


class ActiveCvCfg(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str = "1.0.0"
    cv_config: str
    detection_config: str
    io_config: str


def load_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_cv_configs(config_dir: Path) -> tuple[CvRodsAndMarkersCfg, DetectionCfg, IoCfg]:
    active = ActiveCvCfg(**load_yaml(config_dir / "active.yaml"))
    rods = CvRodsAndMarkersCfg(**load_yaml(config_dir / active.cv_config))
    det = DetectionCfg(**load_yaml(config_dir / active.detection_config))
    io = IoCfg(**load_yaml(config_dir / active.io_config))
    return rods, det, io
