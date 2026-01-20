from pathlib import Path
import json

#### pfad in config (.json) abspeichern und zugreifen

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# CONFIG_DIR = PROJECT_ROOT / "configs"
config_path = PROJECT_ROOT / "configs" / "paths_local.json"

with config_path.open("r", encoding="utf-8") as f:
    cfg = json.load(f)

data_root = Path(cfg["local_repo_image"]["data_root"]) # Path(str)

raw = cfg["local_repo_image"]["data_root"]
# print("raw:", raw)
# print("repr:", repr(raw))
# print("exists:", Path(raw).exists())

runs_dir = data_root / cfg["local_repo_image"].get("runs_subdir", "runs")
runs_dir.mkdir(exist_ok=True) # runs_dir.mkdir(parents=True, exist_ok=True)
# print(runs_dir, runs_dir.exists())



# HIER Pfad-config-Objekt
# from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple, Literal
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator
from pathlib import Path
import numpy as np

# ----------------------------
# Helpers
# ----------------------------

def _to_np_float64_matrix(m: Sequence[Sequence[float]], shape: Tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(m, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr

def _to_np_float64_vector(v: Sequence[float], min_len: int, name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).reshape(-1)
    if arr.size < min_len:
        raise ValueError(f"{name} must have length >= {min_len}, got {arr.size}")
    return arr


# ----------------------------
# Core configs
# ----------------------------

class TableSetup(BaseModel):
    """Globale Setup-Parameter, die früher als Globals herumlagen."""
    model_config = ConfigDict(extra="forbid")

    rods: List[RodSetup] = Field(..., min_length=1)
    # häufige Legacy-Globals:
    stangen_namen_arr: Optional[List[str]] = Field(default=None, description="Legacy compatibility (optional)")
    x_lines: Optional[List[int]] = Field(default=None, description="Legacy compatibility (optional)")

    @model_validator(mode="after")
    def _sync_legacy_arrays(self):
        # Wenn rods gepflegt werden, können wir automatisch legacy-arrays befüllen
        if self.stangen_namen_arr is None:
            self.stangen_namen_arr = [r.name for r in self.rods]
        if self.x_lines is None:
            self.x_lines = [r.x_line for r in self.rods]
        if len(self.stangen_namen_arr) != len(self.x_lines):
            raise ValueError("stangen_namen_arr and x_lines must have same length")
        return self


class RodSetup(BaseModel):
    """Stangen-spezifische Parameter (pro idx_stange)."""
    model_config = ConfigDict(extra="forbid")

    name: str
    x_line: int = Field(..., ge=0, description="x-position (pixel) for this rod line")
    # Optional: weitere rod-spezifische Parameter, wenn Legacy das nutzt:
    # y_roi: Optional[Tuple[int,int]] = None
    # offsets: Optional[Dict[str,float]] = None



class GeometryCalibration(BaseModel):
    """Alles, was Block 1 (mapping) benötigt."""
    model_config = ConfigDict(extra="forbid")

    mtx: List[List[float]] = Field(..., description="3x3 camera matrix")
    dist: List[float] = Field(..., description="Distortion coefficients (k1,k2,p1,p2,k3,...)")
    H: List[List[float]] = Field(..., description="3x3 homography")
    output_size: Optional[Tuple[int, int]] = Field(
        default=None,
        description="(width, height) of mapped output; if None -> use input size"
    )

    @field_validator("mtx")
    @classmethod
    def _check_mtx(cls, v):
        _to_np_float64_matrix(v, (3, 3), "mtx")
        return v

    @field_validator("H")
    @classmethod
    def _check_H(cls, v):
        _to_np_float64_matrix(v, (3, 3), "H")
        return v

    @field_validator("dist")
    @classmethod
    def _check_dist(cls, v):
        _to_np_float64_vector(v, 4, "dist")  # mindestens k1,k2,p1,p2
        return v

    def mtx_np(self) -> np.ndarray:
        return _to_np_float64_matrix(self.mtx, (3, 3), "mtx")

    def dist_np(self) -> np.ndarray:
        return _to_np_float64_vector(self.dist, 4, "dist")

    def H_np(self) -> np.ndarray:
        return _to_np_float64_matrix(self.H, (3, 3), "H")

class AcquisitionConfig(BaseModel):
    """Block 2: Live vs Offline und Kamera-Parameter."""
    model_config = ConfigDict(extra="forbid")

    use_cam_on: bool = False
    offline_image_dir: Optional[str] = None

    # Live-Camera (nur falls genutzt)
    camera_serial: Optional[str] = None
    exposure_us: Optional[int] = None
    fps: Optional[float] = None

    # Stops/Timing
    enter_to_stop: bool = True
    perf_sleep_s: Optional[float] = None

class EstimationConfig(BaseModel):
    """Block 3: CV-Stange / run_cv Flags & Parameter."""
    model_config = ConfigDict(extra="forbid")

    corr_on: bool = True
    corr_interpolation_on: bool = True

    # Barcode / Korrelation
    barcode_pattern: Optional[List[float]] = Field(
        default=None,
        description="Referenzpattern für find_barcode (falls im Legacy als global gesetzt)"
    )

    # Phase/Graycode Parameter (nur Beispiele; setze nur, was dein Legacy wirklich nutzt)
    main_frequency_f: Optional[float] = Field(default=None, description="f for phase_of_main_frequenz")
    graycode_bits: Optional[int] = Field(default=None, description="Anzahl Bits im Graycode, falls benötigt")

    # Debug/Plot innerhalb Block 3 (besser minimal halten)
    debug_on: bool = False
    save_img_messpunkte: bool = False

class OutputConfig(BaseModel):
    """Block 4: CSV, Plots, Bildspeicherung."""
    model_config = ConfigDict(extra="forbid")

    out_dir: str = "outputs"
    save_messergebnisse: bool = True
    plot_on: bool = False

    save_img: bool = False
    save_img_dir: Optional[str] = None

    save_img_messpunkte: bool = False
    save_img_messpunkte_dir: Optional[str] = None

    # Dateinamen / CSV
    csv_separator: str = ","
    csv_encoding: str = "utf-8"


class RunConfig(BaseModel):
    """Top-Level: eine JSON, die alles enthält."""
    model_config = ConfigDict(extra="forbid")

    calibration: GeometryCalibration
    table: TableSetup
    estimation: EstimationConfig = Field(default_factory=EstimationConfig)
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    # optional: freie Metadaten (für Provenienz), ohne dass Validierung blockiert
    meta: Dict[str, Any] = Field(default_factory=dict)


def load_cfg_json(path: str | Path) -> RunConfig:
    path = Path(path).expanduser().resolve()
    data = path.read_text(encoding="utf-8")
    return RunConfig.model_validate_json(data)


def save_cfg_json(cfg: RunConfig, path: str | Path) -> None:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cfg.model_dump_json(indent=2), encoding="utf-8")