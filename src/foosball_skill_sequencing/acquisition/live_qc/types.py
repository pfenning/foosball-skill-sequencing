from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class LiveQcConfig:
    """
    Konfiguration für post-hoc QC.
    """
    artifacts_root: Path = Path("artifacts")
    registry_relpath: Path = Path("registry/active_calibration_pointer.json")

    # RAW-Chunks Layout (relativ zum run_dir)
    raw_chunks_relpath: Path = Path("raw_chunks")
    metadata_relpath: Path = Path("metadata")

    # Welche Frames werden geprüft? (Indices über den gesamten Run; wird intern auf existierende Frames gemappt)
    sample_n_frames: int = 25  # robust (Median/Std), trotzdem schnell
    sample_strategy: str = "uniform"  # "uniform" | "head" | "tail"

    # CV ROI
    line_width_px: int = 9  # falls nicht aus calibration arrays vorhanden

    # Output
    write_json: bool = True
    write_csv: bool = True
    out_basename: str = "qc_results"


@dataclass(frozen=True)
class RodFrameQc:
    rod_index: int
    frame_index_global: int
    corr_pos_int: float
    y_trans_px: float
    y_trans_mm: float
    angle_combined_deg: float
    angle_gray_corr_deg: float
    angle_gray_cut_corr_deg: float
    phase_corrected_deg: float


@dataclass(frozen=True)
class RodSummaryQc:
    rod_index: int
    n: int
    y_trans_median_px: float
    y_trans_std_px: float
    angle_median_deg: float
    angle_std_deg: float


@dataclass(frozen=True)
class LiveQcResult:
    calib_id: str
    run_dir: Path
    arrays_dir: Path
    per_frame: List[RodFrameQc]
    per_rod_summary: List[RodSummaryQc]
    notes: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Paths serialisierbar machen
        d["run_dir"] = str(self.run_dir)
        d["arrays_dir"] = str(self.arrays_dir)
        return d
