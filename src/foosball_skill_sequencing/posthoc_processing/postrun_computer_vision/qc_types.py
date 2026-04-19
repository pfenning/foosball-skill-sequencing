from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class LiveQcConfig:
    """
    Konfiguration für post-hoc QC. Für Pfade, artifacts, Ergebniss schreiben...usw
    """
    artifacts_root: Path = Path("artifacts")
    registry_relpath: Path = Path("registry/active_calibration_pointer.json")  # in .io.py benutzt, zeigt auf aktive Kalibrierung

    # RAW-Chunks Layout (relativ zum run_dir)
    raw_chunks_relpath: Path = Path("raw_chunks")  # Ordnername innerhalb von run-Ordner, enthält die Frames
    metadata_relpath: Path = Path("metadata")  # Ordnername innerhalb von run-Ordner, enthalt CV Outputs

    #TODO
    # Welche Frames werden geprüft? (Indices über den gesamten Run; wird intern auf existierende Frames gemappt)
    sample_n_frames: int = 1  # robust (Median/Std), trotzdem schnell  # sagt, WIE VIELE frames aus run ausgewertet werden!
    sample_strategy: str = "uniform"  # "uniform" | "head" | "tail"  # WIE werden diese frames ausgewertet

    # CV ROI, identisch zu config
    line_width_px: int = 10  # falls nicht aus calibration arrays vorhanden  # ROI-Breite für die Stangenlinien (Stripe um x_line, über den gemittelt wird).

    # Output
    write_json: bool = True
    write_csv: bool = True
    out_basename: str = "post_cv_results"






# @dataclass(frozen=True)
# class RodFrameQc:
#     rod_index: int  # entspricht x_lines Reihenfolge
#     frame_index_global: int  # index über den gesamten run
#     corr_pos_int: float  # translation peak (px), subpixel Korrelationspeak (Translation) # pos_int = argmax(corr) (+delta) mit delta=Parabelinterpolation
#     y_trans_px: float  # pos_int + o_c
#     y_trans_mm: float  # y_trans in mm umgerechnet
#     angle_combined_deg: float
#     angle_gray_corr_deg: float
#     angle_gray_cut_corr_deg: float
#     phase_corrected_deg: float

@dataclass(frozen=True)
class RodFrameQc:
    rod_index: int  # entspricht x_lines Reihenfolge
    frame_index: int  # index über den gesamten run
    y_trans_px: float  # pos_int + o_c
    gray_code: float
    angle_gray: float
    gray_code_cut: float
    angle_gray_cut: float
    phase_scaled: float
    phase_corrected: float
    angle_combined: float
    angle_comb_unwrapped: float
    angle_zero_calib: float
    angle_comb_calib: float
    angle_comb_calib_unwrapped: float



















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
    # per_rod_summary: List[RodSummaryQc]
    notes: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Paths serialisierbar machen
        d["run_dir"] = str(self.run_dir)
        d["arrays_dir"] = str(self.arrays_dir)
        return d
