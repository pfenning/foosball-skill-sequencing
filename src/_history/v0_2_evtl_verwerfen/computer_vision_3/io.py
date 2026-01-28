from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import csv
import yaml

from .pipeline import FrameResult


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_config_snapshot(dst: Path, cfg_obj) -> None:
    with dst.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_obj.model_dump(), f, sort_keys=False)


def write_calibration_ref(dst: Path, calib_run_dir: Path) -> None:
    with dst.open("w", encoding="utf-8") as f:
        yaml.safe_dump({"calibration_run_dir": str(calib_run_dir)}, f, sort_keys=False)


def write_results_csv(csv_path: Path, results: Iterable[FrameResult]) -> None:
    """
    Flaches Schema: pro Frame×Rod eine Zeile + Ball-Spalten.
    """
    header = [
        "frame_idx", "timestamp",
        "rod_name", "y_trans_px", "angle_deg", "angle_gray_deg", "angle_gray_cut_deg",
        "ball_present", "ball_x_c", "ball_y_c", "ball_w", "ball_h", "ball_conf",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fr in results:
            b = fr.ball
            for rr in fr.rods:
                w.writerow([
                    fr.frame_idx, fr.timestamp,
                    rr.rod_name, rr.y_trans_px, rr.angle_deg, rr.angle_gray_deg, rr.angle_gray_cut_deg,
                    b.present, b.x_c, b.y_c, b.w, b.h, b.conf,
                ])
