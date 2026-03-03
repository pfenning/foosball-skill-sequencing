from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2  # type: ignore

from foosball_skill_sequencing.acquisition.postrun_computer_vision.algorithms_transl_rot import (
    QcCvParams,
    estimate_translation_and_rotation,
)
from foosball_skill_sequencing.acquisition.postrun_computer_vision.io import (
    load_calibration_arrays,
)
from foosball_skill_sequencing.common.registry import read_active_calibration_pointer

from .io import save_rod_calibration
from .types import RodRangeCalibrationProduct


def _utc_timestamp_id(prefix: str = "calib_rod") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"{prefix}_{ts}"


def _wrap_360(deg: float) -> float:
    return float(deg % 360.0)


def _circular_mean_deg(values_deg: List[float]) -> float:
    """Kreisförmiges Mittel (0..360) für Winkel in Grad."""
    if not values_deg:
        return 0.0
    ang = np.deg2rad(np.asarray(values_deg, dtype=np.float64))
    s = float(np.mean(np.sin(ang)))
    c = float(np.mean(np.cos(ang)))
    return _wrap_360(math.degrees(math.atan2(s, c)))


def _load_cv_config_yaml(repo_root: Path) -> Dict:
    cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
    return cfg


def _build_cv_params(cfg: Dict, *, n_rods: int) -> Tuple[QcCvParams, np.ndarray, int]:
    for k in ("ref_marker", "o_m_list_mid"):
        if k not in cfg:
            raise KeyError(f"cv_config.yaml missing required key: {k}")

    ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
    o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
    if o_m_list_mid.shape[0] != n_rods:
        raise ValueError(f"o_m_list_mid has {o_m_list_mid.shape[0]} but expected n_rods={n_rods}")

    line_width_px = int(cfg.get("line_width", 10))

    params = QcCvParams(
        o_c=float(cfg.get("o_c", 40.0)),
        n_b=int(cfg.get("n_b", 3)),
        n_ph=int(cfg.get("n_ph", 5)),
        s_m=float(cfg.get("s_m_all", 13.0)),
        o_m_list_mid=o_m_list_mid,
        d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
        d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
        T_s_1=float(cfg.get("T_s_1", 16.0)),
        phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
        dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
        dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
    )
    return params, ref_marker, line_width_px


def _rod_mm_ranges_for_5_rods() -> Tuple[np.ndarray, np.ndarray]:
    """Erzeugt y_min_mm/y_max_mm arrays der Länge 5 entsprechend der gewünschten Rod-Reihenfolge."""
    # Weltkoordinaten (mm) je Bar-Typ
    ranges = {
        "bar_1": (-118.5, 118.5),
        "bar_2": (-182.5, 182.5),
        "bar_3": (-116.0, 116.0),
        "bar_5": (-57.5, 57.5),
    }
    # idx0=bar_1, idx1=bar_3, idx2=bar_5, idx3=bar_2, idx4=bar_1
    order = ["bar_1", "bar_3", "bar_5", "bar_2", "bar_1"]
    y_min = np.asarray([ranges[k][0] for k in order], dtype=np.float32)
    y_max = np.asarray([ranges[k][1] for k in order], dtype=np.float32)
    return y_min, y_max


def run_rod_range_calibration(
    *,
    repo_root: Path,
    calibration_base_dir: Path,
    rod_calib_id: Optional[str] = None,
    make_active: bool = True,
) -> RodRangeCalibrationProduct:
    """Berechnet Rod-Translation-Range (y_px -> y_mm) und Nullwinkel pro Rod.

    Erwartete Dateien (raw frames) in calibration_base_dir:
      - rod_<rod_idx>_min.png
      - rod_<rod_idx>_max.png
    mit rod_idx in {0..4}.
    """
    repo_root = Path(repo_root)
    calibration_base_dir = Path(calibration_base_dir)
    rod_calib_id = rod_calib_id or _utc_timestamp_id()

    # --- aktives Kamera-Kalib-ID ---
    ptr = read_active_calibration_pointer()
    if ptr is None or not ptr.camera_calib_id:
        raise FileNotFoundError(
            "Keine aktive Kamera-Kalibrierung gesetzt. "
            "Erwarte artifacts/registry/active_calibration_pointer.json mit camera_calib_id."
        )
    camera_calib_id = str(ptr.camera_calib_id)

    # --- Kamera-Kalibrierungsarrays (combined_map + x_lines) ---
    arrays = load_calibration_arrays(repo_root / "artifacts", camera_calib_id)
    if "combined_map" not in arrays:
        raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
    if "x_lines" not in arrays:
        raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")
    combined_map = np.asarray(arrays["combined_map"])
    x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
    n_rods = int(x_lines.shape[0])
    if n_rods != 5:
        raise ValueError(f"Expected x_lines length 5 (rods), got {n_rods}")

    # --- CV params (ref_marker, o_m_list_mid, etc.) ---
    cv_cfg = _load_cv_config_yaml(repo_root)
    params, ref_marker, line_width_px = _build_cv_params(cv_cfg, n_rods=n_rods)

    # --- erwartete mm-Ranges (Weltkoordinaten) ---
    y_min_mm, y_max_mm = _rod_mm_ranges_for_5_rods()

    # --- pro Rod: min/max messen ---
    y_min_px = np.zeros((n_rods,), dtype=np.float32)
    y_max_px = np.zeros((n_rods,), dtype=np.float32)
    angle_zero_deg = np.zeros((n_rods,), dtype=np.float32)

    interp = cv2.INTER_LINEAR

    for r in range(n_rods):
        p_min = calibration_base_dir / f"rod_{r}_min.png"
        p_max = calibration_base_dir / f"rod_{r}_max.png"
        if not p_min.exists():
            raise FileNotFoundError(f"Missing calibration image: {p_min}")
        if not p_max.exists():
            raise FileNotFoundError(f"Missing calibration image: {p_max}")

        img_min_raw = cv2.imread(str(p_min), cv2.IMREAD_UNCHANGED)
        img_max_raw = cv2.imread(str(p_max), cv2.IMREAD_UNCHANGED)
        if img_min_raw is None or img_max_raw is None:
            raise RuntimeError(f"Failed to read PNG(s): {p_min} / {p_max}")

        # Remap (undistort+homography)
        img_min_cal = cv2.remap(np.ascontiguousarray(img_min_raw), combined_map, None, interp)
        img_max_cal = cv2.remap(np.ascontiguousarray(img_max_raw), combined_map, None, interp)

        # algorithms expects float32 grayscale 2D
        img_min_gray = img_min_cal.astype(np.float32)
        img_max_gray = img_max_cal.astype(np.float32)

        out_min, dbg_min = estimate_translation_and_rotation(
            img_min_gray,
            x_line=int(x_lines[r]),
            line_width=int(line_width_px),
            ref_marker=ref_marker,
            rod_index=int(r),
            params=params,
            y_trans_hint=0.0,
            y_mm_calib=None,
            clamp_mm=False,
            return_cv_logging=True,
        )
        out_max, dbg_max = estimate_translation_and_rotation(
            img_max_gray,
            x_line=int(x_lines[r]),
            line_width=int(line_width_px),
            ref_marker=ref_marker,
            rod_index=int(r),
            params=params,
            y_trans_hint=0.0,
            y_mm_calib=None,
            clamp_mm=False,
            return_cv_logging=True,
        )

        # y_trans_px ist im dbg bereits inkl. o_c
        y_min_px[r] = float(dbg_min["y_trans"])
        y_max_px[r] = float(dbg_max["y_trans"])

        # Nullwinkel: Kreis-Mittel aus min/max (robust gegen wrap)
        angle_zero_deg[r] = float(_circular_mean_deg([float(out_min[1]), float(out_max[1])]))

        if not np.isfinite(y_min_px[r]) or not np.isfinite(y_max_px[r]):
            raise ValueError(f"Non-finite y_px for rod {r}: {y_min_px[r]} / {y_max_px[r]}")

        if abs(float(y_max_px[r]) - float(y_min_px[r])) < 1e-6:
            raise ValueError(f"Degenerate y-range for rod {r}: y_max_px ~= y_min_px")

    # --- Persist artifact ---
    root = save_rod_calibration(
        rod_calib_id=rod_calib_id,
        y_min_px=y_min_px,
        y_max_px=y_max_px,
        y_min_mm=y_min_mm,
        y_max_mm=y_max_mm,
        angle_zero_deg=angle_zero_deg,
        camera_calib_id=camera_calib_id,
        artifacts_root=repo_root / "artifacts",
    )

    # optional: pointer update erfolgt im Script (bewusst nicht hier, um side effects zu trennen)
    return RodRangeCalibrationProduct(
        rod_calib_id=str(rod_calib_id),
        artifacts_dir=root,
        y_min_px=[float(x) for x in y_min_px.tolist()],
        y_max_px=[float(x) for x in y_max_px.tolist()],
        y_min_mm=[float(x) for x in y_min_mm.tolist()],
        y_max_mm=[float(x) for x in y_max_mm.tolist()],
        angle_zero_deg=[float(x) for x in angle_zero_deg.tolist()],
        camera_calib_id=camera_calib_id,
    )
