"""
Rod detection for raw BayerRG8 foosball camera frames.

Two interfaces are provided:

``detect_live_rods``
    Processes exactly one BayerRG8 frame. The caller supplies already opened
    per-rod recorders so angular unwrapping remains continuous across repeated
    live calls.

``detect_rods``
    Processes a complete iterable/sequence of stored BayerRG8 frames. It loads
    the CV configuration once, opens the recorders once and keeps the unwrap
    state across the entire sequence. This is the intended interface for the
    offline processing pipeline and stored NumPy chunks.

``utilities/algorithms_transl_rot.py`` remains mathematically unchanged.
Translation is returned both in pixels and millimetres. Angles remain degrees.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import WorldScaling
from src.foosball_skill_sequencing.v2_image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    CV_LOG_HEADER,
    PerRodPerFrame_Recorder,
    QcCvParams,
    RodAngleZeroCalibration,
    estimate_and_log,
)
from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_gray,
)


ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)

ROD_INDICES = (
    1,
    2,
    3,
    4,
)


def load_cv_config(
    config_path: str | Path,
) -> tuple[QcCvParams, np.ndarray, int]:
    """Load parameters required by ``algorithms_transl_rot.py``."""

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(
            f"CV config not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"CV config must contain a YAML mapping: {config_path}"
        )

    ref_marker = np.asarray(
        config["ref_marker"],
        dtype=np.float32,
    ).reshape(-1)

    o_m_list_mid = np.asarray(
        config["o_m_list_mid"],
        dtype=np.float32,
    ).reshape(-1)

    line_width_px = int(
        config.get("line_width", 10)
    )

    defaults = QcCvParams()

    params = QcCvParams(
        o_c=float(config.get("o_c", 40.0)),
        n_b=int(config.get("n_b", 3)),
        n_ph=int(config.get("n_ph", 5)),
        s_m=float(config.get("s_m_all", 13.0)),
        o_m_list_mid=o_m_list_mid,
        d_y_phase=int(config.get("d_y_phasenmessung", 3)),
        d_x_phase=int(config.get("d_x_phasenmessung", 20)),
        T_s_1=float(config.get("T_s_1", 16.0)),
        phase_shift=float(config.get("phase_shift", defaults.phase_shift)),
        dft_correction_amp=float(
            config.get("dft_correction_amp", defaults.dft_correction_amp)
        ),
        dft_correction_phase=float(
            config.get("dft_correction_phase", defaults.dft_correction_phase)
        ),
    )

    return params, ref_marker, line_width_px


def open_rod_recorders(
    output_dir: Path,
    run_id: str,
) -> dict[int, PerRodPerFrame_Recorder]:
    """Open one persistent recorder per processed rod."""

    log_dir = Path(output_dir) / "rod_cv_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    recorders: dict[int, PerRodPerFrame_Recorder] = {}

    for rod_name, rod_index in zip(ROD_NAMES, ROD_INDICES):
        log_path = (
            log_dir
            / f"{run_id}_{rod_name}_cv_log.csv"
        )
        recorders[rod_index] = PerRodPerFrame_Recorder(
            log_path,
            header=CV_LOG_HEADER,
        )

    return recorders


def _prepare_rod_calibration(
    *,
    x_lines: np.ndarray,
    angle_zero_deg: np.ndarray,
) -> tuple[np.ndarray, AngleZeroPerRod]:
    """Validate x-lines and build the four rod zero-angle objects."""

    x_lines = np.asarray(
        x_lines,
        dtype=np.int32,
    ).reshape(-1)

    if x_lines.size != 5:
        raise ValueError(
            "Expected exactly five x_lines from camera calibration, "
            f"got {x_lines.size}."
        )

    # x_lines[0] belongs to bar_1_w and is intentionally ignored.
    used_x_lines = x_lines[1:5]

    angle_zero_deg = np.asarray(
        angle_zero_deg,
        dtype=np.float64,
    ).reshape(-1)

    if angle_zero_deg.size != 4:
        raise ValueError(
            "angle_zero_deg must contain exactly four values."
        )

    angle_zero_calibration = AngleZeroPerRod(
        rods={
            rod_index: RodAngleZeroCalibration(
                angle_zero_deg=float(angle_zero_deg[i])
            )
            for i, rod_index in enumerate(ROD_INDICES)
        }
    )

    return used_x_lines, angle_zero_calibration


def detect_live_rods(
    raw_frame_bayer: np.ndarray,
    *,
    combined_map: np.ndarray,
    used_x_lines: np.ndarray,
    angle_zero_calibration: AngleZeroPerRod,
    params: QcCvParams,
    ref_marker: np.ndarray,
    line_width_px: int,
    recorders: dict[int, PerRodPerFrame_Recorder],
    world_scaling: WorldScaling,
    frame_index: int,
    run_id: str,
) -> list[dict]:
    """Detect all four rods in one raw BayerRG8 frame.

    This function does not open or close recorders. Therefore repeated calls
    preserve the recorder's angular-unwrapping state.
    """

    frame_gray = bayer_rg8_to_gray(
        raw_frame_bayer
    )

    calibrated_frame = cv2.remap(
        frame_gray,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    # Existing rod CV expects float32 grayscale values.
    frame_gray_float = calibrated_frame.astype(
        np.float32
    )

    rod_results: list[dict] = []

    for rod_name, rod_index, x_line in zip(
        ROD_NAMES,
        ROD_INDICES,
        used_x_lines,
    ):
        outputs, row = estimate_and_log(
            recorders[rod_index],
            run_id=run_id,
            frame_idx=int(frame_index),
            img_gray=frame_gray_float,
            x_line=int(x_line),
            line_width=int(line_width_px),
            ref_marker=ref_marker,
            rod_index=int(rod_index),
            params=params,
            angle_zero_deg=angle_zero_calibration,
        )

        (
            pos_int_px,
            angle_combined,
            phase_corrected,
            y_trans_px,
        ) = outputs

        y_trans_mm = (
            world_scaling.rod_y_px_to_mm(
                float(y_trans_px),
                rod_name=rod_name,
            )
        )

        rod_results.append(
            {
                "rod_name": rod_name,
                "rod_index": int(rod_index),
                "x_line_px": int(x_line),
                "pos_int_px": float(pos_int_px),
                "y_trans_px": float(y_trans_px),
                "y_trans_mm": float(y_trans_mm),
                "angle_combined_deg": float(angle_combined),
                "phase_corrected": float(phase_corrected),
                "angle_zero_deg": float(row["angle_zero_deg"]),
                "angle_calibrated_deg": float(row["angle_comb_calib"]),
                "angle_calibrated_unwrapped_deg": float(
                    row["angle_comb_calib_unwrapped"]
                ),
                "cv_values": dict(row),
            }
        )

    return rod_results


def detect_rods(
    raw_frames_bayer: Iterable[np.ndarray],
    *,
    combined_map: np.ndarray,
    x_lines: np.ndarray,
    angle_zero_deg: np.ndarray,
    cv_config_path: str | Path,
    output_dir: str | Path,
    world_scaling: WorldScaling,
    run_id: str,
    start_frame_index: int = 0,
) -> list[dict]:
    """Detect rods over a complete stored BayerRG8 frame sequence.

    The function opens recorder state once for the complete sequence, so angle
    unwrapping remains continuous across all supplied frames (including frames
    yielded from several NumPy chunks).

    Returns one dictionary per frame with a ``rods`` list containing the four
    detected rod states.
    """

    params, ref_marker, line_width_px = load_cv_config(
        cv_config_path
    )

    used_x_lines, angle_zero_calibration = _prepare_rod_calibration(
        x_lines=x_lines,
        angle_zero_deg=angle_zero_deg,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    recorders = open_rod_recorders(
        output_dir=output_dir,
        run_id=run_id,
    )

    results: list[dict] = []

    try:
        for offset, raw_frame in enumerate(raw_frames_bayer):
            frame_index = int(start_frame_index + offset)

            rods = detect_live_rods(
                raw_frame,
                combined_map=combined_map,
                used_x_lines=used_x_lines,
                angle_zero_calibration=angle_zero_calibration,
                params=params,
                ref_marker=ref_marker,
                line_width_px=line_width_px,
                recorders=recorders,
                world_scaling=world_scaling,
                frame_index=frame_index,
                run_id=run_id,
            )

            results.append(
                {
                    "frame_index": frame_index,
                    "rods": rods,
                }
            )

    finally:
        for recorder in recorders.values():
            recorder.close()

    return results


def main() -> int:
    """CLI example for one stored BayerRG8 image."""

    parser = argparse.ArgumentParser(
        description="Run rod detection on one BayerRG8 camera image."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--combined-map", type=Path, required=True)
    parser.add_argument("--x-lines", type=Path, required=True)
    parser.add_argument("--angle-zero", type=Path, required=True)
    parser.add_argument("--cv-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frame-index", type=int, default=0)
    args = parser.parse_args()

    raw_frame = cv2.imread(
        str(args.image),
        cv2.IMREAD_UNCHANGED,
    )
    if raw_frame is None:
        raise FileNotFoundError(
            f"Could not read image: {args.image}"
        )

    combined_map = np.load(args.combined_map, allow_pickle=False)
    x_lines = np.load(args.x_lines, allow_pickle=False)
    angle_zero_deg = np.load(args.angle_zero, allow_pickle=False)
    world_scaling = get_world_cs_scaling_factors()

    results = detect_rods(
        [raw_frame],
        combined_map=combined_map,
        x_lines=x_lines,
        angle_zero_deg=angle_zero_deg,
        cv_config_path=args.cv_config,
        output_dir=args.output_dir,
        world_scaling=world_scaling,
        run_id=args.image.stem,
        start_frame_index=args.frame_index,
    )

    print("\nRod detection:")
    for rod in results[0]["rods"]:
        print(
            f"  {rod['rod_name']:8s} | "
            f"y={rod['y_trans_px']:8.3f} px / "
            f"{rod['y_trans_mm']:8.3f} mm | "
            f"angle={rod['angle_calibrated_deg']:8.3f} deg"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())