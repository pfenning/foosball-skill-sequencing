"""
Rod detection for raw BayerRG8 foosball camera frames.

Two interfaces are provided:
``detect_live_rods``
    Process exactly one BayerRG8 frame. The caller supplies already opened per-rod recorders so that angular unwrapping remains continuous across repeated live calls.
``detect_rods``
    Process a complete iterable of stored BayerRG8 frames. The CV configuration is loaded once, recorders are opened once, and the     unwrapping state is preserved across the complete frame sequence.

``utilities/algorithms_transl_rot.py`` contains the underlying translation and rotation estimation. Translation results are returned in both pixels and millimetres, while angular values remain in degrees.
"""

import argparse
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import yaml

from src.foosball_skill_sequencing.utilities.reading_world_scaling import WorldScaling
from src.foosball_skill_sequencing.image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    CV_LOG_HEADER,
    PerRodPerFrame_Recorder,
    QcCvParams,
    RodAngleZeroCalibration,
    estimate_and_log,
)
from src.foosball_skill_sequencing.image_detection.utilities.image_preprocessing import (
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
    """
    Load the computer-vision parameters required for rod state estimation.

    :param config_path: Path to the CV configuration YAML file.

    :return tuple[QcCvParams, np.ndarray, int]: Parsed CV parameters, translation reference marker, and rod-line width in pixels.
    """

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"CV config not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(f"CV config must contain a YAML mapping: {config_path}")

    ref_marker = np.asarray(config["ref_marker"],dtype=np.float32).reshape(-1)
    o_m_list_mid = np.asarray(config["o_m_list_mid"],dtype=np.float32).reshape(-1)
    line_width_px = int(config.get("line_width", 10))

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
        dft_correction_amp=float(config.get("dft_correction_amp", defaults.dft_correction_amp)),
        dft_correction_phase=float(config.get("dft_correction_phase", defaults.dft_correction_phase)),
    )

    return params, ref_marker, line_width_px


def open_rod_recorders(
    output_dir: Path,
    run_id: str,
) -> dict[int, PerRodPerFrame_Recorder]:
    """
    Open one persistent computer-vision recorder for each processed rod.

    :param output_dir: Base directory for rod computer-vision logs.
    :param run_id: Acquisition run identifier.

    :return dict[int, PerRodPerFrame_Recorder]: Recorder instances indexed by rod index.
    """

    log_dir = Path(output_dir) / "rod_cv_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    recorders: dict[int, PerRodPerFrame_Recorder] = {}

    for rod_name, rod_index in zip(ROD_NAMES, ROD_INDICES):
        log_path = (log_dir / f"{run_id}_{rod_name}_cv_log.csv")
        recorders[rod_index] = PerRodPerFrame_Recorder(log_path,header=CV_LOG_HEADER)

    return recorders


def _prepare_rod_calibration(
    *,
    x_lines: np.ndarray,
    angle_zero_deg: np.ndarray,
) -> tuple[np.ndarray, AngleZeroPerRod]:
    """
    Validate the rod calibration arrays and construct zero-angle calibrations.

    :param x_lines: Rod centerline positions obtained from camera calibration.
    :param angle_zero_deg: Angular zero values of the four processed rods.

    :return tuple[np.ndarray, AngleZeroPerRod]: Centerline positions of the four processed rods and their zero-angle calibration objects.
    """

    x_lines = np.asarray(x_lines,dtype=np.int32,).reshape(-1)

    if x_lines.size != 5:
        raise ValueError(f"Expected exactly five x_lines from camera calibration, got {x_lines.size}.")

    # The first calibrated line belongs to bar_1_w and is not processed here.
    used_x_lines = x_lines[1:5]

    angle_zero_deg = np.asarray(angle_zero_deg,dtype=np.float64).reshape(-1)

    if angle_zero_deg.size != 4:
        raise ValueError("angle_zero_deg must contain exactly four values.")

    angle_zero_calibration = AngleZeroPerRod(
        rods={rod_index: RodAngleZeroCalibration(angle_zero_deg=float(angle_zero_deg[i])) for i, rod_index in enumerate(ROD_INDICES)}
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
    """
    Detect the state of all four processed rods in one BayerRG8 frame.

    The function does not open or close recorders. Reusing the same recorder instances across repeated calls therefore preserves the angular
    unwrapping state.

    :param raw_frame_bayer: Raw BayerRG8 camera frame.
    :param combined_map: Geometric camera-calibration map.
    :param used_x_lines: Horizontal image positions of the four processed rods.
    :param angle_zero_calibration: Rod-specific angular zero calibrations.
    :param params: Computer-vision parameters.
    :param ref_marker: Reference marker used for translation estimation.
    :param line_width_px: Width of the rod image stripe in pixels.
    :param recorders: Persistent per-rod computer-vision recorders.
    :param world_scaling: Pixel-to-millimetre world-scaling calibration.
    :param frame_index: Index of the processed frame within the run.
    :param run_id: Acquisition run identifier.

    :return list[dict]: State-estimation results of the four processed rods.
    """

    frame_gray = bayer_rg8_to_gray(raw_frame_bayer)

    calibrated_frame = cv2.remap(frame_gray,combined_map,None,cv2.INTER_LINEAR)

    # The existing rod-state estimation operates on float32 grayscale data.
    frame_gray_float = calibrated_frame.astype(np.float32)

    rod_results: list[dict] = []

    for rod_name, rod_index, x_line in zip(ROD_NAMES,ROD_INDICES,used_x_lines):
        outputs, row = estimate_and_log(recorders[rod_index],
                                        run_id=run_id,
                                        frame_idx=int(frame_index),
                                        img_gray=frame_gray_float,
                                        x_line=int(x_line),
                                        line_width=int(line_width_px),
                                        ref_marker=ref_marker,
                                        rod_index=int(rod_index),
                                        params=params,
                                        angle_zero_deg=angle_zero_calibration
                                        )

        pos_int_px,angle_combined,phase_corrected,y_trans_px, = outputs

        y_trans_mm = world_scaling.rod_y_px_to_mm(float(y_trans_px),rod_name=rod_name)

        rod_results.append({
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
    """
    Detect rod states over a complete BayerRG8 frame sequence.

    Computer-vision configuration and recorder state are initialized once for the complete sequence. Angular unwrapping therefore remains continuous across all supplied frames, including frames originating from multiple NumPy chunks.

    :param raw_frames_bayer: Iterable of raw BayerRG8 frames.
    :param combined_map: Geometric camera-calibration map.
    :param x_lines: Rod centerline positions obtained from camera calibration.
    :param angle_zero_deg: Angular zero values of the four processed rods.
    :param cv_config_path: Path to the rod computer-vision configuration file.
    :param output_dir: Directory used for per-rod computer-vision logs.
    :param world_scaling: Pixel-to-millimetre world-scaling calibration.
    :param run_id: Acquisition run identifier.
    :param start_frame_index: Frame index assigned to the first supplied frame.

    :return list[dict]: One dictionary per frame containing the four detected rod states.
    """

    params, ref_marker, line_width_px = load_cv_config(cv_config_path)

    used_x_lines, angle_zero_calibration = _prepare_rod_calibration(x_lines=x_lines,angle_zero_deg=angle_zero_deg)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    recorders = open_rod_recorders(output_dir=output_dir,run_id=run_id)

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
    """
    Run rod detection on one stored BayerRG8 image from the command line.

    :return int: Process exit code.
    """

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

    raw_frame = cv2.imread(str(args.image),cv2.IMREAD_UNCHANGED)
    if raw_frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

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