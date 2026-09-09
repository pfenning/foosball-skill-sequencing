"""
Run automated in-session quality control for one stored foosball acquisition.

Input: Persisted raw BayerRG8 NumPy chunks and the corresponding frame-mapping CSV.

Output:
    - ball-detection CSV,
    - rod-detection CSV,
    - detailed per-rod CV logs,
    - combined in-session QC visualization,
    - periodically sampled uncalibrated frames.
"""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from src.foosball_skill_sequencing.image_detection.v2_ball_detection import (
    ColorBallDetector,
    detect_ball,
)

from src.foosball_skill_sequencing.image_detection.v2_rod_detection import (
    ROD_INDICES,
    ROD_NAMES,
    load_cv_config,
    open_rod_recorders,
)

from src.foosball_skill_sequencing.image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    RodAngleZeroCalibration,
    estimate_and_log,
)

from src.foosball_skill_sequencing.image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)

from src.foosball_skill_sequencing.utilities.reading_world_scaling import (
    load_world_scaling,
)

from .qc_utils import (
    SAMPLED_FRAME_INTERVAL,
    analyze_frame_drops,
    find_chunk_paths,
    plot_ball_position,
    plot_rods,
    save_sampled_frame,
    verify_raw_chunks,
    write_rod_start_positions,
    plot_in_session_qc,
)


BALL_FIELDS = (
    "frame_idx",
    "chunk_id",
    "index_in_chunk",
    "detected",
    "x_px",
    "y_px",
    "x_mm",
    "y_mm",
    "width_px",
    "height_px",
    "confidence",
    "error",
)


ROD_FIELDS = (
    "frame_idx",
    "rod_name",
    "rod_index",
    "x_line_px",
    "pos_int_px",
    "y_trans_px",
    "y_trans_mm",
    "angle_combined_deg",
    "angle_calibrated_deg",
    "angle_calibrated_unwrapped_deg",
    "phase_corrected",
)

BALL_QC_FRAME_STEP = 5


def _load_active_paths(
    repo_root: Path,
) -> dict[str, Path]:
    """
    Resolve all calibration and CV artifacts required for in-session QC.

    In-session QC intentionally uses the currently active calibration assignment because it is executed directly after acquisition.

    :param repo_root: Repository root directory.

    :return dict[str, Path]: Resolved paths to active calibration arrays, world scaling, and computer-vision configuration files.
    """

    registry_path = (repo_root / "artifacts" / "registry" / "active_calibration_pointer.json")

    if not registry_path.exists():
        raise FileNotFoundError(f"Calibration registry not found: {registry_path}")

    payload = json.loads(registry_path.read_text(encoding="utf-8"))

    camera_id = payload.get("camera_calib_id")
    rod_id = payload.get("rod_calib_id")
    world_scaling_id = payload.get("world_scaling_id")

    if not camera_id:
        raise KeyError("camera_calib_id missing.")

    if not rod_id:
        raise KeyError("rod_calib_id missing.")

    if not world_scaling_id:
        raise KeyError("world_scaling_id missing.")

    camera_dir = (repo_root / "artifacts" / "calibrations" / str(camera_id))
    rod_dir = (repo_root / "artifacts" / "calibrations" / str(rod_id))
    world_scaling_dir = (repo_root / "artifacts" / "world_scaling" / str(world_scaling_id))

    paths = {
        "combined_map": camera_dir / "arrays" / "combined_map.npy",
        "x_lines": camera_dir / "arrays" / "x_lines.npy",
        "angle_zero": rod_dir / "arrays" / "angle_zero_deg.npy",
        "world_scaling": world_scaling_dir,
        "cv_config": repo_root / "configs" / "computer_vision" / "cv_config.yaml",
        "yolo_config": repo_root / "configs" / "computer_vision" / "yolo_cfg_v1.yaml",
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"{name} not found: {path}")

    return paths


def _build_angle_zero(
    angle_zero_deg: np.ndarray,
) -> AngleZeroPerRod:
    """
    Build rod-specific zero-angle calibration objects.

    :param angle_zero_deg: Array containing one zero angle for each of the four processed rods.
    :return AngleZeroPerRod: Rod-indexed angular zero calibrations.
    """

    angle_zero_deg = np.asarray(angle_zero_deg,dtype=np.float64).reshape(-1)

    if angle_zero_deg.size != 4:
        raise ValueError("angle_zero_deg must contain four values.")

    return AngleZeroPerRod(
        rods={
            rod_index: RodAngleZeroCalibration(angle_zero_deg=float(angle_zero_deg[i])) for i, rod_index in enumerate(ROD_INDICES)
        }
    )


def run_in_session_qc(
    *,
    repo_root: str | Path,
    raw_chunks_dir: str | Path,
    frames_csv: str | Path,
    output_dir: str | Path,
    in_session_logging_dir: str | Path,
    skill_id: str,
    run_id: str,
    run_index: int,
    fps: float,
    device: str = "cuda:0",
    show_rod_plots: bool = True,
) -> dict:
    """
    Run the complete in-session quality-control workflow for one stored run.

    Raw acquisition data must already be persisted before this function is called. The routine verifies raw chunks, loads the active calibration, performs ball and rod detection, evaluates frame drops, generates QC artifacts, and returns a compact run-level QC summary.

    :param repo_root: Repository root directory.
    :param raw_chunks_dir: Directory containing the stored raw BayerRG8 NumPy chunks.
    :param frames_csv: Frame-mapping and timing CSV associated with the run.
    :param output_dir: Target directory for in-session QC artifacts.
    :param in_session_logging_dir: Session-level logging directory.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.
    :param run_index: Sequential run index used for QC reporting.
    :param fps: Nominal acquisition frame rate.
    :param device: Device used for YOLO inference.
    :param show_rod_plots: Whether the generated QC visualization should be displayed.

    :return dict: Compact summary of frame processing, detection rates, and frame-drop analysis.
    """

    repo_root = Path(repo_root).resolve()
    raw_chunks_dir = Path(raw_chunks_dir).resolve()
    frames_csv = Path(frames_csv).resolve()
    output_dir = Path(output_dir).resolve()

    output_dir.mkdir(parents=True,exist_ok=True)
    plots_dir = (output_dir / "plots")
    sampled_frames_dir = (output_dir / "sampled_frames")

    # Verify integrity of the stored raw frame chunks.
    raw_integrity = verify_raw_chunks(raw_chunks_dir)

    # Load the currently active calibration artifacts.
    active = _load_active_paths(repo_root)

    combined_map = np.load(active["combined_map"],allow_pickle=False)

    x_lines = np.asarray(np.load(active["x_lines"],allow_pickle=False),dtype=np.int32).reshape(-1)

    if x_lines.size != 5:
        raise ValueError(f"Expected 5 x-lines, got {x_lines.size}.")

    # The first calibrated rod line belongs to bar_1_w and is not processed.
    used_x_lines = (x_lines[1:5])

    angle_zero_deg = np.load(active["angle_zero"],allow_pickle=False)
    angle_zero = _build_angle_zero(angle_zero_deg)

    world_scaling = (load_world_scaling(active["world_scaling"]))

    # Load the rod-state estimation configuration.
    rod_params,ref_marker,line_width_px = load_cv_config(active["cv_config"])

    # Initialize the color-trained YOLO ball detector.
    ball_detector = (ColorBallDetector(cfg_path=(active["yolo_config"]),device=device))

    # Open one persistent recorder per rod. Recorder state is preserved across the complete run to maintain continuous angular unwrapping.
    rod_recorders = (open_rod_recorders(output_dir,run_id))


    # Initialize the compact ball- and rod-detection output files.
    ball_csv_path = (output_dir / f"{run_id}_ball_detection.csv")
    rod_csv_path = (output_dir / f"{run_id}_rod_detection.csv")

    ball_rows = []
    rod_rows = []

    global_frame_idx = 0

    rod_success = {rod_name: 0 for rod_name in ROD_NAMES}

    chunk_paths = find_chunk_paths(raw_chunks_dir)

    try:
        with (ball_csv_path.open("w",newline="",encoding="utf-8",) as ball_file, rod_csv_path.open("w",newline="",encoding="utf-8") as rod_file):
            ball_writer = csv.DictWriter(ball_file,fieldnames=BALL_FIELDS)
            rod_writer = csv.DictWriter(rod_file,fieldnames=ROD_FIELDS)
            ball_writer.writeheader()
            rod_writer.writeheader()

            # Process all raw NumPy chunks sequentially.
            for chunk_id, chunk_path in enumerate(chunk_paths):

                chunk = np.load(chunk_path,mmap_mode="r",allow_pickle=False)

                for index_in_chunk in range(chunk.shape[0]):
                    raw_frame = np.asarray(chunk[index_in_chunk])

                    # Store every configured interval as an uncalibrated frame sample for visual inspection.
                    frame_number = (global_frame_idx + 1)

                    if frame_number % SAMPLED_FRAME_INTERVAL == 0:
                        save_sampled_frame(raw_frame,
                                           frame_number=frame_number,
                                           output_dir=sampled_frames_dir,
                                           )

                    if global_frame_idx % BALL_QC_FRAME_STEP == 0:
                        try:
                            result = detect_ball(raw_frame,
                                                 combined_map=combined_map,
                                                 detector=ball_detector,
                                                 world_scaling=world_scaling,
                            )
                            if result is None:
                                ball_row = {
                                    "frame_idx":global_frame_idx,
                                    "chunk_id":chunk_id,
                                    "index_in_chunk":index_in_chunk,
                                    "detected":False,

                                    "x_px": "",
                                    "y_px": "",
                                    "x_mm": "",
                                    "y_mm": "",

                                    "width_px": "",
                                    "height_px": "",
                                    "confidence": "",

                                    "error": "",
                                }
                            else:
                                ball_row = {
                                    "frame_idx": global_frame_idx,
                                    "chunk_id": chunk_id,
                                    "index_in_chunk":index_in_chunk,
                                    "detected":True,

                                    "x_px":float(result["x_px"]),
                                    "y_px":float(result["y_px"]),
                                    "x_mm":float(result["x_mm"]),
                                    "y_mm":float(result["y_mm"]),

                                    "width_px":float(result["width_px"]),
                                    "height_px":float(result["height_px"]),
                                    "confidence":float(result["confidence"]),

                                    "error": "",
                                }

                        except Exception as exc:
                            ball_row = {
                                "frame_idx":global_frame_idx,
                                "chunk_id":chunk_id,
                                "index_in_chunk":index_in_chunk,
                                "detected":False,

                                "x_px": "",
                                "y_px": "",
                                "x_mm": "",
                                "y_mm": "",

                                "width_px": "",
                                "height_px": "",
                                "confidence": "",

                                "error":
                                    str(exc),
                            }

                        ball_writer.writerow(ball_row)
                        ball_rows.append(ball_row)

                    # Prepare the rod image by demosaicing BayerRG8, converting to grayscale, and applying the geometric calibration.
                    frame_bgr = (bayer_rg8_to_bgr(raw_frame))
                    frame_gray = (cv2.cvtColor(frame_bgr,cv2.COLOR_BGR2GRAY))

                    calibrated_gray = (cv2.remap(frame_gray,combined_map,None,cv2.INTER_LINEAR,).astype(np.float32))

                    # Estimate translation and rotation for all four processed rods.
                    for (rod_name,rod_index,x_line) in zip(ROD_NAMES,ROD_INDICES,used_x_lines):
                        outputs,cv_row = estimate_and_log(rod_recorders[rod_index],
                                                          run_id=run_id,
                                                          frame_idx=global_frame_idx,
                                                          img_gray=calibrated_gray,
                                                          x_line=int(x_line),
                                                          line_width=int(line_width_px),
                                                          ref_marker=ref_marker,
                                                          rod_index=int(rod_index),
                                                          params=rod_params,
                                                          angle_zero_deg=angle_zero,
                        )

                        pos_int_px,angle_combined,phase_corrected,y_trans_px = outputs

                        y_trans_mm = (world_scaling.rod_y_px_to_mm(float(y_trans_px),rod_name=rod_name))

                        rod_row = {
                            "frame_idx":global_frame_idx,
                            "rod_name":rod_name,
                            "rod_index":rod_index,
                            "x_line_px":int(x_line),
                            "pos_int_px":float(pos_int_px),
                            "y_trans_px":float(y_trans_px),
                            "y_trans_mm":float(y_trans_mm),
                            "angle_combined_deg":float(angle_combined),
                            "angle_calibrated_deg":float(cv_row["angle_comb_calib"]),
                            "angle_calibrated_unwrapped_deg":float(cv_row["angle_comb_calib_unwrapped"]),
                            "phase_corrected":float(phase_corrected),
                        }

                        rod_writer.writerow(rod_row)
                        rod_rows.append(rod_row)

                        if np.isfinite(rod_row["y_trans_mm"]) and np.isfinite(rod_row["angle_calibrated_unwrapped_deg"]):
                            rod_success[rod_name] += 1

                    global_frame_idx += 1

                # Flush after each chunk to preserve partial QC results.
                ball_file.flush()
                rod_file.flush()

    finally:
        for recorder in (rod_recorders.values()):
            recorder.close()

    # Analyze acquisition timing for dropped or missing frames.
    frame_drop_result = analyze_frame_drops(frames_csv,fps=fps)

    # Generate the combined in-session QC visualization.
    plot_in_session_qc(
        rod_rows=rod_rows,
        ball_rows=ball_rows,
        output_dir=output_dir,
        fps=fps,
        show_plot=show_rod_plots,
    )

    # Build the compact run-level QC summary.
    frame_count = int(global_frame_idx)

    ball_detection_count = sum(1 for row in ball_rows if row["detected"])
    ball_processed_count = len(ball_rows)

    if ball_processed_count > 0:
        ball_detection_rate = (ball_detection_count / ball_processed_count)
    else:
        ball_detection_rate = 0.0
    if frame_count > 0:
        ball_detection_rate = (ball_detection_count / frame_count)
    else:
        ball_detection_rate = 0.0

    rod_detection_rates = {
        rod_name:(rod_success[rod_name] / frame_count ) if frame_count > 0 else 0.0 for rod_name in ROD_NAMES
    }
    qc_result = {
        "performed":True,
        "run_index":int(run_index),
        "frames_processed":frame_count,
        "ball_frames_processed":int(ball_processed_count),
        "ball_detection_rate":float(ball_detection_rate),
        "rod_detection_rates":{rod_name:float(rate) for rod_name, rate in rod_detection_rates.items()},
        "frame_drop_events": int(frame_drop_result["drop_events"]),
        "estimated_missing_frames":int(frame_drop_result["estimated_missing_frames"]),
    }

    # Print the compact QC summary to the terminal.
    print()
    print("=" * 64)
    print("IN-SESSION QC COMPLETED")
    print("=" * 64)
    print(f"Run:                   {run_id}")
    print(f"Frames processed:      {frame_count}")
    print(f"Ball frames processed: {ball_processed_count}")
    print(f"Ball detection rate:   {100.0 * ball_detection_rate:.2f} %")
    print(f"Frame-drop events:     {frame_drop_result['drop_events']}")
    print(f"Missing frames est.:   {frame_drop_result['estimated_missing_frames']}")
    print()

    for rod_name in ROD_NAMES:
        print(f"{rod_name:12s}: {100.0 * rod_detection_rates[rod_name]:.2f} %")

    print()
    print("=" * 64)

    return qc_result