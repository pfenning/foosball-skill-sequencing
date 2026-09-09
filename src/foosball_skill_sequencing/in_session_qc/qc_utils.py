"""
Utility functions for automated in-session quality control.

The module provides:
- QC scheduling,
- raw chunk verification,
- frame-drop analysis,
- sampled BayerRG8 frame export,
- rod start-state logging,
- QC visualization.
"""
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.foosball_skill_sequencing.image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)

ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)

DROP_THRESHOLD_NS = 5_000_000

SAMPLED_FRAME_INTERVAL = 50

START_POSITION_FRAME_COUNT = 5


def should_run_in_session_qc(
    run_index: int,
) -> bool:
    """
    Determine whether automated in-session QC should be executed for a run.

    QC is performed for runs 1 and 2 and subsequently for every tenth run. ``run_index`` includes both valid and invalid runs.

    :param run_index: Sequential run index within the session.

    :return bool: ``True`` if in-session QC should be executed.
    """

    run_index = int(run_index)

    if run_index <= 0:
        raise ValueError("run_index must be greater than zero.")

    return run_index in (1, 2) or run_index % 10 == 0


def find_chunk_paths(
    raw_chunks_dir: str | Path,
) -> list[Path]:
    """
    Find all stored raw NumPy frame chunks.

    :param raw_chunks_dir: Directory containing the raw acquisition chunks.

    :return list[Path]: Sorted paths to all NumPy chunk files.
    """

    raw_chunks_dir = Path(raw_chunks_dir)

    if not raw_chunks_dir.is_dir():
        raise NotADirectoryError(f"RAW chunk directory not found: {raw_chunks_dir}")

    chunk_paths = sorted(raw_chunks_dir.glob("*.npy"))

    if not chunk_paths:
        raise FileNotFoundError(f"No .npy chunks found in {raw_chunks_dir}")

    return chunk_paths


def verify_raw_chunks(
    raw_chunks_dir: str | Path,
) -> dict:
    """
    Verify the structural integrity of all stored raw frame chunks.

    Expected chunk properties are ``(N, H, W)`` shape, ``uint8`` dtype, and a consistent frame shape across all chunks. The stored image data represents raw BayerRG8 camera frames.

    :param raw_chunks_dir: Directory containing the raw NumPy chunks.

    :return dict: Number of chunks, total frame count, and common frame shape.
    """

    chunk_paths = find_chunk_paths(raw_chunks_dir)

    total_frames = 0
    frame_shape = None

    for chunk_path in chunk_paths:
        chunk = np.load(chunk_path,mmap_mode="r",allow_pickle=False)

        if chunk.ndim != 3:
            raise ValueError(f"{chunk_path.name}: expected (N,H,W), got {chunk.shape}.")

        if chunk.dtype != np.uint8:
            raise ValueError(f"{chunk_path.name}: expected uint8, got {chunk.dtype}.")

        if chunk.shape[0] == 0:
            raise ValueError(f"{chunk_path.name}: chunk contains no frames.")

        current_shape = tuple(chunk.shape[1:])

        if frame_shape is None:
            frame_shape = current_shape

        elif current_shape != frame_shape:
            raise ValueError(f"Different frame shapes detected: {frame_shape} vs {current_shape}.")

        total_frames += int(chunk.shape[0])

    return {
        "chunk_count": len(chunk_paths),
        "frame_count": total_frames,
        "frame_shape": frame_shape,
    }


def save_sampled_frame(
    raw_frame_bayer: np.ndarray,
    *,
    frame_number: int,
    output_dir: str | Path,
) -> Path:
    """
    Save one sampled full-resolution camera frame as PNG.

    Only BayerRG8-to-BGR demosaicing is applied. Geometric calibration and remapping are deliberately omitted so that the stored image represents the original camera view.

    :param raw_frame_bayer: Raw BayerRG8 camera frame.
    :param frame_number: Global one-based frame number used in the output filename.
    :param output_dir: Target directory for sampled frames.

    :return Path: Path to the generated PNG file.
    """

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True,exist_ok=True)

    frame_bgr = bayer_rg8_to_bgr(raw_frame_bayer)

    output_path = (output_dir / f"frame_{frame_number:06d}.png")

    success = cv2.imwrite(str(output_path),frame_bgr)

    if not success:
        raise IOError(f"Could not write PNG: {output_path}")

    return output_path


def analyze_frame_drops(
    frames_csv: str | Path,
    *,
    fps: float,
) -> dict:
    """
    Evaluate camera timestamp differences for potential frame drops.

    A camera timestamp difference greater than 5 ms is counted as a frame-drop event. The number of missing frames is estimated relative to the nominal frame period derived from ``fps``.

    :param frames_csv: Frame-mapping and timing CSV.
    :param fps: Nominal camera frame rate.

    :return dict: Drop threshold, number of detected drop events, estimated number of missing frames, and maximum observed camera timestamp difference.
    """

    frames_csv = Path(frames_csv)

    if not frames_csv.exists():
        raise FileNotFoundError(f"frames.csv not found: {frames_csv}")

    nominal_dt_ns = (1_000_000_000.0 / float(fps) )

    drop_events = 0
    estimated_missing_frames = 0
    max_delta_cam_ns = 0

    with frames_csv.open("r",newline="",encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if (reader.fieldnames is None or "delta_cam_ns" not in reader.fieldnames):
            raise KeyError("frames.csv must contain 'delta_cam_ns'.")

        for row in reader:
            value = str(row.get("delta_cam_ns","",)).strip()
            if not value:
                continue

            delta_cam_ns = int(float(value))

            max_delta_cam_ns = max(max_delta_cam_ns,delta_cam_ns)

            if (delta_cam_ns <= DROP_THRESHOLD_NS):
                continue

            drop_events += 1

            missing = max(int(round(delta_cam_ns / nominal_dt_ns)) - 1, 1)

            estimated_missing_frames += missing

    return {
        "drop_threshold_ns": DROP_THRESHOLD_NS,
        "drop_events": drop_events,
        "estimated_missing_frames":estimated_missing_frames,
        "max_delta_cam_ns":max_delta_cam_ns,
    }


def write_rod_start_positions(
    *,
    in_session_logging_dir: str | Path,
    skill_id: str,
    run_id: str,
    rod_rows: list[dict],
) -> Path:
    """
    Append the rod start state of one run to the skill-level start-state log.

    For each rod, translation and calibrated unwrapped rotation are derived as the median of finite measurements from frames 0 through 4. If individual measurements are non-finite, the median is calculated from the remaining finite values within these five frames.

    :param in_session_logging_dir: Session-level in-session logging directory.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.
    :param rod_rows: Frame-wise rod-state measurements.

    :return Path: Path to the skill-specific rod start-position CSV.
    """

    in_session_logging_dir = Path(in_session_logging_dir)
    in_session_logging_dir.mkdir(parents=True,exist_ok=True)

    output_path = (in_session_logging_dir / f"{skill_id}_rod_start_positions.csv")

    fieldnames = [
        "run_id",

        "start_rot_deg_bar_3_b",
        "start_rot_deg_bar_5_b",
        "start_rot_deg_bar_2_b",
        "start_rot_deg_bar_1_b",

        "start_transl_mm_bar_3_b",
        "start_transl_mm_bar_5_b",
        "start_transl_mm_bar_2_b",
        "start_transl_mm_bar_1_b",
    ]

    output_row = {
        "run_id": run_id,
    }

    for rod_name in ROD_NAMES:
        first_five = [row for row in rod_rows if (row["rod_name"] == rod_name and int(row["frame_idx"]) < 5)]

        rotations = [float(row["angle_calibrated_unwrapped_deg"]) for row in first_five if np.isfinite( float(row["angle_calibrated_unwrapped_deg"]))]

        translations = [float(row["y_trans_mm"]) for row in first_five if np.isfinite(float(row["y_trans_mm"]))]

        if rotations:
            start_rotation = float(np.median(rotations))
        else:
            start_rotation = ""

        if translations:
            start_translation = float(np.median(translations))
        else:
            start_translation = ""

        output_row[f"start_rot_deg_{rod_name}"] = start_rotation
        output_row[f"start_transl_mm_{rod_name}"] = start_translation

    file_exists = (output_path.exists())

    if file_exists:
        with output_path.open("r",newline="",encoding="utf-8",) as file:
            reader = csv.reader(file)

            current_header = next(reader,None)

        if current_header != fieldnames:
            raise ValueError(f"Unexpected header in existing start-position log: {output_path}")

    with output_path.open("a",newline="",encoding="utf-8",) as file:
        writer = csv.DictWriter(file,fieldnames=fieldnames,)
        if not file_exists:
            writer.writeheader()

        writer.writerow(output_row)

    return output_path


def plot_ball_position(
    *,
    ball_rows: list[dict],
    output_dir: str | Path,
    fps: float,
) -> Path | None:
    """
    Plot detected ball x- and y-coordinates over time.

    The visualization shows both Cartesian components independently as functions of time. No spatial x-y trajectory is generated.

    :param ball_rows: Frame-wise ball-detection results.
    :param output_dir: Target directory for the generated plot.
    :param fps: Nominal frame rate used to derive the time axis.

    :return Path | None: Path to the generated plot, or ``None`` if no ball detections exist.
    """

    rows = [row for row in ball_rows if row["detected"] ]

    if not rows:
        return None

    frame_idx = np.asarray([row["frame_idx"] for row in rows],dtype=np.float64,)
    x_mm = np.asarray([row["x_mm"] for row in rows ], dtype=np.float64,)
    y_mm = np.asarray([row["y_mm"] for row in rows],dtype=np.float64,)

    time_s = (frame_idx / float(fps))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True,exist_ok=True)
    output_path = (output_dir / "ball_position_mm.png")

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.plot(time_s,x_mm,label="Ball x",color="#0072B2",linestyle="-")
    ax.plot(time_s,y_mm,label="Ball y",color="#D55E00",linestyle="--")
    ax.set_title("Ball position")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Position [mm]")
    ax.grid(True,alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path,dpi=180)

    plt.close(fig)

    return output_path


def plot_rods(
    rod_rows,
    output_dir: Path,
    fps: float = 250.0,
) -> None:
    """
    Plot translation and rotation of all four rods in one QC figure.

    Each row corresponds to one rod. Translation is shown in the left column and calibrated unwrapped rotation in the right column.

    :param rod_rows: Frame-wise rod-detection results.
    :param output_dir: Target directory for the generated overview plot.
    :param fps: Frame rate used to derive the time axis.
    """

    rod_names = (
        "bar_3_b",
        "bar_5_b",
        "bar_2_b",
        "bar_1_b",
    )

    fig, axes = plt.subplots(nrows=4,ncols=2,figsize=(16, 12),sharex=True,constrained_layout=True)

    for row_idx, rod_name in enumerate(rod_names):
        current_rows = [row for row in rod_rows if row["rod_name"] == rod_name]

        if not current_rows:
            continue

        frame_idx = np.asarray([row["frame_idx"] for row in current_rows ],dtype=float,)

        time_s = frame_idx / fps

        translation_mm = np.asarray([row["y_trans_mm"] for row in current_rows],dtype=float)

        rotation_deg = np.asarray([row["angle_calibrated_unwrapped_deg"] for row in current_rows], dtype=float)

        ax_translation = axes[row_idx, 0]
        ax_rotation = axes[row_idx, 1]

        # Plot rod translation.
        ax_translation.plot(time_s,translation_mm,linewidth=1.2)
        ax_translation.set_title(f"{rod_name} – Translation")
        ax_translation.set_ylabel("Translation [mm]")
        ax_translation.grid(True,alpha=0.3)

        # Plot calibrated unwrapped rod rotation.
        ax_rotation.plot(time_s,rotation_deg,linewidth=1.2)
        ax_rotation.set_title(f"{rod_name} – Rotation")
        ax_rotation.set_ylabel("Rotation [deg]")
        ax_rotation.grid(True,alpha=0.3)

    axes[-1, 0].set_xlabel("Zeit [s]")
    axes[-1, 1].set_xlabel("Zeit [s]")

    fig.suptitle("In-Session QC – Rod Detection",fontsize=15)
    output_path = (output_dir / "rod_detection_overview.png")
    fig.savefig(output_path,dpi=150)

    plt.show(block=True)
    plt.close(fig)


def plot_in_session_qc(
    rod_rows,
    ball_rows,
    output_dir: Path,
    fps: float = 250.0,
    show_plot: bool = True,
) -> None:
    """
    Plot the relevant rod states and ball position in one combined QC figure.

    The first three rows show translation and calibrated unwrapped rotation for ``bar_3_b``, ``bar_5_b``, and ``bar_2_b``. The final row shows detected ball x- and y-coordinates.

    :param rod_rows: Frame-wise rod-detection results.
    :param ball_rows: Frame-wise ball-detection results.
    :param output_dir: Target directory for the combined QC overview.
    :param fps: Frame rate used to derive the time axes.
    :param show_plot: Whether to display the generated figure interactively.
    """

    rod_names = (
        "bar_3_b",
        "bar_5_b",
        "bar_2_b",
    )

    fig, axes = plt.subplots(nrows=4,ncols=2,figsize=(16, 12),sharex=False,constrained_layout=True)

    # Plot translation and rotation for the three selected rods.
    for row_idx, rod_name in enumerate(rod_names):
        current_rows = [row for row in rod_rows if row["rod_name"] == rod_name]

        if not current_rows:
            continue

        frame_idx = np.asarray([ row["frame_idx"] for row in current_rows ],dtype=float)

        time_s = (frame_idx / fps)

        translation_mm = np.asarray([row["y_trans_mm"] for row in current_rows],dtype=float)
        rotation_deg = np.asarray([row["angle_calibrated_unwrapped_deg"] for row in current_rows],dtype=float)

        # Plot rod translation.
        ax = axes[row_idx,0]
        ax.plot(time_s,translation_mm,linewidth=1.2)
        ax.set_title(f"{rod_name} – Translation")
        ax.set_ylabel("Translation [mm]")
        ax.grid(True,alpha=0.3)

        # Plot calibrated unwrapped rod rotation.
        ax = axes[row_idx,1]
        ax.plot(time_s,rotation_deg,linewidth=1.2,)
        ax.set_title(f"{rod_name} – Rotation")
        ax.set_ylabel("Rotation [deg]")
        ax.grid(True,alpha=0.3)

    # Plot only successfully detected ball positions.
    valid_ball_rows = [row for row in ball_rows if row.get( "detected",False,)]

    if valid_ball_rows:
        ball_frame_idx = np.asarray([row["frame_idx"] for row in valid_ball_rows],dtype=float,)

        ball_time_s = (ball_frame_idx/ fps)
        ball_x_mm = np.asarray([row["x_mm"] for row in valid_ball_rows ], dtype=float)
        ball_y_mm = np.asarray([row["y_mm"] for row in valid_ball_rows ], dtype=float)

        # Plot ball x-position.
        axes[3, 0].plot(ball_time_s,ball_x_mm,marker=".",markersize=3,linewidth=1.0)
        # Plot ball y-position.
        axes[3, 1].plot(ball_time_s,ball_y_mm,marker=".",markersize=3,linewidth=1.0)

    axes[3, 0].set_title("Ball – x")
    axes[3, 0].set_ylabel("x [mm]")
    axes[3, 0].set_xlabel("Zeit [s]")
    axes[3, 0].grid(True,alpha=0.3,)
    axes[3, 1].set_title("Ball – y")
    axes[3, 1].set_ylabel("y [mm]")
    axes[3, 1].set_xlabel("Zeit [s]")
    axes[3, 1].grid(True,alpha=0.3,)

    # Explicit time-axis labels are shown only in the final plot row.
    fig.suptitle("In-Session QC",fontsize=15)

    output_path = (output_dir / "in_session_qc_overview.png")

    fig.savefig(output_path,dpi=150)

    if show_plot:
        manager = plt.get_current_fig_manager()

        try:
            # Maximize the window when using a Qt backend.
            manager.window.showMaximized()

        except AttributeError:
            try:
                # Maximize the window when using a Tk backend.
                manager.window.state(
                    "zoomed"
                )
            except AttributeError:
                pass

            plt.show(
                block=True
            )

    plt.close(
        fig
    )