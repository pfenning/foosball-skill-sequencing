"""
Utilities for the automated in-session QC.

Contains:
- QC scheduling
- RAW chunk verification
- frame-drop evaluation
- sampled BayerRG8 frame export
- rod start-position logging
- QC plotting
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)


# =============================================================================
# Constants
# =============================================================================

ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)

DROP_THRESHOLD_NS = 5_000_000

SAMPLED_FRAME_INTERVAL = 50

START_POSITION_FRAME_COUNT = 5


# =============================================================================
# QC schedule
# =============================================================================

def should_run_in_session_qc(
    run_index: int,
) -> bool:
    """
    Run QC for:

        run 1
        run 2
        run 10
        run 20
        run 30
        ...

    ``run_index`` includes valid and invalid runs.
    """

    run_index = int(
        run_index
    )

    if run_index <= 0:
        raise ValueError(
            "run_index must be greater than zero."
        )

    return (
        run_index in (1, 2)
        or run_index % 10 == 0
    )


# =============================================================================
# RAW chunk handling
# =============================================================================

def find_chunk_paths(
    raw_chunks_dir: str | Path,
) -> list[Path]:
    """Find all stored NPY chunks."""

    raw_chunks_dir = Path(
        raw_chunks_dir
    )

    if not raw_chunks_dir.is_dir():
        raise NotADirectoryError(
            f"RAW chunk directory not found: "
            f"{raw_chunks_dir}"
        )

    chunk_paths = sorted(
        raw_chunks_dir.glob(
            "*.npy"
        )
    )

    if not chunk_paths:
        raise FileNotFoundError(
            f"No .npy chunks found in "
            f"{raw_chunks_dir}"
        )

    return chunk_paths


def verify_raw_chunks(
    raw_chunks_dir: str | Path,
) -> dict:
    """
    Check whether all stored RAW chunks can be reopened.

    Expected:
        shape = (N, H, W)
        dtype = uint8
        PixelFormat = BayerRG8
    """

    chunk_paths = find_chunk_paths(
        raw_chunks_dir
    )

    total_frames = 0
    frame_shape = None

    for chunk_path in chunk_paths:

        chunk = np.load(
            chunk_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if chunk.ndim != 3:
            raise ValueError(
                f"{chunk_path.name}: "
                f"expected (N,H,W), "
                f"got {chunk.shape}."
            )

        if chunk.dtype != np.uint8:
            raise ValueError(
                f"{chunk_path.name}: "
                f"expected uint8, "
                f"got {chunk.dtype}."
            )

        if chunk.shape[0] == 0:
            raise ValueError(
                f"{chunk_path.name}: "
                "chunk contains no frames."
            )

        current_shape = tuple(
            chunk.shape[1:]
        )

        if frame_shape is None:
            frame_shape = current_shape

        elif current_shape != frame_shape:
            raise ValueError(
                "Different frame shapes detected: "
                f"{frame_shape} vs "
                f"{current_shape}."
            )

        total_frames += int(
            chunk.shape[0]
        )

    return {
        "chunk_count": len(
            chunk_paths
        ),
        "frame_count": total_frames,
        "frame_shape": frame_shape,
    }


# =============================================================================
# Sampled RAW frames
# =============================================================================

def save_sampled_frame(
    raw_frame_bayer: np.ndarray,
    *,
    frame_number: int,
    output_dir: str | Path,
) -> Path:
    """
    Save the complete camera image.

    Only BayerRG8 -> BGR demosaicing is applied.
    No geometric calibration/remapping is performed.
    """

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_bgr = bayer_rg8_to_bgr(
        raw_frame_bayer
    )

    output_path = (
        output_dir
        / f"frame_{frame_number:06d}.png"
    )

    success = cv2.imwrite(
        str(output_path),
        frame_bgr,
    )

    if not success:
        raise IOError(
            f"Could not write PNG: "
            f"{output_path}"
        )

    return output_path


# =============================================================================
# Frame-drop QC
# =============================================================================

def analyze_frame_drops(
    frames_csv: str | Path,
    *,
    fps: float,
) -> dict:
    """
    Evaluate ``delta_cam_ns``.

    A delta greater than 5 ms is considered a frame-drop event.
    """

    frames_csv = Path(
        frames_csv
    )

    if not frames_csv.exists():
        raise FileNotFoundError(
            f"frames.csv not found: "
            f"{frames_csv}"
        )

    nominal_dt_ns = (
        1_000_000_000.0
        / float(fps)
    )

    drop_events = 0
    estimated_missing_frames = 0
    max_delta_cam_ns = 0

    with frames_csv.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(
            file
        )

        if (
            reader.fieldnames is None
            or "delta_cam_ns"
            not in reader.fieldnames
        ):
            raise KeyError(
                "frames.csv must contain "
                "'delta_cam_ns'."
            )

        for row in reader:

            value = str(
                row.get(
                    "delta_cam_ns",
                    "",
                )
            ).strip()

            if not value:
                continue

            delta_cam_ns = int(
                float(value)
            )

            max_delta_cam_ns = max(
                max_delta_cam_ns,
                delta_cam_ns,
            )

            if (
                delta_cam_ns
                <= DROP_THRESHOLD_NS
            ):
                continue

            drop_events += 1

            missing = max(
                int(
                    round(
                        delta_cam_ns
                        / nominal_dt_ns
                    )
                ) - 1,
                1,
            )

            estimated_missing_frames += (
                missing
            )

    return {
        "drop_threshold_ns":
            DROP_THRESHOLD_NS,

        "drop_events":
            drop_events,

        "estimated_missing_frames":
            estimated_missing_frames,

        "max_delta_cam_ns":
            max_delta_cam_ns,
    }


# =============================================================================
# Rod start positions
# =============================================================================

def write_rod_start_positions(
    *,
    in_session_logging_dir: str | Path,
    skill_id: str,
    run_id: str,
    rod_rows: list[dict],
) -> Path:
    """
    Append the rod start state for one QC run.

    The start state is defined as the median of frames 0...4.

    Only values within these five frames are used. If one value is
    non-finite, the median is calculated from the remaining finite
    values within frames 0...4.
    """

    in_session_logging_dir = Path(
        in_session_logging_dir
    )

    in_session_logging_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        in_session_logging_dir
        / f"{skill_id}_rod_start_positions.csv"
    )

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

        first_five = [
            row
            for row in rod_rows
            if (
                row["rod_name"]
                == rod_name
                and int(
                    row["frame_idx"]
                ) < 5
            )
        ]

        rotations = [
            float(
                row[
                    "angle_calibrated_unwrapped_deg"
                ]
            )
            for row in first_five
            if np.isfinite(
                float(
                    row[
                        "angle_calibrated_unwrapped_deg"
                    ]
                )
            )
        ]

        translations = [
            float(
                row[
                    "y_trans_mm"
                ]
            )
            for row in first_five
            if np.isfinite(
                float(
                    row[
                        "y_trans_mm"
                    ]
                )
            )
        ]

        if rotations:
            start_rotation = float(
                np.median(
                    rotations
                )
            )
        else:
            start_rotation = ""

        if translations:
            start_translation = float(
                np.median(
                    translations
                )
            )
        else:
            start_translation = ""

        output_row[
            f"start_rot_deg_{rod_name}"
        ] = start_rotation

        output_row[
            f"start_transl_mm_{rod_name}"
        ] = start_translation

    file_exists = (
        output_path.exists()
    )

    if file_exists:

        with output_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:

            reader = csv.reader(
                file
            )

            current_header = next(
                reader,
                None,
            )

        if current_header != fieldnames:
            raise ValueError(
                "Unexpected header in existing "
                f"start-position log: {output_path}"
            )

    with output_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(
            output_row
        )

    return output_path


# =============================================================================
# Ball plot
# =============================================================================

def plot_ball_position(
    *,
    ball_rows: list[dict],
    output_dir: str | Path,
    fps: float,
) -> Path | None:
    """
    Plot ball x and y over time.

    No spatial x-y trajectory is generated.
    """

    rows = [
        row
        for row in ball_rows
        if row["detected"]
    ]

    if not rows:
        return None

    frame_idx = np.asarray(
        [
            row["frame_idx"]
            for row in rows
        ],
        dtype=np.float64,
    )

    x_mm = np.asarray(
        [
            row["x_mm"]
            for row in rows
        ],
        dtype=np.float64,
    )

    y_mm = np.asarray(
        [
            row["y_mm"]
            for row in rows
        ],
        dtype=np.float64,
    )

    time_s = (
        frame_idx
        / float(fps)
    )

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / "ball_position_mm.png"
    )

    fig, ax = plt.subplots(
        figsize=(11, 5)
    )

    ax.plot(
        time_s,
        x_mm,
        label="Ball x",
        color="#0072B2",
        linestyle="-",
    )

    ax.plot(
        time_s,
        y_mm,
        label="Ball y",
        color="#D55E00",
        linestyle="--",
    )

    ax.set_title(
        "Ball position"
    )

    ax.set_xlabel(
        "Time [s]"
    )

    ax.set_ylabel(
        "Position [mm]"
    )

    ax.grid(
        True,
        alpha=0.3,
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=180,
    )

    plt.close(
        fig
    )

    return output_path


# =============================================================================
# Rod plots
# =============================================================================
#
# def plot_rods(
#     *,
#     rod_rows: list[dict],
#     output_dir: str | Path,
#     fps: float,
#     show: bool = True,
# ) -> list[Path]:
#     """
#     Create one figure per rod.
#
#     Left:
#         Translation [mm]
#
#     Right:
#         Calibrated unwrapped rotation [deg]
#     """
#
#     output_dir = Path(
#         output_dir
#     )
#
#     output_dir.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     figures = []
#     written = []
#
#     for rod_name in ROD_NAMES:
#
#         rows = [
#             row
#             for row in rod_rows
#             if row["rod_name"]
#             == rod_name
#         ]
#
#         if not rows:
#             continue
#
#         frame_idx = np.asarray(
#             [
#                 row["frame_idx"]
#                 for row in rows
#             ],
#             dtype=np.float64,
#         )
#
#         translation_mm = np.asarray(
#             [
#                 row["y_trans_mm"]
#                 for row in rows
#             ],
#             dtype=np.float64,
#         )
#
#         rotation_deg = np.asarray(
#             [
#                 row[
#                     "angle_calibrated_unwrapped_deg"
#                 ]
#                 for row in rows
#             ],
#             dtype=np.float64,
#         )
#
#         time_s = (
#             frame_idx
#             / float(fps)
#         )
#
#         fig, axes = plt.subplots(
#             1,
#             2,
#             figsize=(13, 5),
#         )
#
#         try:
#             fig.canvas.manager.set_window_title(
#                 rod_name
#             )
#         except Exception:
#             pass
#
#         # Translation
#         axes[0].plot(
#             time_s,
#             translation_mm,
#             color="#0072B2",
#         )
#
#         axes[0].set_title(
#             f"{rod_name} - Translation"
#         )
#
#         axes[0].set_xlabel(
#             "Time [s]"
#         )
#
#         axes[0].set_ylabel(
#             "Translation [mm]"
#         )
#
#         axes[0].grid(
#             True,
#             alpha=0.3,
#         )
#
#         # Rotation
#         axes[1].plot(
#             time_s,
#             rotation_deg,
#             color="#D55E00",
#         )
#
#         axes[1].set_title(
#             f"{rod_name} - Rotation"
#         )
#
#         axes[1].set_xlabel(
#             "Time [s]"
#         )
#
#         axes[1].set_ylabel(
#             "Unwrapped rotation [deg]"
#         )
#
#         axes[1].grid(
#             True,
#             alpha=0.3,
#         )
#
#         fig.tight_layout()
#
#         output_path = (
#             output_dir
#             / f"{rod_name}.png"
#         )
#
#         fig.savefig(
#             output_path,
#             dpi=180,
#         )
#
#         figures.append(
#             fig
#         )
#
#         written.append(
#             output_path
#         )
#
#     # All four figures are already safely saved here.
#     # Validation continues after the windows have been closed.
#     if (
#         show
#         and figures
#     ):
#         plt.show(
#             block=True
#         )
#
#     for fig in figures:
#         plt.close(
#             fig
#         )
#
#     return written

def plot_rods(
    rod_rows,
    output_dir: Path,
    fps: float = 250.0,
) -> None:
    """
    Plot translation and rotation of all rods in one large QC window.
    """

    rod_names = (
        "bar_3_b",
        "bar_5_b",
        "bar_2_b",
        "bar_1_b",
    )

    fig, axes = plt.subplots(
        nrows=4,
        ncols=2,
        figsize=(16, 12),
        sharex=True,
        constrained_layout=True,
    )

    for row_idx, rod_name in enumerate(rod_names):

        current_rows = [
            row
            for row in rod_rows
            if row["rod_name"] == rod_name
        ]

        if not current_rows:
            continue

        frame_idx = np.asarray(
            [
                row["frame_idx"]
                for row in current_rows
            ],
            dtype=float,
        )

        time_s = frame_idx / fps

        translation_mm = np.asarray(
            [
                row["y_trans_mm"]
                for row in current_rows
            ],
            dtype=float,
        )

        rotation_deg = np.asarray(
            [
                row["angle_calibrated_unwrapped_deg"]
                for row in current_rows
            ],
            dtype=float,
        )

        ax_translation = axes[row_idx, 0]
        ax_rotation = axes[row_idx, 1]

        # Translation
        ax_translation.plot(
            time_s,
            translation_mm,
            linewidth=1.2,
        )

        ax_translation.set_title(
            f"{rod_name} – Translation"
        )

        ax_translation.set_ylabel(
            "Translation [mm]"
        )

        ax_translation.grid(
            True,
            alpha=0.3,
        )

        # Rotation
        ax_rotation.plot(
            time_s,
            rotation_deg,
            linewidth=1.2,
        )

        ax_rotation.set_title(
            f"{rod_name} – Rotation"
        )

        ax_rotation.set_ylabel(
            "Rotation [deg]"
        )

        ax_rotation.grid(
            True,
            alpha=0.3,
        )

    axes[-1, 0].set_xlabel(
        "Zeit [s]"
    )

    axes[-1, 1].set_xlabel(
        "Zeit [s]"
    )

    fig.suptitle(
        "In-Session QC – Rod Detection",
        fontsize=15,
    )

    output_path = (
        output_dir
        / "rod_detection_overview.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
    )

    plt.show(
        block=True
    )

    plt.close(
        fig
    )

def plot_in_session_qc(
    rod_rows,
    ball_rows,
    output_dir: Path,
    fps: float = 250.0,
    show_plot: bool = True,
) -> None:
    """
    Plot the relevant rod trajectories and ball position
    in one combined in-session QC figure.

    Layout:
        row 1: bar_3_b translation / rotation
        row 2: bar_5_b translation / rotation
        row 3: bar_2_b translation / rotation
        row 4: ball x / ball y
    """

    rod_names = (
        "bar_3_b",
        "bar_5_b",
        "bar_2_b",
    )

    fig, axes = plt.subplots(
        nrows=4,
        ncols=2,
        figsize=(16, 12),
        sharex=False,
        constrained_layout=True,
    )

    # =========================================================================
    # Rod plots
    # =========================================================================

    for row_idx, rod_name in enumerate(
        rod_names
    ):

        current_rows = [
            row
            for row in rod_rows
            if row["rod_name"] == rod_name
        ]

        if not current_rows:
            continue

        frame_idx = np.asarray(
            [
                row["frame_idx"]
                for row in current_rows
            ],
            dtype=float,
        )

        time_s = (
            frame_idx
            / fps
        )

        translation_mm = np.asarray(
            [
                row["y_trans_mm"]
                for row in current_rows
            ],
            dtype=float,
        )

        rotation_deg = np.asarray(
            [
                row["angle_calibrated_unwrapped_deg"]
                for row in current_rows
            ],
            dtype=float,
        )

        # Translation
        ax = axes[
            row_idx,
            0,
        ]

        ax.plot(
            time_s,
            translation_mm,
            linewidth=1.2,
        )

        ax.set_title(
            f"{rod_name} – Translation"
        )

        ax.set_ylabel(
            "Translation [mm]"
        )

        ax.grid(
            True,
            alpha=0.3,
        )

        # Rotation
        ax = axes[
            row_idx,
            1,
        ]

        ax.plot(
            time_s,
            rotation_deg,
            linewidth=1.2,
        )

        ax.set_title(
            f"{rod_name} – Rotation"
        )

        ax.set_ylabel(
            "Rotation [deg]"
        )

        ax.grid(
            True,
            alpha=0.3,
        )

    # =========================================================================
    # Ball plots
    # =========================================================================

    valid_ball_rows = [
        row
        for row in ball_rows
        if row.get(
            "detected",
            False,
        )
    ]

    if valid_ball_rows:

        ball_frame_idx = np.asarray(
            [
                row["frame_idx"]
                for row in valid_ball_rows
            ],
            dtype=float,
        )

        ball_time_s = (
            ball_frame_idx
            / fps
        )

        ball_x_mm = np.asarray(
            [
                row["x_mm"]
                for row in valid_ball_rows
            ],
            dtype=float,
        )

        ball_y_mm = np.asarray(
            [
                row["y_mm"]
                for row in valid_ball_rows
            ],
            dtype=float,
        )

        # Ball X
        axes[3, 0].plot(
            ball_time_s,
            ball_x_mm,
            marker=".",
            markersize=3,
            linewidth=1.0,
        )

        # Ball Y
        axes[3, 1].plot(
            ball_time_s,
            ball_y_mm,
            marker=".",
            markersize=3,
            linewidth=1.0,
        )

    axes[3, 0].set_title(
        "Ball – x"
    )

    axes[3, 0].set_ylabel(
        "x [mm]"
    )

    axes[3, 0].set_xlabel(
        "Zeit [s]"
    )

    axes[3, 0].grid(
        True,
        alpha=0.3,
    )

    axes[3, 1].set_title(
        "Ball – y"
    )

    axes[3, 1].set_ylabel(
        "y [mm]"
    )

    axes[3, 1].set_xlabel(
        "Zeit [s]"
    )

    axes[3, 1].grid(
        True,
        alpha=0.3,
    )

    # Bottom x labels for rod plots are not necessary;
    # only final row gets explicit time labels.

    fig.suptitle(
        "In-Session QC",
        fontsize=15,
    )

    output_path = (
        output_dir
        / "in_session_qc_overview.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
    )

    if show_plot:
        manager = plt.get_current_fig_manager()

        try:
            # Qt backend
            manager.window.showMaximized()

        except AttributeError:
            try:
                # Tk backend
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