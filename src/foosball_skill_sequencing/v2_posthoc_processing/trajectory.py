"""Build the complete state trajectory from stored RAW BayerRG8 frames."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.foosball_skill_sequencing.v2_image_detection.v2_ball_detection import (
    ColorBallDetector,
    detect_ball,
)

from src.foosball_skill_sequencing.v2_image_detection.v2_rod_detection import (
    ROD_INDICES,
    ROD_NAMES,
    detect_live_rods,
    load_cv_config,
    open_rod_recorders,
)

from src.foosball_skill_sequencing.v2_image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    RodAngleZeroCalibration,
)

from src.foosball_skill_sequencing.v2_meta_templates.metadata_utils import (
    relative_posix,
)

from src.foosball_skill_sequencing.v2_meta_templates.metadata_writers.processing_meta import (
    build_csv_file_entry,
    write_processing_metadata,
)

from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import (
    load_world_scaling,
)

from .calibration_resolver import (
    CalibrationBundle,
)


BERLIN = ZoneInfo(
    "Europe/Berlin"
)


def _load_rod_zero(
    angle_zero_path: Path,
) -> AngleZeroPerRod:

    values = np.asarray(
        np.load(
            angle_zero_path,
            allow_pickle=False,
        ),
        dtype=np.float64,
    ).reshape(-1)

    if values.size != 4:
        raise ValueError(
            "Expected four rod zero angles, "
            f"got {values.size}."
        )

    return AngleZeroPerRod(
        rods={
            rod_index:
                RodAngleZeroCalibration(
                    angle_zero_deg=float(
                        values[i]
                    )
                )

            for i, rod_index
            in enumerate(
                ROD_INDICES
            )
        }
    )


def _iter_frames_from_mapping(
    frames_df: pd.DataFrame,
    raw_chunks_dir: Path,
):
    """
    Yield RAW frames in exactly the order defined by
    <run-id>_frames.csv.
    """

    required = {
        "frame_idx",
        "chunk_id",
        "index_in_chunk",
    }

    missing = (
        required
        - set(
            frames_df.columns
        )
    )

    if missing:
        raise ValueError(
            "Frames CSV is missing columns: "
            f"{sorted(missing)}"
        )

    current_chunk_id = None
    current_chunk = None

    for row in frames_df.itertuples(
        index=False
    ):

        chunk_id = int(
            row.chunk_id
        )

        index_in_chunk = int(
            row.index_in_chunk
        )

        if chunk_id != current_chunk_id:

            chunk_path = (
                raw_chunks_dir
                / f"chunk_{chunk_id:04d}.npy"
            )

            if not chunk_path.is_file():
                raise FileNotFoundError(
                    f"RAW chunk not found: {chunk_path}"
                )

            current_chunk = np.load(
                chunk_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            current_chunk_id = chunk_id

        if (
            current_chunk is None
            or index_in_chunk
            >= current_chunk.shape[0]
        ):
            raise IndexError(
                "Invalid frame mapping: "
                f"chunk={chunk_id}, "
                f"index={index_in_chunk}"
            )

        yield (
            int(
                row.frame_idx
            ),
            np.asarray(
                current_chunk[
                    index_in_chunk
                ]
            ),
        )


def build_trajectory(
    *,
    repo_root: Path,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    raw_chunks_dir: Path,
    frames_csv: Path,
    raw_metadata_path: Path,
    output_csv: Path,
    output_metadata: Path,
    state_detection_dir: Path,
    calibration: CalibrationBundle,
    device: str = "cuda:0",
) -> Path:
    """
    Build one trajectory CSV.

    In-session QC is deliberately not read or reused.
    The trajectory is always reconstructed from RAW chunks
    and the RAW frame/timestamp mapping.
    """

    started_at = datetime.now(
        tz=BERLIN
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    state_detection_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # PerRodPerFrame_Recorder uses append mode.
    # Therefore only POSTHOC rod-detection logs are removed
    # before a deliberate rerun.
    #
    # artifacts/in_session_qc is explicitly NOT touched.
    rod_log_dir = (
        state_detection_dir
        / "rod_cv_logs"
    )

    if rod_log_dir.exists():
        shutil.rmtree(
            rod_log_dir
        )

    ball_detection_csv = (
        state_detection_dir
        / f"{run_id}_ball_detection.csv"
    )

    ball_detection_csv.unlink(
        missing_ok=True
    )

    frames_df = pd.read_csv(
        frames_csv
    )

    if frames_df.empty:
        raise ValueError(
            f"Frames CSV is empty: {frames_csv}"
        )

    # =========================================================================
    # Historical calibration bundle
    # =========================================================================

    combined_map = np.load(
        calibration.camera_dir
        / "arrays"
        / "combined_map.npy",
        allow_pickle=False,
    )

    x_lines = np.asarray(
        np.load(
            calibration.camera_dir
            / "arrays"
            / "x_lines.npy",
            allow_pickle=False,
        ),
        dtype=np.int32,
    ).reshape(-1)

    if x_lines.size != 5:
        raise ValueError(
            "Expected five camera x_lines, "
            f"got {x_lines.size}."
        )

    # x_lines[0] belongs to bar_1_w.
    used_x_lines = x_lines[
        1:5
    ]

    angle_zero = _load_rod_zero(
        calibration.rod_dir
        / "arrays"
        / "angle_zero_deg.npy"
    )

    world_scaling = load_world_scaling(
        calibration.world_scaling_dir
    )

    # =========================================================================
    # CV configuration
    # =========================================================================

    cv_config_path = (
        repo_root
        / "configs"
        / "computer_vision"
        / "cv_config.yaml"
    )

    yolo_config_path = (
        repo_root
        / "configs"
        / "computer_vision"
        / "yolo_cfg_v1.yaml"
    )

    (
        rod_params,
        ref_marker,
        line_width_px,
    ) = load_cv_config(
        cv_config_path
    )

    ball_detector = ColorBallDetector(
        cfg_path=yolo_config_path,
        device=device,
    )

    rod_recorders = open_rod_recorders(
        state_detection_dir,
        run_id,
    )

    trajectory_rows = []
    ball_rows = []

    ball_missed = 0
    rod_missed = 0
    complete_state_frames = 0

    try:

        for (
            frame_idx,
            raw_frame,
        ) in _iter_frames_from_mapping(
            frames_df,
            Path(
                raw_chunks_dir
            ),
        ):

            # -----------------------------------------------------------------
            # Rod detection
            # -----------------------------------------------------------------

            rods = detect_live_rods(
                raw_frame,

                combined_map=
                    combined_map,

                used_x_lines=
                    used_x_lines,

                angle_zero_calibration=
                    angle_zero,

                params=
                    rod_params,

                ref_marker=
                    ref_marker,

                line_width_px=
                    line_width_px,

                recorders=
                    rod_recorders,

                world_scaling=
                    world_scaling,

                frame_index=
                    frame_idx,

                run_id=
                    run_id,
            )

            # -----------------------------------------------------------------
            # Ball detection
            # -----------------------------------------------------------------

            ball = detect_ball(
                raw_frame,

                combined_map=
                    combined_map,

                detector=
                    ball_detector,

                world_scaling=
                    world_scaling,
            )

            row = {
                "frame_idx":
                    frame_idx
            }

            # -----------------------------------------------------------------
            # Ball state
            # -----------------------------------------------------------------

            if ball is None:

                ball_missed += 1

                row.update(
                    {
                        "ball_x_px":
                            np.nan,

                        "ball_y_px":
                            np.nan,

                        "ball_x_mm":
                            np.nan,

                        "ball_y_mm":
                            np.nan,

                        "ball_width_px":
                            np.nan,

                        "ball_height_px":
                            np.nan,

                        "ball_confidence":
                            np.nan,
                    }
                )

                ball_rows.append(
                    {
                        "frame_idx":
                            frame_idx,

                        "detected":
                            False,

                        "x_px":
                            np.nan,

                        "y_px":
                            np.nan,

                        "x_mm":
                            np.nan,

                        "y_mm":
                            np.nan,

                        "width_px":
                            np.nan,

                        "height_px":
                            np.nan,

                        "confidence":
                            np.nan,
                    }
                )

            else:

                row.update(
                    {
                        "ball_x_px":
                            float(
                                ball[
                                    "x_px"
                                ]
                            ),

                        "ball_y_px":
                            float(
                                ball[
                                    "y_px"
                                ]
                            ),

                        "ball_x_mm":
                            float(
                                ball[
                                    "x_mm"
                                ]
                            ),

                        "ball_y_mm":
                            float(
                                ball[
                                    "y_mm"
                                ]
                            ),

                        "ball_width_px":
                            float(
                                ball[
                                    "width_px"
                                ]
                            ),

                        "ball_height_px":
                            float(
                                ball[
                                    "height_px"
                                ]
                            ),

                        "ball_confidence":
                            float(
                                ball[
                                    "confidence"
                                ]
                            ),
                    }
                )

                ball_rows.append(
                    {
                        "frame_idx":
                            frame_idx,

                        "detected":
                            True,

                        **{
                            key:
                                float(
                                    value
                                )

                            for key, value
                            in ball.items()
                        },
                    }
                )

            # -----------------------------------------------------------------
            # Rod states
            # -----------------------------------------------------------------

            frame_has_invalid_rod = False

            for rod in rods:

                rod_name = str(
                    rod[
                        "rod_name"
                    ]
                )

                y_px = float(
                    rod[
                        "y_trans_px"
                    ]
                )

                y_mm = float(
                    rod[
                        "y_trans_mm"
                    ]
                )

                angle = float(
                    rod[
                        "angle_calibrated_deg"
                    ]
                )

                angle_unwrapped = float(
                    rod[
                        "angle_calibrated_unwrapped_deg"
                    ]
                )

                if not np.all(
                    np.isfinite(
                        [
                            y_px,
                            y_mm,
                            angle,
                            angle_unwrapped,
                        ]
                    )
                ):
                    frame_has_invalid_rod = True

                row[
                    f"{rod_name}_y_trans_px"
                ] = y_px

                row[
                    f"{rod_name}_y_trans_mm"
                ] = y_mm

                row[
                    f"{rod_name}_angle_combined_deg"
                ] = angle

                row[
                    f"{rod_name}_angle_combined_unwrapped_deg"
                ] = angle_unwrapped

            if frame_has_invalid_rod:
                rod_missed += 1

            if (
                ball is not None
                and not frame_has_invalid_rod
            ):
                complete_state_frames += 1

            trajectory_rows.append(
                row
            )

    finally:

        for recorder in rod_recorders.values():
            recorder.close()

    # =========================================================================
    # Merge state and RAW timing data
    # =========================================================================

    state_df = pd.DataFrame(
        trajectory_rows
    )

    if len(
        state_df
    ) != len(
        frames_df
    ):
        raise RuntimeError(
            "Trajectory length mismatch: "
            f"state={len(state_df)}, "
            f"frames={len(frames_df)}"
        )

    state_df = state_df.drop(
        columns=[
            "frame_idx"
        ]
    )

    trajectory_df = pd.concat(
        [
            frames_df.reset_index(
                drop=True
            ),

            state_df.reset_index(
                drop=True
            ),
        ],
        axis=1,
    )

    trajectory_df.to_csv(
        output_csv,
        index=False,
    )

    pd.DataFrame(
        ball_rows
    ).to_csv(
        ball_detection_csv,
        index=False,
    )

    rod_logs = sorted(
        (
            state_detection_dir
            / "rod_cv_logs"
        ).glob(
            "*.csv"
        )
    )

    intermediate_files = [
        ball_detection_csv,
        *rod_logs,
    ]

    # =========================================================================
    # Metadata
    # =========================================================================

    total_frames = int(
        len(
            trajectory_df
        )
    )

    score = (
        float(
            complete_state_frames
            / total_frames
        )
        if total_frames
        else 0.0
    )

    ended_at = datetime.now(
        tz=BERLIN
    )

    file_entry = build_csv_file_entry(
        csv_path=
            output_csv,

        dataframe=
            trajectory_df,

        data_root=
            data_root,

        name=
            f"{run_id}_trajectory",

        role=
            "state_trajectory",

        description=(
            "Frame-wise observed foosball state reconstructed "
            "from RAW camera frames, including ball position "
            "and calibrated rod states."
        ),
    )

    parameters = {
        "methods_used": {
            "rod_detection": {
                "implementation":
                    "v2_image_detection.v2_rod_detection",

                "input_pixel_format":
                    "BayerRG8",

                "cv_config":
                    relative_posix(
                        cv_config_path,
                        repo_root,
                    ),
            },

            "ball_detection": {
                "implementation":
                    "v2_image_detection.v2_ball_detection",

                "input_pixel_format":
                    "BayerRG8",

                "yolo_config":
                    relative_posix(
                        yolo_config_path,
                        repo_root,
                    ),

                "model_pipeline":
                    "original color-trained YOLO after BayerRG8 demosaicing",

                "device":
                    device,
            },
        },

        "calibration_resolution": {
            "strategy":
                "historical_calibration_timeline",

            "timeline_path":
                relative_posix(
                    calibration.timeline_path,
                    repo_root,
                ),

            "effective_from":
                calibration.effective_from.isoformat(),

            "active_pointer_used":
                False,

            "note": (
                "Dataset-specific historical assignment. "
                "A later-created world scaling may be valid "
                "from the earlier referenced rod-calibration "
                "timestamp; the active calibration pointer "
                "is not used."
            ),
        },

        "calibrations_used": {
            "camera_calib_id":
                calibration.camera_calib_id,

            "ball_calib_id":
                calibration.ball_calib_id,

            "rod_calib_id":
                calibration.rod_calib_id,

            "world_scaling_id":
                calibration.world_scaling_id,
        },

        "intermediate_steps": [
            {
                "path":
                    relative_posix(
                        path,
                        data_root,
                    ),

                "stored":
                    True,

                "role":
                    "intermediate_detection_log",
            }

            for path
            in intermediate_files
        ],

        "in_session_qc_used":
            False,
    }

    quality = {
        "status":
            (
                "passed"
                if (
                    ball_missed == 0
                    and rod_missed == 0
                )
                else "warning"
            ),

        "score":
            score,

        "metrics": [
            {
                "name":
                    "num_frames_total",

                "value":
                    total_frames,

                "unit":
                    "frames",

                "description":
                    "Total number of frames processed into the trajectory.",
            },

            {
                "name":
                    "num_frames_rod_detection_missed",

                "value":
                    int(
                        rod_missed
                    ),

                "unit":
                    "frames",

                "description":
                    "Frames containing at least one non-finite rod state.",
            },

            {
                "name":
                    "num_frames_ball_detection_missed",

                "value":
                    int(
                        ball_missed
                    ),

                "unit":
                    "frames",

                "description":
                    "Frames without a selected ball detection.",
            },
        ],

        "exclusion_reason":
            None,

        "notes":
            None,
    }

    write_processing_metadata(
        processing_level=
            "trajectory",

        output_path=
            output_metadata,

        source_metadata_path=
            raw_metadata_path,

        data_root=
            data_root,

        repo_root=
            repo_root,

        session_id=
            session_id,

        skill_id=
            skill_id,

        run_id=
            run_id,

        started_at=
            started_at,

        ended_at=
            ended_at,

        parameters=
            parameters,

        files=[
            file_entry
        ],

        integrity_files=[
            output_csv,
            *intermediate_files,
        ],

        integrity_base_dir=
            output_csv.parent,

        integrity_scope=
            "trajectory_processing_files",

        quality=
            quality,
    )

    return output_csv