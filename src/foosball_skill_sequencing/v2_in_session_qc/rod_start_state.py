"""
Determine and log rod start states for every recorded run.

For each rod, translation and rotation are estimated from the first five
camera frames. The stored start state is the median of these five values.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from src.foosball_skill_sequencing.v2_image_detection.v2_rod_detection import (
    ROD_INDICES,
    ROD_NAMES,
    load_cv_config,
    open_rod_recorders,
)

from src.foosball_skill_sequencing.v2_image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    RodAngleZeroCalibration,
    estimate_and_log,
)

from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)

from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import (
    load_world_scaling,
)

from .qc_utils import (
    find_chunk_paths,
    write_rod_start_positions,
)


N_START_FRAMES = 5


def _load_active_paths(
    repo_root: Path,
) -> dict[str, Path]:
    """Resolve active calibration files."""

    registry_path = (
        repo_root
        / "artifacts"
        / "registry"
        / "active_calibration_pointer.json"
    )

    payload = json.loads(
        registry_path.read_text(
            encoding="utf-8"
        )
    )

    camera_dir = (
        repo_root
        / "artifacts"
        / "calibrations"
        / payload["camera_calib_id"]
    )

    rod_dir = (
        repo_root
        / "artifacts"
        / "calibrations"
        / payload["rod_calib_id"]
    )

    world_scaling_dir = (
        repo_root
        / "artifacts"
        / "world_scaling"
        / payload["world_scaling_id"]
    )

    return {
        "combined_map":
            camera_dir
            / "arrays"
            / "combined_map.npy",

        "x_lines":
            camera_dir
            / "arrays"
            / "x_lines.npy",

        "angle_zero":
            rod_dir
            / "arrays"
            / "angle_zero_deg.npy",

        "world_scaling":
            world_scaling_dir,

        "cv_config":
            repo_root
            / "configs"
            / "computer_vision"
            / "cv_config.yaml",
    }


def _build_angle_zero(
    angle_zero_deg: np.ndarray,
) -> AngleZeroPerRod:
    """Build rod-specific angle-zero calibration."""

    values = np.asarray(
        angle_zero_deg,
        dtype=np.float64,
    ).reshape(-1)

    if values.size != 4:
        raise ValueError(
            "Expected four rod angle-zero values."
        )

    return AngleZeroPerRod(
        rods={
            rod_index:
                RodAngleZeroCalibration(
                    angle_zero_deg=float(
                        values[index]
                    )
                )

            for index, rod_index
            in enumerate(
                ROD_INDICES
            )
        }
    )


def log_rod_start_state(
    *,
    repo_root: str | Path,
    raw_chunks_dir: str | Path,
    in_session_logging_dir: str | Path,
    skill_id: str,
    run_id: str,
) -> Path:
    """
    Determine and store rod start positions for one run.

    Exactly the first five frames of the run are evaluated.
    """

    repo_root = Path(
        repo_root
    ).resolve()

    active = _load_active_paths(
        repo_root
    )

    combined_map = np.load(
        active["combined_map"],
        allow_pickle=False,
    )

    x_lines = np.asarray(
        np.load(
            active["x_lines"],
            allow_pickle=False,
        ),
        dtype=np.int32,
    ).reshape(-1)

    # x_lines[0] belongs to W1.
    used_x_lines = (
        x_lines[1:5]
    )

    angle_zero = _build_angle_zero(
        np.load(
            active["angle_zero"],
            allow_pickle=False,
        )
    )

    world_scaling = load_world_scaling(
        active["world_scaling"]
    )

    (
        rod_params,
        ref_marker,
        line_width_px,
    ) = load_cv_config(
        active["cv_config"]
    )

    # Recorder must persist across all five start frames
    # so angular unwrapping remains continuous.
    recorder_output_dir = (
        Path(in_session_logging_dir)
        / ".start_state_temp"
    )

    rod_recorders = open_rod_recorders(
        recorder_output_dir,
        run_id,
    )

    rod_rows = []

    frame_idx = 0

    try:

        for chunk_path in find_chunk_paths(
            raw_chunks_dir
        ):

            chunk = np.load(
                chunk_path,
                mmap_mode="r",
                allow_pickle=False,
            )

            for index_in_chunk in range(
                chunk.shape[0]
            ):

                if frame_idx >= N_START_FRAMES:
                    break

                raw_frame = np.asarray(
                    chunk[
                        index_in_chunk
                    ]
                )

                frame_bgr = bayer_rg8_to_bgr(
                    raw_frame
                )

                frame_gray = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2GRAY,
                )

                calibrated_gray = cv2.remap(
                    frame_gray,
                    combined_map,
                    None,
                    cv2.INTER_LINEAR,
                ).astype(
                    np.float32
                )

                for (
                    rod_name,
                    rod_index,
                    x_line,
                ) in zip(
                    ROD_NAMES,
                    ROD_INDICES,
                    used_x_lines,
                ):

                    (
                        outputs,
                        cv_row,
                    ) = estimate_and_log(
                        rod_recorders[
                            rod_index
                        ],

                        run_id=run_id,
                        frame_idx=frame_idx,

                        img_gray=(
                            calibrated_gray
                        ),

                        x_line=int(
                            x_line
                        ),

                        line_width=int(
                            line_width_px
                        ),

                        ref_marker=(
                            ref_marker
                        ),

                        rod_index=int(
                            rod_index
                        ),

                        params=(
                            rod_params
                        ),

                        angle_zero_deg=(
                            angle_zero
                        ),
                    )

                    (
                        _,
                        _,
                        _,
                        y_trans_px,
                    ) = outputs

                    y_trans_mm = (
                        world_scaling
                        .rod_y_px_to_mm(
                            float(
                                y_trans_px
                            ),
                            rod_name=(
                                rod_name
                            ),
                        )
                    )

                    rod_rows.append(
                        {
                            "frame_idx":
                                frame_idx,

                            "rod_name":
                                rod_name,

                            "y_trans_mm":
                                float(
                                    y_trans_mm
                                ),

                            "angle_calibrated_unwrapped_deg":
                                float(
                                    cv_row[
                                        "angle_comb_calib_unwrapped"
                                    ]
                                ),
                        }
                    )

                frame_idx += 1

            if frame_idx >= N_START_FRAMES:
                break

    finally:

        for recorder in (
            rod_recorders.values()
        ):
            recorder.close()


    if frame_idx < N_START_FRAMES:
        raise RuntimeError(
            "Could not read five frames "
            "for rod start-state calculation."
        )


    output_path = write_rod_start_positions(
        in_session_logging_dir=(
            in_session_logging_dir
        ),

        skill_id=skill_id,

        run_id=run_id,

        rod_rows=rod_rows,
    )


    print()
    print("[ROD START STATE]")
    print(
        f"  frames used: {frame_idx}"
    )
    print(
        f"  written:     {output_path}"
    )


    return output_path