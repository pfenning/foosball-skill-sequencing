"""
Rod calibration for the foosball vision system.

The calibration determines, for each of the four relevant rods:

- translation position at the upper mechanical stop [px],
- translation position at the lower mechanical stop [px],
- measured rotation angle at both stops [deg],
- angular zero position [deg].

Pixel-to-millimetre conversion is intentionally NOT performed here.
It is handled centrally by the world-scaling module.
"""

from __future__ import annotations

import numpy as np

from src.foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    QcCvParams,
    estimate_translation_and_rotation,
)


# x_lines contains five visible rods.
# The first one is not part of the system to be calibrated.
ROD_INDICES = (1, 2, 3, 4)

ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)


def circular_midpoint_deg(
    angle_a_deg: float,
    angle_b_deg: float,
) -> float:
    """
    Compute the circular midpoint of two angles.

    This is mathematically identical to the previous rod calibration.
    """

    a = np.deg2rad(
        angle_a_deg
    )

    b = np.deg2rad(
        angle_b_deg
    )

    x = (
        np.cos(a)
        + np.cos(b)
    )

    y = (
        np.sin(a)
        + np.sin(b)
    )

    angle = np.rad2deg(
        np.arctan2(
            y,
            x,
        )
    )

    return float(
        np.mod(
            angle,
            360.0,
        )
    )


def estimate_rod_state(
    image_gray: np.ndarray,
    *,
    x_line: float,
    rod_index: int,
    line_width: int,
    ref_marker: np.ndarray,
    params: QcCvParams,
) -> tuple[float, float]:
    """
    Determine translation and raw rotation angle for one rod.

    Returns
    -------
    y_px:
        Translation position in calibrated image coordinates.

    angle_deg:
        Combined Gray-code/phase rotation angle before zero correction.
    """

    outputs, _ = estimate_translation_and_rotation(
        image_gray,
        x_line=int(
            round(
                float(x_line)
            )
        ),
        line_width=int(
            line_width
        ),
        ref_marker=ref_marker,
        rod_index=int(
            rod_index
        ),
        params=params,
    )

    (
        _pos_int_px,
        angle_deg,
        _phase_corrected,
        y_px,
    ) = outputs

    return (
        float(y_px),
        float(angle_deg),
    )


def calibrate_rods(
    upper_image_gray: np.ndarray,
    lower_image_gray: np.ndarray,
    *,
    x_lines_all: np.ndarray,
    line_width: int,
    ref_marker: np.ndarray,
    params: QcCvParams,
) -> dict:
    """
    Calibrate the four relevant foosball rods.

    The first entry of ``x_lines_all`` is intentionally ignored.

    Parameters
    ----------
    upper_image_gray:
        Calibrated image with all four rods at the upper mechanical stop.

    lower_image_gray:
        Calibrated image with all four rods at the lower mechanical stop.

    x_lines_all:
        Five rod x-coordinates from camera calibration.

    line_width:
        Width of the vertical rod ROI.

    ref_marker:
        Translation-marker reference signal.

    params:
        Parameters of the rod translation/rotation algorithm.
    """

    x_lines_all = np.asarray(
        x_lines_all,
        dtype=np.float32,
    ).reshape(-1)

    if x_lines_all.size != 5:
        raise ValueError(
            "Expected exactly five x_lines from "
            f"camera calibration, got {x_lines_all.size}."
        )

    # IMPORTANT:
    # Ignore the first visible rod.
    x_lines = x_lines_all[
        1:5
    ]

    n_rods = len(
        ROD_NAMES
    )

    upper_y_px = np.zeros(
        n_rods,
        dtype=np.float32,
    )

    lower_y_px = np.zeros(
        n_rods,
        dtype=np.float32,
    )

    upper_angle_deg = np.zeros(
        n_rods,
        dtype=np.float32,
    )

    lower_angle_deg = np.zeros(
        n_rods,
        dtype=np.float32,
    )

    angle_zero_deg = np.zeros(
        n_rods,
        dtype=np.float32,
    )

    for local_index, (
        rod_name,
        rod_index,
        x_line,
    ) in enumerate(
        zip(
            ROD_NAMES,
            ROD_INDICES,
            x_lines,
        )
    ):

        # -----------------------------------------------------
        # Upper mechanical stop
        # -----------------------------------------------------

        (
            y_upper,
            angle_upper,
        ) = estimate_rod_state(
            upper_image_gray,
            x_line=float(
                x_line
            ),
            rod_index=rod_index,
            line_width=line_width,
            ref_marker=ref_marker,
            params=params,
        )

        # -----------------------------------------------------
        # Lower mechanical stop
        # -----------------------------------------------------

        (
            y_lower,
            angle_lower,
        ) = estimate_rod_state(
            lower_image_gray,
            x_line=float(
                x_line
            ),
            rod_index=rod_index,
            line_width=line_width,
            ref_marker=ref_marker,
            params=params,
        )

        # -----------------------------------------------------
        # Angular zero
        #
        # MATHEMATICALLY IDENTICAL TO PREVIOUS CALIBRATION.
        # -----------------------------------------------------

        angle_zero = circular_midpoint_deg(
            angle_upper,
            angle_lower,
        )

        upper_y_px[
            local_index
        ] = y_upper

        lower_y_px[
            local_index
        ] = y_lower

        upper_angle_deg[
            local_index
        ] = angle_upper

        lower_angle_deg[
            local_index
        ] = angle_lower

        angle_zero_deg[
            local_index
        ] = angle_zero

        print(
            f"{rod_name:>8} | "
            f"upper={y_upper:8.3f} px | "
            f"lower={y_lower:8.3f} px | "
            f"angle upper={angle_upper:8.3f} deg | "
            f"angle lower={angle_lower:8.3f} deg | "
            f"zero={angle_zero:8.3f} deg"
        )

    # ---------------------------------------------------------
    # Basic validation
    # ---------------------------------------------------------

    if (
        not np.all(
            np.isfinite(
                upper_y_px
            )
        )
        or not np.all(
            np.isfinite(
                lower_y_px
            )
        )
    ):
        raise ValueError(
            "Non-finite rod translation values detected."
        )

    if np.any(
        np.abs(
            lower_y_px
            - upper_y_px
        )
        < 1e-6
    ):
        raise ValueError(
            "At least one rod has identical upper "
            "and lower translation positions."
        )

    return {
        "rod_names": list(
            ROD_NAMES
        ),

        "rod_indices": list(
            ROD_INDICES
        ),

        "x_lines_px": x_lines,

        "upper_y_px": upper_y_px,
        "lower_y_px": lower_y_px,

        "upper_angle_deg": upper_angle_deg,
        "lower_angle_deg": lower_angle_deg,

        "angle_zero_deg": angle_zero_deg,
    }