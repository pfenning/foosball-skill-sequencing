"""
Rod calibration utilities for the foosball vision system.
For each relevant rod, the calibration determines the translation position and measured rotation angle at both mechanical stops as well as the resulting angular zero position.
Pixel-to-millimetre conversion is handled separately by the world-scaling module.
"""

import numpy as np

from src.foosball_skill_sequencing.image_detection.utilities.algorithms_transl_rot import (
    QcCvParams,
    estimate_translation_and_rotation,
)


# Indices of the four rods used for calibration.
# The first of the five visible rods is excluded.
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
    Compute the circular midpoint between two angles in degrees.

    :param angle_a_deg: First angle in degrees.
    :param angle_b_deg: Second angle in degrees.

    :return float: Circular midpoint in the range [0, 360).
    """

    a = np.deg2rad(angle_a_deg)
    b = np.deg2rad(angle_b_deg)
    x = (np.cos(a) + np.cos(b))
    y = (np.sin(a) + np.sin(b))

    angle = np.rad2deg(np.arctan2(y,x))

    return float(np.mod(angle,360.0))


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
    Estimate the translation position and raw rotation angle of one rod.

    :param image_gray: Grayscale image used for rod-state estimation.
    :param x_line: Horizontal image coordinate of the rod centerline.
    :param rod_index: Rod index used by the translation and rotation algorithm.
    :param line_width: Width of the vertical rod region of interest.
    :param ref_marker: Reference signal of the translation marker.
    :param params: Parameters of the translation and rotation algorithm.

    :return tuple[float, float]: Translation position in pixels and combined Gray-code/phase rotation angle in degrees before zero correction.
    """

    outputs, _ = estimate_translation_and_rotation(image_gray,
                                                   x_line=int(round(float(x_line))),
                                                   line_width=int(line_width),
                                                   ref_marker=ref_marker,
                                                   rod_index=int(rod_index),
                                                   params=params,
                                                   )
    _pos_int_px,angle_deg,_phase_corrected,y_px, = outputs

    return float(y_px),float(angle_deg)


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
    Calibrate translation limits and angular zero positions of all relevant rods.

    The first entry of ``x_lines_all`` corresponds to a visible rod that is not part of the calibrated system and is therefore ignored.

    :param upper_image_gray: Calibrated image with all relevant rods at the upper mechanical stop.
    :param lower_image_gray: Calibrated image with all relevant rods at the lower mechanical stop.
    :param x_lines_all: Five rod centerline coordinates obtained from camera calibration.
    :param line_width: Width of the vertical rod region of interest.
    :param ref_marker: Reference signal of the translation marker.
    :param params: Parameters of the translation and rotation algorithm.

    :return dict: Rod names, indices and image coordinates together with translation positions, measured rotation angles and angular zero positions.
    """

    x_lines_all = np.asarray(x_lines_all,dtype=np.float32).reshape(-1)

    if x_lines_all.size != 5:
        raise ValueError(f"Expected exactly five x_lines from camera calibration, got {x_lines_all.size}.")

    # Exclude the first visible rod from calibration.
    x_lines = x_lines_all[1:5]
    n_rods = len(ROD_NAMES)

    upper_y_px = np.zeros(n_rods,dtype=np.float32)
    lower_y_px = np.zeros(n_rods,dtype=np.float32)

    upper_angle_deg = np.zeros(n_rods,dtype=np.float32)
    lower_angle_deg = np.zeros(n_rods,dtype=np.float32)

    angle_zero_deg = np.zeros(n_rods,dtype=np.float32)

    for local_index, (rod_name,rod_index,x_line) in enumerate(zip(ROD_NAMES,ROD_INDICES,x_lines)):

        # Estimate the rod state at the upper mechanical stop.
        y_upper, angle_upper = estimate_rod_state(upper_image_gray,
                                                  x_line=float(x_line),
                                                  rod_index=rod_index,
                                                  line_width=line_width,
                                                  ref_marker=ref_marker,
                                                  params=params,
        )

        # Estimate the rod state at the lower mechanical stop.
        y_lower,angle_lower = estimate_rod_state(lower_image_gray,
                                                 x_line=float(x_line),
                                                 rod_index=rod_index,
                                                 line_width=line_width,
                                                 ref_marker=ref_marker,
                                                 params=params,
                                                 )

        # Define the angular zero as the circular midpoint of both stop angles.
        angle_zero = circular_midpoint_deg(angle_upper,angle_lower)

        upper_y_px[local_index] = y_upper
        lower_y_px[local_index] = y_lower

        upper_angle_deg[local_index] = angle_upper
        lower_angle_deg[local_index] = angle_lower

        angle_zero_deg[local_index] = angle_zero

        print(
            f"{rod_name:>8} | "
            f"upper={y_upper:8.3f} px | "
            f"lower={y_lower:8.3f} px | "
            f"angle upper={angle_upper:8.3f} deg | "
            f"angle lower={angle_lower:8.3f} deg | "
            f"zero={angle_zero:8.3f} deg"
        )

    # Validate the resulting translation calibration values.
    if not np.all(np.isfinite(upper_y_px)) or not np.all(np.isfinite(lower_y_px)):
        raise ValueError("Non-finite rod translation values detected.")

    if np.any(np.abs(lower_y_px - upper_y_px) < 1e-6):
        raise ValueError("At least one rod has identical upper and lower translation positions.")

    return {"rod_names": list(ROD_NAMES),
            "rod_indices": list(ROD_INDICES),
            "x_lines_px": x_lines,

            "upper_y_px": upper_y_px,
            "lower_y_px": lower_y_px,

            "upper_angle_deg": upper_angle_deg,
            "lower_angle_deg": lower_angle_deg,

            "angle_zero_deg": angle_zero_deg,
    }