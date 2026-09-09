"""
Pixel-to-millimetre scaling utilities for ball and rod coordinates.

This module contains only the mathematical computation of scaling parameters. Loading and saving calibration artifacts is handled by the corresponding runner.
"""

import numpy as np

def compute_ball_scaling(
    ball_points_px: np.ndarray,
    ball_points_mm: np.ndarray,
) -> dict[str, float]:
    """
    Compute global pixel-to-millimetre scaling parameters for the ball.
    The four calibration points must be provided in the following order:
        0: top_left
        1: top_right
        2: bottom_right
        3: bottom_left

    :param ball_points_px: Calibration-point coordinates in pixels with shape (4, 2).
    :param ball_points_mm: Corresponding calibration-point coordinates in millimetres with shape (4, 2).

    :return dict[str, float]: Ball-coordinate offsets, scaling factors and calibration boundaries.
    """

    ball_points_px = np.asarray(ball_points_px,dtype=np.float64)
    ball_points_mm = np.asarray(ball_points_mm,dtype=np.float64)

    if ball_points_px.shape != (4, 2):
        raise ValueError(f"ball_points_px must have shape (4, 2), got {ball_points_px.shape}.")
    if ball_points_mm.shape != (4, 2):
        raise ValueError(f"ball_points_mm must have shape (4, 2), got {ball_points_mm.shape}.")

    top_left = 0
    top_right = 1
    bottom_right = 2
    bottom_left = 3

    # Determine the mean image-coordinate boundaries from the corner points.
    x_left_px = float((ball_points_px[top_left, 0] + ball_points_px[bottom_left, 0]) / 2.0)
    x_right_px = float((ball_points_px[top_right, 0] + ball_points_px[bottom_right, 0]) / 2.0)
    y_top_px = float((ball_points_px[top_left, 1] + ball_points_px[top_right, 1]) / 2.0)
    y_bottom_px = float((ball_points_px[bottom_left, 1] + ball_points_px[bottom_right, 1]) / 2.0)

    # Determine the corresponding world-coordinate boundaries.
    x_left_mm = float((ball_points_mm[top_left, 0] + ball_points_mm[bottom_left, 0]) / 2.0)
    x_right_mm = float((ball_points_mm[top_right, 0] + ball_points_mm[bottom_right, 0]) / 2.0)
    y_top_mm = float((ball_points_mm[top_left, 1] + ball_points_mm[top_right, 1]) / 2.0)
    y_bottom_mm = float((ball_points_mm[bottom_left, 1] + ball_points_mm[bottom_right, 1]) / 2.0)

    if np.isclose(x_right_px,x_left_px):
        raise ZeroDivisionError("Ball calibration has zero x pixel range.")

    if np.isclose(y_bottom_px,y_top_px):
        raise ZeroDivisionError("Ball calibration has zero y pixel range.")

    # Compute image-coordinate offsets and pixel-to-millimetre scale factors.
    o_x_px_ball = float((x_right_px + x_left_px) / 2.0)
    o_y_px_ball = float((y_bottom_px + y_top_px) / 2.0)
    k_x_mm_per_px_ball = float((x_right_mm - x_left_mm) / (x_right_px - x_left_px))
    k_y_mm_per_px_ball = float((y_bottom_mm - y_top_mm) / (y_bottom_px - y_top_px))

    return {
        "o_x_px_ball": o_x_px_ball,
        "o_y_px_ball": o_y_px_ball,
        "k_x_mm_per_px_ball": k_x_mm_per_px_ball,
        "k_y_mm_per_px_ball": k_y_mm_per_px_ball,

        # Include calibration boundaries for metadata and validation.
        "x_left_px": x_left_px,
        "x_right_px": x_right_px,
        "y_top_px": y_top_px,
        "y_bottom_px": y_bottom_px,
        "x_left_mm": x_left_mm,
        "x_right_mm": x_right_mm,
        "y_top_mm": y_top_mm,
        "y_bottom_mm": y_bottom_mm,
    }


def compute_rod_scaling(
    upper_stop_y_px: np.ndarray,
    lower_stop_y_px: np.ndarray,
    y_min_mm: np.ndarray,
    y_max_mm: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute rod-specific pixel-to-millimetre scaling parameters.

    The upper mechanical stop corresponds to ``y_min_mm`` and the lower mechanical stop corresponds to ``y_max_mm``.

    :param upper_stop_y_px: Rod positions in pixels at the upper mechanical stops.
    :param lower_stop_y_px: Rod positions in pixels at the lower mechanical stops.
    :param y_min_mm: Minimum rod translations in millimetres.
    :param y_max_mm: Maximum rod translations in millimetres.

    :return dict[str, np.ndarray]: Rod-specific image-coordinate offsets and pixel-to-millimetre scaling factors.
    """

    upper_stop_y_px = np.asarray(upper_stop_y_px,dtype=np.float64)
    lower_stop_y_px = np.asarray(lower_stop_y_px,dtype=np.float64)
    y_min_mm = np.asarray(y_min_mm,dtype=np.float64)
    y_max_mm = np.asarray(y_max_mm,dtype=np.float64)

    if not upper_stop_y_px.shape == lower_stop_y_px.shape == y_min_mm.shape == y_max_mm.shape:
        raise ValueError("All rod calibration arrays must have identical shape.")

    pixel_range = (lower_stop_y_px - upper_stop_y_px)

    if np.any(np.isclose(pixel_range,0.0,)):
        raise ZeroDivisionError("At least one rod has zero pixel range.")

    o_y_px_rods = (lower_stop_y_px + upper_stop_y_px) / 2.0
    k_y_mm_per_px_rods = (y_max_mm - y_min_mm) / pixel_range

    return {
        "o_y_px_rods": o_y_px_rods.astype(np.float64),
        "k_y_mm_per_px_rods": k_y_mm_per_px_rods.astype(np.float64),
    }