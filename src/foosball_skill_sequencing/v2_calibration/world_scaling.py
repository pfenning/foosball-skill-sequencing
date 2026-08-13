"""
Pixel-to-millimetre scaling for ball and rod coordinates.

The module contains only the mathematical computation of the scaling
parameters. Loading and saving calibration artifacts is handled by the
corresponding runner.
"""

from __future__ import annotations

import numpy as np


def compute_ball_scaling(
    ball_points_px: np.ndarray,
    ball_points_mm: np.ndarray,
) -> dict[str, float]:
    """
    Compute global pixel-to-millimetre scaling for the ball.

    Point order must be:

        0: top_left
        1: top_right
        2: bottom_right
        3: bottom_left

    The calculation is mathematically identical to the previous
    world-scaling implementation.
    """

    ball_points_px = np.asarray(
        ball_points_px,
        dtype=np.float64,
    )

    ball_points_mm = np.asarray(
        ball_points_mm,
        dtype=np.float64,
    )

    if ball_points_px.shape != (4, 2):
        raise ValueError(
            "ball_points_px must have shape (4, 2), "
            f"got {ball_points_px.shape}."
        )

    if ball_points_mm.shape != (4, 2):
        raise ValueError(
            "ball_points_mm must have shape (4, 2), "
            f"got {ball_points_mm.shape}."
        )

    top_left = 0
    top_right = 1
    bottom_right = 2
    bottom_left = 3

    # ---------------------------------------------------------
    # Mean image boundaries
    # ---------------------------------------------------------

    x_left_px = float(
        (
            ball_points_px[top_left, 0]
            + ball_points_px[bottom_left, 0]
        )
        / 2.0
    )

    x_right_px = float(
        (
            ball_points_px[top_right, 0]
            + ball_points_px[bottom_right, 0]
        )
        / 2.0
    )

    y_top_px = float(
        (
            ball_points_px[top_left, 1]
            + ball_points_px[top_right, 1]
        )
        / 2.0
    )

    y_bottom_px = float(
        (
            ball_points_px[bottom_left, 1]
            + ball_points_px[bottom_right, 1]
        )
        / 2.0
    )

    # ---------------------------------------------------------
    # Corresponding world-coordinate boundaries
    # ---------------------------------------------------------

    x_left_mm = float(
        (
            ball_points_mm[top_left, 0]
            + ball_points_mm[bottom_left, 0]
        )
        / 2.0
    )

    x_right_mm = float(
        (
            ball_points_mm[top_right, 0]
            + ball_points_mm[bottom_right, 0]
        )
        / 2.0
    )

    y_top_mm = float(
        (
            ball_points_mm[top_left, 1]
            + ball_points_mm[top_right, 1]
        )
        / 2.0
    )

    y_bottom_mm = float(
        (
            ball_points_mm[bottom_left, 1]
            + ball_points_mm[bottom_right, 1]
        )
        / 2.0
    )

    if np.isclose(
        x_right_px,
        x_left_px,
    ):
        raise ZeroDivisionError(
            "Ball calibration has zero x pixel range."
        )

    if np.isclose(
        y_bottom_px,
        y_top_px,
    ):
        raise ZeroDivisionError(
            "Ball calibration has zero y pixel range."
        )

    # ---------------------------------------------------------
    # Scaling parameters
    # ---------------------------------------------------------

    o_x_px_ball = float(
        (
            x_right_px
            + x_left_px
        )
        / 2.0
    )

    o_y_px_ball = float(
        (
            y_bottom_px
            + y_top_px
        )
        / 2.0
    )

    k_x_mm_per_px_ball = float(
        (
            x_right_mm
            - x_left_mm
        )
        /
        (
            x_right_px
            - x_left_px
        )
    )

    k_y_mm_per_px_ball = float(
        (
            y_bottom_mm
            - y_top_mm
        )
        /
        (
            y_bottom_px
            - y_top_px
        )
    )

    return {
        "o_x_px_ball":
            o_x_px_ball,

        "o_y_px_ball":
            o_y_px_ball,

        "k_x_mm_per_px_ball":
            k_x_mm_per_px_ball,

        "k_y_mm_per_px_ball":
            k_y_mm_per_px_ball,

        # Useful for metadata / validation:
        "x_left_px":
            x_left_px,

        "x_right_px":
            x_right_px,

        "y_top_px":
            y_top_px,

        "y_bottom_px":
            y_bottom_px,

        "x_left_mm":
            x_left_mm,

        "x_right_mm":
            x_right_mm,

        "y_top_mm":
            y_top_mm,

        "y_bottom_mm":
            y_bottom_mm,
    }


def compute_rod_scaling(
    upper_stop_y_px: np.ndarray,
    lower_stop_y_px: np.ndarray,
    y_min_mm: np.ndarray,
    y_max_mm: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Compute rod-specific pixel-to-millimetre scaling.

    ``upper_stop_y_px`` corresponds to ``y_min_mm``.
    ``lower_stop_y_px`` corresponds to ``y_max_mm``.

    The calculation is mathematically identical to the previous
    world-scaling implementation.
    """

    upper_stop_y_px = np.asarray(
        upper_stop_y_px,
        dtype=np.float64,
    )

    lower_stop_y_px = np.asarray(
        lower_stop_y_px,
        dtype=np.float64,
    )

    y_min_mm = np.asarray(
        y_min_mm,
        dtype=np.float64,
    )

    y_max_mm = np.asarray(
        y_max_mm,
        dtype=np.float64,
    )

    if not (
        upper_stop_y_px.shape
        == lower_stop_y_px.shape
        == y_min_mm.shape
        == y_max_mm.shape
    ):
        raise ValueError(
            "All rod calibration arrays must have identical shape."
        )

    pixel_range = (
        lower_stop_y_px
        - upper_stop_y_px
    )

    if np.any(
        np.isclose(
            pixel_range,
            0.0,
        )
    ):
        raise ZeroDivisionError(
            "At least one rod has zero pixel range."
        )

    o_y_px_rods = (
        lower_stop_y_px
        + upper_stop_y_px
    ) / 2.0

    k_y_mm_per_px_rods = (
        y_max_mm
        - y_min_mm
    ) / pixel_range

    return {
        "o_y_px_rods":
            o_y_px_rods.astype(
                np.float64
            ),

        "k_y_mm_per_px_rods":
            k_y_mm_per_px_rods.astype(
                np.float64
            ),
    }