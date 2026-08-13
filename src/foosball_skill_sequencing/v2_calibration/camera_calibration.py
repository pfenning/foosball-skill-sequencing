"""
Camera image calibration for the foosball vision system.

Calibration pipeline
--------------------
1. Correct lens distortion using the intrinsic camera calibration.
2. Select four points in the undistorted image.
3. Compute a planar homography from these points.
4. Combine lens undistortion and homography into one remapping array.
5. Select the x-coordinates of the foosball rods in the calibrated image.

At runtime, a raw camera frame can be calibrated using

    cv2.remap(frame, combined_map, None, cv2.INTER_LINEAR)

so that undistortion and perspective correction require only one remapping operation.
"""

import cv2
import numpy as np

from .point_selection import (
    pick_points,
    draw_points,
    draw_vertical_lines,
)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an image to grayscale if necessary."""

    if image.ndim == 2:
        return image

    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    raise ValueError(
        f"Unsupported image shape for calibration: {image.shape}"
    )



def build_undistort_maps(
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    image_shape_hw: tuple[int, int],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[int, int, int, int],
]:
    """
    Create OpenCV maps for intrinsic lens-distortion correction.
    """

    height, width = image_shape_hw

    camera_matrix = np.asarray(
        camera_matrix,
        dtype=np.float64,
    )

    distortion = np.asarray(
        distortion,
        dtype=np.float64,
    ).reshape(-1)

    if camera_matrix.shape != (3, 3):
        raise ValueError(
            "camera_matrix must have shape (3, 3), "
            f"got {camera_matrix.shape}."
        )

    new_camera_matrix, roi = (
        cv2.getOptimalNewCameraMatrix(
            camera_matrix,
            distortion,
            (width, height),
            0.0,
            (width, height),
        )
    )

    map_x, map_y = (
        cv2.initUndistortRectifyMap(
            camera_matrix,
            distortion,
            None,
            new_camera_matrix,
            (width, height),
            cv2.CV_32FC1,
        )
    )

    roi = tuple(
        int(value)
        for value in roi
    )

    return (
        map_x,
        map_y,
        new_camera_matrix,
        roi,
    )


def compute_homography(
    points_xy: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Compute the planar homography. This reproduces the geometry used by the previous get_H() function.

    The selected points are first sorted to

        top-left
        top-right
        bottom-left
        bottom-right

    The target rectangle keeps approximately the same position and size
    in the image. Its width and height are determined from the larger of
    the opposing edges.
    """

    points = np.asarray(
        points_xy,
        dtype=np.float32,
    ).reshape(-1, 2)

    if points.shape != (4, 2):
        raise ValueError(
            "Exactly four points are required "
            f"for the homography, got {points.shape}."
        )

    # First separate upper and lower points.
    sorted_y = points[
        np.argsort(points[:, 1])
    ]

    top_points = sorted_y[:2]
    bottom_points = sorted_y[2:]

    # Then sort each pair from left to right.
    top_left, top_right = top_points[
        np.argsort(top_points[:, 0])
    ]

    bottom_left, bottom_right = bottom_points[
        np.argsort(bottom_points[:, 0])
    ]

    source_points = np.asarray(
        [
            top_left,
            top_right,
            bottom_left,
            bottom_right,
        ],
        dtype=np.float32,
    )

    width_top = np.linalg.norm(
        top_right - top_left
    )

    width_bottom = np.linalg.norm(
        bottom_right - bottom_left
    )

    height_left = np.linalg.norm(
        top_left - bottom_left
    )

    height_right = np.linalg.norm(
        top_right - bottom_right
    )

    width = int(
        max(
            width_top,
            width_bottom,
        )
    )

    height = int(
        max(
            height_left,
            height_right,
        )
    )

    if width < 2 or height < 2:
        raise ValueError(
            "Selected homography points form "
            "a degenerate calibration area."
        )

    x = int(
        min(
            top_left[0],
            bottom_left[0],
        )
    )

    y = int(
        min(
            top_left[1],
            top_right[1],
        )
    )

    destination_points = np.asarray(
        [
            [
                x,
                y,
            ],
            [
                x + width - 1,
                y,
            ],
            [
                x,
                y + height - 1,
            ],
            [
                x + width - 1,
                y + height - 1,
            ],
        ],
        dtype=np.float32,
    )

    homography = cv2.getPerspectiveTransform(
        source_points,
        destination_points,
    )

    determinant = np.linalg.det(
        homography
    )

    if (
        not np.isfinite(determinant)
        or abs(determinant) < 1e-12
    ):
        raise ValueError(
            "Computed homography is singular."
        )

    return (
        homography,
        source_points,
        destination_points,
    )


def build_combined_map(
    undistort_map_x: np.ndarray,
    undistort_map_y: np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    """
    Combine intrinsic undistortion and homography into a single remapping map.

    The returned array has shape

        (height, width, 2)

    and dtype float32.

    It can directly be passed to cv2.remap().
    """

    if (
        undistort_map_x.shape
        != undistort_map_y.shape
    ):
        raise ValueError(
            "Undistortion maps have different shapes."
        )

    height, width = (
        undistort_map_x.shape
    )

    x_coordinates, y_coordinates = (
        np.meshgrid(
            np.arange(width),
            np.arange(height),
        )
    )

    destination_coordinates = np.stack(
        [
            x_coordinates,
            y_coordinates,
            np.ones_like(x_coordinates),
        ],
        axis=-1,
    ).astype(np.float64)

    inverse_homography = np.linalg.inv(
        homography
    )

    source_coordinates = (
        destination_coordinates
        @ inverse_homography.T
    )

    source_x = (
        source_coordinates[..., 0]
        / source_coordinates[..., 2]
    ).astype(np.float32)

    source_y = (
        source_coordinates[..., 1]
        / source_coordinates[..., 2]
    ).astype(np.float32)

    combined_x = cv2.remap(
        undistort_map_x,
        source_x,
        source_y,
        cv2.INTER_LINEAR,
    )

    combined_y = cv2.remap(
        undistort_map_y,
        source_x,
        source_y,
        cv2.INTER_LINEAR,
    )

    return np.dstack(
        [
            combined_x,
            combined_y,
        ]
    ).astype(np.float32)


def apply_calibration(
    image: np.ndarray,
    combined_map: np.ndarray,
) -> np.ndarray:
    """
    Apply intrinsic undistortion and homography to one image.
    """

    return cv2.remap(
        image,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )


def calibrate_camera_image(
    raw_image: np.ndarray,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    *,
    n_lines: int = 5,
    display_scale: float = 0.75,
    display_gamma: float = 0.30,
) -> dict:
    """
    Execute the complete interactive camera image calibration.

    Returns all parameters required for storage and later image processing.
    """

    gray = _to_gray(
        raw_image
    )

    height, width = (
        gray.shape[:2]
    )

    # ---------------------------------------------------------
    # 1. Intrinsic lens-distortion correction
    # ---------------------------------------------------------

    (
        undistort_map_x,
        undistort_map_y,
        new_camera_matrix,
        roi,
    ) = build_undistort_maps(
        camera_matrix,
        distortion,
        (height, width),
    )

    undistorted_image = cv2.remap(
        raw_image,
        undistort_map_x,
        undistort_map_y,
        cv2.INTER_LINEAR,
    )

    # ---------------------------------------------------------
    # 2. Manual homography
    # ---------------------------------------------------------

    clicked_points = pick_points(
        undistorted_image,
        4,
        title="Select 4 homography points",
        scale=display_scale,
        gamma=display_gamma,
    )

    undistorted_image_annotated = draw_points(
        undistorted_image,
        clicked_points,
        labels=(
            "P1",
            "P2",
            "P3",
            "P4",
        ),
    )

    (
        homography,
        source_points,
        destination_points,
    ) = compute_homography(
        clicked_points
    )

    # ---------------------------------------------------------
    # 3. Build one runtime remapping map
    # ---------------------------------------------------------

    combined_map = build_combined_map(
        undistort_map_x,
        undistort_map_y,
        homography,
    )

    calibrated_image = apply_calibration(
        raw_image,
        combined_map,
    )

    # ---------------------------------------------------------
    # 4. Select rod x-coordinates
    # ---------------------------------------------------------

    rod_points = pick_points(
        calibrated_image,
        n_lines,
        title=f"Select {n_lines} rod lines",
        scale=display_scale,
        gamma=display_gamma,
        vertical_lines=True,
    )

    x_lines = np.rint(
        rod_points[:, 0]
    ).astype(np.int32)

    calibrated_image_annotated = draw_vertical_lines(
        calibrated_image,
        x_lines,
        labels=(
            "x1",
            "x2",
            "x3",
            "x4",
            "x5",
        ),
    )

    if (
        np.any(x_lines < 0)
        or np.any(x_lines >= width)
    ):
        raise ValueError(
            "At least one selected rod line lies "
            f"outside the image: {x_lines.tolist()}"
        )

    return {
        "raw_image": raw_image,

        "undistorted_image": undistorted_image,
        "undistorted_image_annotated":
            undistorted_image_annotated,

        "calibrated_image": calibrated_image,
        "calibrated_image_annotated":
            calibrated_image_annotated,

        "camera_matrix": np.asarray(
            camera_matrix,
            dtype=np.float64,
        ),

        "distortion": np.asarray(
            distortion,
            dtype=np.float64,
        ).reshape(-1),

        "new_camera_matrix": new_camera_matrix,
        "roi": roi,

        "homography": homography,
        "homography_source_points": source_points,
        "homography_destination_points": destination_points,

        "combined_map": combined_map,
        "x_lines": x_lines,
    }