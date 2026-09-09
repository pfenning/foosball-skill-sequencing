"""
Camera image calibration for the foosball vision system.

The calibration consists of:
1. lens-distortion correction using the intrinsic camera calibration,
2. manual selection of four points for planar homography,
3. combination of undistortion and homography into one remapping array,
4. manual selection of the rod x-coordinates in the calibrated image.

At runtime, the resulting ``combined_map`` allows both geometric corrections to be applied with a single ``cv2.remap()`` operation.
"""

import cv2
import numpy as np

from .point_selection import (
    pick_points,
    draw_points,
    draw_vertical_lines,
)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Convert an image to grayscale if it is not already grayscale."""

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
    Create OpenCV remapping arrays for intrinsic lens-distortion correction.

    :param camera_matrix: Intrinsic camera matrix with shape ``(3, 3)``.
    :param distortion: Camera distortion coefficients.
    :param image_shape_hw: Image size as ``(height, width)``.

    :returns: Undistortion maps for x and y coordinates, the optimized camera matrix, and the valid image region returned by OpenCV.

    :raise ValueError: If ``camera_matrix`` does not have shape ``(3, 3)``.
    """

    height, width = image_shape_hw

    camera_matrix = np.asarray(camera_matrix,dtype=np.float64)
    distortion = np.asarray(distortion,dtype=np.float64).reshape(-1)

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

    roi = tuple(int(value) for value in roi)

    return (map_x,map_y,new_camera_matrix,roi)


def compute_homography(
    points_xy: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Compute the planar homography from four manually selected image points.

    The selected points are sorted into top-left, top-right, bottom-left, and bottom-right positions. The target rectangle keeps approximately the same position and size in the image, with its dimensions determined from the larger opposing edges.

    :param points_xy: Four selected image points given as x/y coordinates.

   :returns: Homography matrix, sorted source points, and destination points.

    :raise ValueError: If the input does not contain exactly four points, if the selected area is degenerate, or if the homography is singular.
    """

    points = np.asarray(points_xy,dtype=np.float32).reshape(-1, 2)

    if points.shape != (4, 2):
        raise ValueError(
            "Exactly four points are required "
            f"for the homography, got {points.shape}."
        )

    # Separate the selected points into upper and lower pairs.
    sorted_y = points[np.argsort(points[:, 1])]

    top_points = sorted_y[:2]
    bottom_points = sorted_y[2:]

    # Sort both pairs from left to right to obtain a defined point order.
    top_left, top_right = top_points[np.argsort(top_points[:, 0])]
    bottom_left, bottom_right = bottom_points[np.argsort(bottom_points[:, 0])]

    source_points = np.asarray([top_left,top_right,bottom_left,bottom_right],dtype=np.float32)

    width_top = np.linalg.norm(top_right - top_left)
    width_bottom = np.linalg.norm(bottom_right - bottom_left)

    height_left = np.linalg.norm(top_left - bottom_left)
    height_right = np.linalg.norm(top_right - bottom_right)

    width = int(max(width_top,width_bottom))
    height = int(max(height_left,height_right))

    if width < 2 or height < 2:
        raise ValueError(
            "Selected homography points form "
            "a degenerate calibration area."
        )

    x = int(min(top_left[0],bottom_left[0]))
    y = int(min(top_left[1],top_right[1]))

    destination_points = np.asarray(
        [[x,y],
            [x + width - 1,y],
            [x,y + height - 1],
            [x + width - 1,y + height - 1],
        ],dtype=np.float32)

    homography = cv2.getPerspectiveTransform(source_points,destination_points)

    determinant = np.linalg.det(homography)

    if not np.isfinite(determinant) or abs(determinant) < 1e-12:
        raise ValueError("Computed homography is singular.")

    return homography,source_points,destination_points


def build_combined_map(
    undistort_map_x: np.ndarray,
    undistort_map_y: np.ndarray,
    homography: np.ndarray,
) -> np.ndarray:
    """
    Combine lens undistortion and homography into one remapping array.

    The returned array has shape ``(height, width, 2)`` and dtype``float32`` and can be passed directly to ``cv2.remap()``.

    :param undistort_map_x: X-coordinate map for lens undistortion.
    :param undistort_map_y: Y-coordinate map for lens undistortion.
    :param homography: Planar homography matrix.

    :return: Combined remapping array for runtime image calibration.

    :raise ValueError: If the two undistortion maps have different shapes.
    """

    if undistort_map_x.shape != undistort_map_y.shape:
        raise ValueError("Undistortion maps have different shapes.")

    height, width = undistort_map_x.shape
    x_coordinates, y_coordinates = (np.meshgrid(np.arange(width),np.arange(height)))

    destination_coordinates = np.stack([x_coordinates,y_coordinates,np.ones_like(x_coordinates)],axis=-1).astype(np.float64)
    inverse_homography = np.linalg.inv(homography)

    source_coordinates = (destination_coordinates @ inverse_homography.T)
    source_x = (source_coordinates[..., 0] / source_coordinates[..., 2]).astype(np.float32)
    source_y = (source_coordinates[..., 1] / source_coordinates[..., 2]).astype(np.float32)

    combined_x = cv2.remap(undistort_map_x,source_x,source_y,cv2.INTER_LINEAR)
    combined_y = cv2.remap(undistort_map_y,source_x,source_y,cv2.INTER_LINEAR)

    return np.dstack([combined_x,combined_y,]).astype(np.float32)


def apply_calibration(
    image: np.ndarray,
    combined_map: np.ndarray,
) -> np.ndarray:
    """
    Apply the combined lens-distortion and homography correction to one image.
    """

    return cv2.remap(image,combined_map,None,cv2.INTER_LINEAR)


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
    Run the complete interactive camera image calibration.

    The procedure corrects lens distortion, determines the planar homography, creates the combined runtime remapping array, and records the x-coordinates of the foosball rods.

    :param raw_image: Raw camera image used for calibration.
    :param camera_matrix: Intrinsic camera matrix.
    :param distortion: Camera distortion coefficients.
    :param n_lines: Number of rod lines to select.
    :param display_scale: Scale factor used for interactive calibration windows.
    :param display_gamma: Gamma correction used for interactive image display.

    :return: Dictionary containing the calibration parameters, generated remapping arrays, selected points, rod x-coordinates, and diagnostic images.
    """

    gray = _to_gray(raw_image)
    height, width = (gray.shape[:2])

    # 1. Correct intrinsic lens distortion.
    undistort_map_x,undistort_map_y,new_camera_matrix,roi = build_undistort_maps(camera_matrix,distortion,(height, width))
    undistorted_image = cv2.remap(raw_image,undistort_map_x,undistort_map_y,cv2.INTER_LINEAR)

    # 2. Select four reference points and determine the planar homography.
    clicked_points = pick_points(undistorted_image,4,title="Select 4 homography points",scale=display_scale,gamma=display_gamma)
    undistorted_image_annotated = draw_points(undistorted_image,clicked_points,labels=("P1","P2","P3","P4"))
    homography,source_points,destination_points = compute_homography(clicked_points)

    # 3. Combine both geometric corrections into one runtime remapping array.
    combined_map = build_combined_map(undistort_map_x,undistort_map_y,homography)

    calibrated_image = apply_calibration(raw_image,combined_map)

    # 4. Select the fixed x-coordinates of the foosball rods.
    rod_points = pick_points(calibrated_image,n_lines,title=f"Select {n_lines} rod lines",scale=display_scale,gamma=display_gamma,vertical_lines=True)

    x_lines = np.rint(rod_points[:, 0]).astype(np.int32)

    calibrated_image_annotated = draw_vertical_lines(calibrated_image,x_lines,labels=("x1","x2","x3","x4","x5"))

    if np.any(x_lines < 0) or np.any(x_lines >= width):
        raise ValueError(
            "At least one selected rod line lies "
            f"outside the image: {x_lines.tolist()}"
        )

    return {
        "raw_image": raw_image,
        "undistorted_image": undistorted_image,
        "undistorted_image_annotated": undistorted_image_annotated,
        "calibrated_image": calibrated_image,
        "calibrated_image_annotated": calibrated_image_annotated,
        "camera_matrix": np.asarray(camera_matrix,dtype=np.float64),
        "distortion": np.asarray(distortion,dtype=np.float64).reshape(-1),
        "new_camera_matrix": new_camera_matrix,
        "roi": roi,
        "homography": homography,
        "homography_source_points": source_points,
        "homography_destination_points": destination_points,
        "combined_map": combined_map,
        "x_lines": x_lines,
    }