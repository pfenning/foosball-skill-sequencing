"""
Shared interactive point selection for calibration.
"""

from __future__ import annotations

import cv2
import numpy as np


def _prepare_display_image(
    image: np.ndarray,
    scale: float,
    gamma: float,
) -> np.ndarray:
    """
    Prepare an image for manual point selection.

    Scaling and gamma correction affect only the displayed image.
    Selected coordinates are converted back to the original resolution.
    """

    if image.ndim == 2:
        gray = image

    elif image.ndim == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    else:
        raise ValueError(
            f"Unsupported image shape: {image.shape}"
        )

    if gray.dtype != np.uint8:
        gray = cv2.normalize(
            gray,
            None,
            0,
            255,
            cv2.NORM_MINMAX,
        ).astype(np.uint8)

    height, width = gray.shape[:2]

    display = cv2.resize(
        gray,
        (
            int(round(width * scale)),
            int(round(height * scale)),
        ),
        interpolation=cv2.INTER_AREA,
    )

    gamma_lut = np.array(
        [
            ((value / 255.0) ** gamma) * 255.0
            for value in range(256)
        ],
        dtype=np.uint8,
    )

    display = cv2.LUT(
        display,
        gamma_lut,
    )

    return cv2.cvtColor(
        display,
        cv2.COLOR_GRAY2BGR,
    )


def pick_points(
    image: np.ndarray,
    n_points: int,
    *,
    title: str,
    scale: float = 0.75,
    gamma: float = 0.30,
    vertical_lines: bool = False,
) -> np.ndarray:
    """
    Interactively select image coordinates.

    Left mouse button:
        Select a point.

    ESC:
        Abort selection.

    Returns
    -------
    np.ndarray
        Pixel coordinates with shape (n_points, 2) in the
        ORIGINAL image resolution.
    """

    if n_points <= 0:
        raise ValueError(
            "n_points must be larger than zero."
        )

    if scale <= 0:
        raise ValueError(
            "scale must be larger than zero."
        )

    display = _prepare_display_image(
        image,
        scale,
        gamma,
    )

    selected_points: list[
        tuple[float, float]
    ] = []

    def mouse_callback(
        event: int,
        x: int,
        y: int,
        flags: int,
        param: object,
    ) -> None:

        del flags, param

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        if len(selected_points) >= n_points:
            return

        # Convert coordinates from the displayed image
        # back to the original image resolution.
        original_x = x / scale
        original_y = y / scale

        selected_points.append(
            (
                float(original_x),
                float(original_y),
            )
        )

        if vertical_lines:

            cv2.line(
                display,
                (x, 0),
                (x, display.shape[0] - 1),
                (0, 0, 255),
                1,
            )

        else:

            cv2.circle(
                display,
                (x, y),
                5,
                (0, 0, 255),
                -1,
            )

        cv2.imshow(
            title,
            display,
        )

    # Important:
    # No cv2.namedWindow(..., cv2.WINDOW_NORMAL)
    # -> same window behaviour as camera calibration.
    cv2.imshow(
        title,
        display,
    )

    cv2.setMouseCallback(
        title,
        mouse_callback,
    )

    while len(selected_points) < n_points:

        key = cv2.waitKey(20) & 0xFF

        if key == 27:

            cv2.destroyAllWindows()

            raise RuntimeError(
                "Point selection aborted by user."
            )

    cv2.destroyAllWindows()

    return np.asarray(
        selected_points,
        dtype=np.float32,
    )


def draw_points(
    image: np.ndarray,
    points: np.ndarray,
    *,
    labels: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """
    Draw selected calibration points on a copy of the image.

    Parameters
    ----------
    image:
        Source image.

    points:
        Array with shape (N, 2), containing x/y pixel coordinates.

    labels:
        Optional label for each point.

    Returns
    -------
    np.ndarray
        Annotated copy of the input image.
    """

    annotated = image.copy()

    if annotated.ndim == 2:
        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_GRAY2BGR,
        )

    points = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(-1, 2)

    if labels is not None and len(labels) != len(points):
        raise ValueError(
            "Number of labels must match number of points."
        )

    for index, (x, y) in enumerate(points):

        x_int = int(round(float(x)))
        y_int = int(round(float(y)))

        cv2.drawMarker(
            annotated,
            (x_int, y_int),
            (0, 0, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=18,
            thickness=2,
        )

        label = (
            labels[index]
            if labels is not None
            else str(index + 1)
        )

        cv2.putText(
            annotated,
            label,
            (x_int + 10, y_int - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def draw_vertical_lines(
    image: np.ndarray,
    x_lines: np.ndarray,
    *,
    labels: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """
    Draw vertical calibration lines on a copy of the image.
    """

    annotated = image.copy()

    if annotated.ndim == 2:
        annotated = cv2.cvtColor(
            annotated,
            cv2.COLOR_GRAY2BGR,
        )

    x_lines = np.asarray(
        x_lines
    ).reshape(-1)

    if labels is not None and len(labels) != len(x_lines):
        raise ValueError(
            "Number of labels must match number of x-lines."
        )

    height = annotated.shape[0]

    for index, x in enumerate(x_lines):

        x_int = int(round(float(x)))

        cv2.line(
            annotated,
            (x_int, 0),
            (x_int, height - 1),
            (0, 0, 255),
            2,
        )

        label = (
            labels[index]
            if labels is not None
            else str(index + 1)
        )

        cv2.putText(
            annotated,
            label,
            (x_int + 5, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated