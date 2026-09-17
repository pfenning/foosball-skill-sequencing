"""
Shared utilities for interactive point selection during calibration.
"""

import cv2
import numpy as np


def _prepare_display_image(
    image: np.ndarray,
    scale: float,
    gamma: float,
) -> np.ndarray:
    """
    Prepare an image for interactive point selection.

    The input image is converted to grayscale if necessary, scaled for visualization, and gamma-corrected to improve visibility during manual point selection.

    Scaling and gamma correction affect only the displayed image. Selected coordinates are converted back to the original image resolution.

    :param image: input image
    :param scale: scaling factor applied to the image
    :param gamma: gamma value used for display correction

    :return np.ndarray: prepared BGR display image
    """

    if image.ndim == 2: gray = image

    elif image.ndim == 3 and image.shape[2] == 3: gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

    else:
        raise ValueError(f"Unsupported image shape: {image.shape}")

    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)

    height, width = gray.shape[:2]

    display = cv2.resize(gray,(int(round(width * scale)),int(round(height * scale))), interpolation=cv2.INTER_AREA)

    gamma_lut = np.array([((value / 255.0) ** gamma) * 255.0 for value in range(256)], dtype=np.uint8)

    display = cv2.LUT(display,gamma_lut)

    return cv2.cvtColor(display,cv2.COLOR_GRAY2BGR)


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
    Interactively select image coordinates using the mouse.

    The displayed image may be scaled and gamma-corrected for improved visibility. Selected coordinates are always returned in the original image resolution.

    :control left mouse button: select a point
    :control esc: abort point selection

    :param image: input image used for point selection
    :param n_points: number of points to select
    :param title: title of the OpenCV display window
    :param scale: scaling factor applied to the image
    :param gamma: gamma value used for display correction
    :param vertical_lines: If True, draw a vertical line at each selected x-coordinate instead of marking the exact selected point.

    :returns:
    -------
    np.ndarray
        Selected pixel coordinates with shape (n_points, 2), given in the
        original image resolution.
    """

    if n_points <= 0: raise ValueError("n_points must be larger than zero.")
    if scale <= 0: raise ValueError("scale must be larger than zero.")

    display = _prepare_display_image(image,scale,gamma)
    selected_points: list[tuple[float, float]] = []

    def mouse_callback(event: int,x: int,y: int,flags: int,param: object) -> None:

        del flags, param

        if event != cv2.EVENT_LBUTTONDOWN: return
        if len(selected_points) >= n_points: return

        # Convert coordinates from the scaled display image back to the original image resolution.
        original_x = x / scale
        original_y = y / scale

        selected_points.append((float(original_x),float(original_y)))

        if vertical_lines: cv2.line(display,(x, 0),(x, display.shape[0] - 1),(0, 0, 255),1)
        else: cv2.circle(display,(x, y),5,(0, 0, 255),-1)

        cv2.imshow(title,display)

    # Use the default OpenCV window behavior to remain consistent with the camera calibration interface.
    cv2.imshow(title,display)
    cv2.setMouseCallback(title,mouse_callback)

    while len(selected_points) < n_points:
        key = cv2.waitKey(20) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("Point selection aborted by user.")

    cv2.destroyAllWindows()

    return np.asarray(selected_points,dtype=np.float32)


def draw_points(
    image: np.ndarray,
    points: np.ndarray,
    *,
    labels: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """
    Draw calibration points and optional labels on a copy of an image.

    :param image: source image
    :param points: array with shape (N, 2) containing x/y pixel coordinates
    :param labels: Optional label for each point. If no labels are provided, points are numbered consecutively starting from 1.

    :return np.ndarray: Annotated copy of the input image.
    """

    annotated = image.copy()

    if annotated.ndim == 2: annotated = cv2.cvtColor(annotated,cv2.COLOR_GRAY2BGR)

    points = np.asarray(points,dtype=np.float32).reshape(-1, 2)

    if labels is not None and len(labels) != len(points):
        raise ValueError("Number of labels must match number of points.")

    for index, (x, y) in enumerate(points):

        x_int = int(round(float(x)))
        y_int = int(round(float(y)))

        cv2.drawMarker(annotated,(x_int, y_int),(0, 0, 255),markerType=cv2.MARKER_CROSS,markerSize=18,thickness=2)

        label = (
            labels[index]
            if labels is not None
            else str(index + 1)
        )

        cv2.putText(annotated,label,(x_int + 10, y_int - 10),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0, 0, 255),2,cv2.LINE_AA)

    return annotated


def draw_vertical_lines(
    image: np.ndarray,
    x_lines: np.ndarray,
    *,
    labels: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """
    Draw vertical calibration lines and optional labels on a copy of an image.

    :param image: Source image.
    :param x_lines: Array containing the x-cooordinates of the vertical lines.
    :param labels: Optional label for each vertical line. If no labels are provided, lines are numbered consecutively starting from 1.

    :return np.ndarray: Annotated copy of the input image.
    """

    annotated = image.copy()
    if annotated.ndim == 2: annotated = cv2.cvtColor(annotated,cv2.COLOR_GRAY2BGR)

    x_lines = np.asarray(x_lines).reshape(-1)
    if labels is not None and len(labels) != len(x_lines):
        raise ValueError("Number of labels must match number of x-lines.")

    height = annotated.shape[0]

    for index, x in enumerate(x_lines):
        x_int = int(round(float(x)))
        cv2.line(annotated,(x_int, 0),(x_int, height - 1),(0, 0, 255),2)

        label = (
            labels[index]
            if labels is not None
            else str(index + 1)
        )

        cv2.putText(annotated,label,(x_int + 5, 25),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0, 0, 255),2,cv2.LINE_AA)

    return annotated