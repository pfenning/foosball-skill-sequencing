"""Shared preprocessing utilities for raw Basler BayerRG8 frames."""

import cv2
import numpy as np


def bayer_rg8_to_gray(raw_frame: np.ndarray) -> np.ndarray:
    """
    Convert one raw BayerRG8 frame to a contiguous grayscale image.

    :param raw_frame: Two-dimensional BayerRG8 image with dtype ``uint8``.
    :return np.ndarray: Contiguous grayscale image with dtype ``uint8``.
    """
    frame = np.asarray(raw_frame)

    if frame.ndim != 2:
        raise ValueError(f"Expected one BayerRG8 frame with shape (H, W), got {frame.shape}.")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected BayerRG8 dtype uint8, got {frame.dtype}.")

    gray = cv2.cvtColor(frame,cv2.COLOR_BAYER_RG2GRAY)

    return np.ascontiguousarray(gray)


def bayer_rg8_to_bgr(
    raw_frame: np.ndarray,
) -> np.ndarray:
    """
    Convert one raw BayerRG8 frame to a contiguous three-channel BGR image.

    The resulting representation is used as input to the original color-trained YOLO model.

    :param raw_frame: Two-dimensional BayerRG8 image with dtype ``uint8``.

    :return np.ndarray: Contiguous BGR image with shape ``(H, W, 3)`` and dtype ``uint8``.
    """

    frame = np.asarray(raw_frame)

    if frame.ndim != 2:
        raise ValueError(f"Expected BayerRG8 frame with shape (H, W), got {frame.shape}.")
    if frame.dtype != np.uint8:
        raise ValueError(f"Expected BayerRG8 dtype uint8, got {frame.dtype}.")

    frame_bgr = cv2.cvtColor(frame,cv2.COLOR_BAYER_RGGB2BGR)  # Alternative Bayer conversion retained for reference. # cv2.COLOR_BAYER_GB2BGR,

    return np.ascontiguousarray(frame_bgr)