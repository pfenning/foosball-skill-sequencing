"""Shared preprocessing for raw Basler BayerRG8 frames."""

from __future__ import annotations

import cv2
import numpy as np


def bayer_rg8_to_gray(raw_frame: np.ndarray) -> np.ndarray:
    """Convert one raw BayerRG8 uint8 frame to contiguous grayscale uint8."""
    frame = np.asarray(raw_frame)

    if frame.ndim != 2:
        raise ValueError(
            "Expected one BayerRG8 frame with shape (H, W), "
            f"got {frame.shape}."
        )

    if frame.dtype != np.uint8:
        raise ValueError(
            "Expected BayerRG8 dtype uint8, "
            f"got {frame.dtype}."
        )

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BAYER_RG2GRAY,
    )

    return np.ascontiguousarray(gray)


def bayer_rg8_to_bgr(
    raw_frame: np.ndarray,
) -> np.ndarray:
    """
    Convert one raw BayerRG8 frame to a three-channel BGR image.

    This representation is used by the original color-trained
    YOLO model.
    """

    frame = np.asarray(
        raw_frame
    )

    if frame.ndim != 2:
        raise ValueError(
            "Expected BayerRG8 frame with shape (H, W), "
            f"got {frame.shape}."
        )

    if frame.dtype != np.uint8:
        raise ValueError(
            "Expected BayerRG8 dtype uint8, "
            f"got {frame.dtype}."
        )

    frame_bgr = cv2.cvtColor(
        frame,
        cv2.COLOR_BAYER_RGGB2BGR,
        # cv2.COLOR_BAYER_GB2BGR,
    )

    return np.ascontiguousarray(
        frame_bgr
    )