"""
Ball detection for one raw foosball camera frame.

Processing pipeline
-------------------
1. Convert the raw frame to grayscale if required.
2. Apply the geometric camera calibration using ``combined_map``.
3. Run YOLO using ``YoloBallDetector``.
4. Select the highest-confidence ball detection.

The returned ball position is expressed in pixels of the calibrated image.

Pixel-to-millimetre conversion is intentionally not performed here:

    x_mm = (x_px - o_x_px_ball) * k_x_mm_per_px_ball
    y_mm = (y_px - o_y_px_ball) * k_y_mm_per_px_ball
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.foosball_skill_sequencing.v2_image_detection.utilities.ball_detection import (
    YoloBallDetector,
)




def detect_ball(
    raw_frame_gray: np.ndarray,
    *,
    combined_map: np.ndarray,
    detector: YoloBallDetector,
) -> dict | None:
    """
    Detect the ball in one raw grayscale camera frame.

    Parameters
    ----------
    raw_frame_gray:
        Raw, geometrically uncalibrated grayscale camera frame.
        Expected shape: (H, W), dtype uint8.

    combined_map:
        Camera calibration map generated during image calibration.

    detector:
        Initialized YoloBallDetector.
        The detector should be created once and reused for multiple frames.

    Returns
    -------
    dict | None
        Ball position in calibrated image coordinates together with
        bounding-box size and confidence.

        Returns None if no ball was detected.
    """

    frame = np.asarray(
        raw_frame_gray
    )

    if frame.ndim != 2:
        raise ValueError(
            "detect_ball expects a grayscale image "
            f"with shape (H, W), got {frame.shape}."
        )

    if frame.dtype != np.uint8:
        raise ValueError(
            "detect_ball expects dtype uint8, "
            f"got {frame.dtype}."
        )

    # ---------------------------------------------------------
    # 1. Camera calibration
    # ---------------------------------------------------------

    calibrated_frame = cv2.remap(
        frame,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    # ---------------------------------------------------------
    # 2. YOLO detection
    # ---------------------------------------------------------

    detections = detector.detect(
        calibrated_frame
    )

    ball = detections.best_ball

    if ball is None:
        return None

    # ---------------------------------------------------------
    # 3. Compact result
    # ---------------------------------------------------------

    return {
        "x_px": float(ball.x_c),
        "y_px": float(ball.y_c),
        "width_px": float(ball.width),
        "height_px": float(ball.height),
        "confidence": float(ball.confidence),
    }


def main() -> int:
    """
    Small command-line example for testing one stored raw image.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Detect the ball in one raw camera image."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Raw input image.",
    )

    parser.add_argument(
        "--combined-map",
        type=Path,
        required=True,
        help="Path to combined_map.npy.",
    )

    parser.add_argument(
        "--yolo-config",
        type=Path,
        required=True,
        help="Path to yolo_cfg.yaml.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Torch device used for YOLO inference.",
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Load example frame
    # ---------------------------------------------------------

    raw_frame = cv2.imread(
        str(args.image),
        cv2.IMREAD_UNCHANGED,
    )

    if raw_frame is None:
        raise FileNotFoundError(
            f"Could not read image: {args.image}"
        )

    # ---------------------------------------------------------
    # Load camera calibration
    # ---------------------------------------------------------

    combined_map = np.load(
        args.combined_map
    )

    # ---------------------------------------------------------
    # Initialize YOLO ONCE
    # ---------------------------------------------------------

    detector = YoloBallDetector(
        cfg_path=args.yolo_config,
        device=args.device,
    )

    # ---------------------------------------------------------
    # Detect
    # ---------------------------------------------------------

    result = detect_ball(
        raw_frame,
        combined_map=combined_map,
        detector=detector,
    )

    if result is None:

        print(
            "No ball detected."
        )

        return 0

    print(
        "Ball: "
        f"x={result['x_px']:.3f} px, "
        f"y={result['y_px']:.3f} px, "
        f"confidence={result['confidence']:.3f}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )