"""
Ball detection for one raw BayerRG8 foosball camera frame.

Pipeline
--------
1. Demosaic BayerRG8 to a three-channel BGR color image.
2. Apply geometric camera calibration using ``combined_map``.
3. Run the original color-trained YOLO model directly with Ultralytics.
4. Select the highest-confidence ball detection.
5. Convert the ball center from pixels to millimetres.

Notes
-----
The original color model is defined by ``yolo_cfg_v1.yaml``.

The external ObjectDetector and YoloBallDetector are intentionally not
used here because they belong to the grayscale detection pipeline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.foosball_skill_sequencing.common.paths import (
    project_root,
)
from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import (
    WorldScaling,
    load_world_scaling,
)
from src.foosball_skill_sequencing.v2_image_detection.utilities.ball_detection import (
    load_yolo_config,
)
from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)


# =============================================================================
# Detection result
# =============================================================================

@dataclass(frozen=True)
class BallDetection:
    """One ball detection in calibrated image coordinates."""

    x_px: float
    y_px: float
    width_px: float
    height_px: float
    confidence: float


# =============================================================================
# Color YOLO detector
# =============================================================================

class ColorBallDetector:
    """
    Original YOLO ball detector for color images.

    The model checkpoint is read from ``yolo_cfg_v1.yaml``.
    Ultralytics receives the geometrically calibrated BGR image directly.
    """

    def __init__(
        self,
        *,
        cfg_path: str | Path,
        device: str = "cuda:0",
    ) -> None:

        self.cfg_path = Path(
            cfg_path
        ).resolve()

        self.device = device

        cfg = load_yolo_config(
            self.cfg_path
        )

        checkpoint = Path(
            str(cfg["checkpoint"])
        )

        self.checkpoint = (
            self._resolve_checkpoint(
                checkpoint
            )
        )

        self.model = YOLO(
            str(self.checkpoint)
        )


    @staticmethod
    def _resolve_checkpoint(
        checkpoint: Path,
    ) -> Path:
        """
        Resolve the checkpoint path used by the existing project configs.
        """

        if checkpoint.is_absolute():

            if not checkpoint.exists():
                raise FileNotFoundError(
                    f"YOLO checkpoint not found: {checkpoint}"
                )

            return checkpoint


        repo_root = project_root().resolve()

        candidates = (
            repo_root
            / "src"
            / "external"
            / "Robust_NDPs_IsaacSim"
            / checkpoint,

            repo_root
            / checkpoint,
        )

        for candidate in candidates:

            candidate = candidate.resolve()

            if candidate.exists():
                return candidate


        raise FileNotFoundError(
            "YOLO checkpoint could not be resolved: "
            f"{checkpoint}"
        )


    def detect(
        self,
        frame_bgr: np.ndarray,
    ) -> BallDetection | None:
        """
        Detect the highest-confidence ball in one BGR color image.
        """

        frame = np.asarray(
            frame_bgr
        )

        if (
            frame.ndim != 3
            or frame.shape[2] != 3
        ):
            raise ValueError(
                "ColorBallDetector expects a BGR image "
                f"with shape (H, W, 3), got {frame.shape}."
            )

        results = self.model.predict(
            source=np.ascontiguousarray(frame),
            device=self.device,
            verbose=False,
        )

        if not results:
            return None


        result = results[0]

        boxes_object = result.boxes

        if boxes_object is None:
            return None


        boxes = (
            boxes_object.xywh
            .cpu()
            .numpy()
        )

        classes = (
            boxes_object.cls
            .cpu()
            .numpy()
            .astype(int)
        )

        confidences = (
            boxes_object.conf
            .cpu()
            .numpy()
        )

        names = result.names

        candidates = []


        for index, class_id in enumerate(
            classes
        ):

            class_name = str(
                names.get(
                    int(class_id),
                    str(class_id),
                )
            ).lower()

            # Ball is class 1 in the existing foosball YOLO models.
            if (
                class_name != "ball"
                and int(class_id) != 1
            ):
                continue


            x_px, y_px, width, height = (
                boxes[index]
            )

            candidates.append(
                BallDetection(
                    x_px=float(x_px),
                    y_px=float(y_px),
                    width_px=float(width),
                    height_px=float(height),
                    confidence=float(
                        confidences[index]
                    ),
                )
            )


        if not candidates:
            return None


        return max(
            candidates,
            key=lambda detection:
                detection.confidence,
        )


# =============================================================================
# Ball detection
# =============================================================================

def detect_ball(
    raw_frame_bayer: np.ndarray,
    *,
    combined_map: np.ndarray,
    detector: ColorBallDetector,
    world_scaling: WorldScaling,
) -> dict | None:
    """
    Detect the ball in one raw BayerRG8 camera frame.

    Parameters
    ----------
    raw_frame_bayer:
        Raw BayerRG8 frame with shape ``(H, W)`` and dtype ``uint8``.

    combined_map:
        Geometric camera-calibration map.

    detector:
        Initialized color YOLO detector.
        Reuse one instance across all frames.

    world_scaling:
        Loaded world-scaling calibration.

    Returns
    -------
    dict | None
        Ball center in pixels and millimetres plus bounding-box information.
        ``None`` if no ball was detected.
    """

    # -------------------------------------------------------------------------
    # BayerRG8 -> BGR color image
    # -------------------------------------------------------------------------

    frame_bgr = bayer_rg8_to_bgr(
        raw_frame_bayer
    )


    # -------------------------------------------------------------------------
    # Geometric camera calibration
    # -------------------------------------------------------------------------

    calibrated_frame_bgr = cv2.remap(
        frame_bgr,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )


    # -------------------------------------------------------------------------
    # Color YOLO
    # -------------------------------------------------------------------------

    ball = detector.detect(
        calibrated_frame_bgr
    )

    if ball is None:
        return None


    # -------------------------------------------------------------------------
    # Pixel -> millimetre
    # -------------------------------------------------------------------------

    x_mm, y_mm = (
        world_scaling.ball_px_to_mm(
            ball.x_px,
            ball.y_px,
        )
    )


    return {
        "x_px": ball.x_px,
        "y_px": ball.y_px,
        "x_mm": float(x_mm),
        "y_mm": float(y_mm),
        "width_px": ball.width_px,
        "height_px": ball.height_px,
        "confidence": ball.confidence,
    }


# =============================================================================
# Small standalone test
# =============================================================================

def main() -> int:
    """Run color ball detection on one stored BayerRG8 image."""

    parser = argparse.ArgumentParser(
        description=(
            "Detect the ball in one BayerRG8 camera image "
            "using the original color-trained YOLO model."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--combined-map",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--yolo-config",
        type=Path,
        required=True,
        help=(
            "Color YOLO configuration. "
            "Use yolo_cfg_v1.yaml."
        ),
    )

    parser.add_argument(
        "--world-scaling",
        type=Path,
        required=True,
        help="World-scaling artifact directory.",
    )

    parser.add_argument(
        "--device",
        default="cuda:0",
    )

    args = parser.parse_args()


    # -------------------------------------------------------------------------
    # Input
    # -------------------------------------------------------------------------

    raw_frame = cv2.imread(
        str(args.image),
        cv2.IMREAD_UNCHANGED,
    )

    if raw_frame is None:
        raise FileNotFoundError(
            f"Could not read image: {args.image}"
        )


    combined_map = np.load(
        args.combined_map,
        allow_pickle=False,
    )


    world_scaling = load_world_scaling(
        args.world_scaling
    )


    # -------------------------------------------------------------------------
    # Detector
    # -------------------------------------------------------------------------

    detector = ColorBallDetector(
        cfg_path=args.yolo_config,
        device=args.device,
    )


    print()
    print("[BALL DETECTION]")
    print(
        f"  YOLO config: {detector.cfg_path}"
    )
    print(
        f"  checkpoint:  {detector.checkpoint}"
    )
    print(
        f"  device:      {detector.device}"
    )


    # -------------------------------------------------------------------------
    # Detection
    # -------------------------------------------------------------------------

    result = detect_ball(
        raw_frame,
        combined_map=combined_map,
        detector=detector,
        world_scaling=world_scaling,
    )


    if result is None:

        print(
            "No ball detected."
        )

        return 0


    print(
        "Ball: "
        f"x={result['x_px']:.3f} px / "
        f"{result['x_mm']:.3f} mm, "
        f"y={result['y_px']:.3f} px / "
        f"{result['y_mm']:.3f} mm, "
        f"confidence={result['confidence']:.3f}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )


# """
# Ball detection for one raw BayerRG8 foosball camera frame.
#
# Pipeline
# --------
# 1. Demosaic BayerRG8 to a three-channel BGR color image.
# 2. Apply geometric camera calibration using ``combined_map``.
# 3. Run the original color-trained YOLO model.
# 4. Select the highest-confidence ball detection.
# 5. Convert the ball center from pixels to millimetres.
# """
#
# from __future__ import annotations
#
# import argparse
# from pathlib import Path
# from typing import Any
#
# import cv2
# import numpy as np
#
# # from src.foosball_skill_sequencing.calibration.scaling_script_px_mm import (
# #     calc_x_y_world_pos,
# #     get_world_cs_scaling_factors,
# # )
#
# from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import WorldScaling
# from src.foosball_skill_sequencing.v2_image_detection.utilities.ball_detection import (
#     YoloBallDetector,
# )
# from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
#     bayer_rg8_to_bgr,
# )
#
#
# def detect_ball(
#     raw_frame_bayer: np.ndarray,
#     *,
#     combined_map: np.ndarray,
#     detector: YoloBallDetector,
#     world_scaling: WorldScaling,
# ) -> dict | None:
#     """Detect the ball in one raw BayerRG8 camera frame.
#
#     Parameters
#     ----------
#     raw_frame_bayer:
#         Raw BayerRG8 frame, shape ``(H, W)``, dtype ``uint8``.
#     combined_map:
#         Geometric camera-calibration map.
#     detector:
#         Initialized YOLO detector. Reuse one instance across frames.
#     world_scaling:
#         World-scaling calibration as returned by
#         ``get_world_cs_scaling_factors()``.
#
#     Returns
#     -------
#     dict | None
#         Ball center in pixels and millimetres plus YOLO box information.
#         ``None`` is returned if no ball is detected.
#     """
#
#     # BayerRG8 is the canonical acquisition format.
#     # frame_gray = bayer_rg8_to_gray(
#     #     raw_frame_bayer
#     # )
#
#     frame_bgr = bayer_rg8_to_bgr(
#         raw_frame_bayer
#     )
#
#     calibrated_frame_bgr = cv2.remap(
#         frame_bgr,
#         combined_map,
#         None,
#         cv2.INTER_LINEAR,
#     )
#
#     # calibrated_frame = cv2.remap(
#     #     frame_gray,
#     #     combined_map,
#     #     None,
#     #     cv2.INTER_LINEAR,
#     # )
#
#     calibrated_frame_bgr = cv2.remap(
#         frame_bgr,
#         combined_map,
#         None,
#         cv2.INTER_LINEAR,
#     )
#
#     # detections = detector.detect(
#     #     calibrated_frame
#     # )
#
#     detections = detector.detect(
#         calibrated_frame_bgr
#     )
#
#     ball = detections.best_ball
#
#     if ball is None:
#         return None
#
#     x_px = float(ball.x_c)
#     y_px = float(ball.y_c)
#
#     x_mm, y_mm = world_scaling.ball_px_to_mm(
#         x_px,
#         y_px)
#
#
#     return {
#         "x_px": x_px,
#         "y_px": y_px,
#         "x_mm": float(x_mm),
#         "y_mm": float(y_mm),
#         "width_px": float(ball.width),
#         "height_px": float(ball.height),
#         "confidence": float(ball.confidence),
#     }
#
#
# def main() -> int:
#     """Small CLI test for one stored BayerRG8 image."""
#
#     parser = argparse.ArgumentParser(
#         description="Detect the ball in one BayerRG8 camera image."
#     )
#     parser.add_argument("--image", type=Path, required=True)
#     parser.add_argument("--combined-map", type=Path, required=True)
#     parser.add_argument("--yolo-config", type=Path, required=True)
#     parser.add_argument("--device", default="cuda:0")
#     args = parser.parse_args()
#
#     raw_frame = cv2.imread(
#         str(args.image),
#         cv2.IMREAD_UNCHANGED,
#     )
#     if raw_frame is None:
#         raise FileNotFoundError(
#             f"Could not read image: {args.image}"
#         )
#
#     combined_map = np.load(
#         args.combined_map,
#         allow_pickle=False,
#     )
#
#     world_scaling = get_world_cs_scaling_factors()
#
#     detector = YoloBallDetector(
#         cfg_path=args.yolo_config,
#         device=args.device,
#     )
#
#     result = detect_ball(
#         raw_frame,
#         combined_map=combined_map,
#         detector=detector,
#         world_scaling=world_scaling,
#     )
#
#     if result is None:
#         print("No ball detected.")
#         return 0
#
#     print(
#         "Ball: "
#         f"x={result['x_px']:.3f} px / {result['x_mm']:.3f} mm, "
#         f"y={result['y_px']:.3f} px / {result['y_mm']:.3f} mm, "
#         f"confidence={result['confidence']:.3f}"
#     )
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())