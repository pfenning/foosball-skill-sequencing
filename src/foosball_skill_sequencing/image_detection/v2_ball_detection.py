"""
Ball detection for one raw BayerRG8 foosball camera frame.

Processing pipeline
-------------------
1. Demosaic the BayerRG8 frame to a three-channel BGR image.
2. Apply geometric camera calibration using ``combined_map``.
3. Run the original color-trained YOLO model directly with Ultralytics.
4. Select the highest-confidence ball detection.
5. Convert the detected ball center from pixels to millimetres.

The original color-trained model is configured through ``yolo_cfg_v1.yaml``.

The external ``ObjectDetector`` and ``YoloBallDetector`` are intentionally not used here because they belong to the separate grayscale detection pipeline.
"""


import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.foosball_skill_sequencing.utilities.paths import (
    project_root,
)
from src.foosball_skill_sequencing.utilities.reading_world_scaling import (
    WorldScaling,
    load_world_scaling,
)
from src.foosball_skill_sequencing.image_detection.utilities.ball_detection import (
    load_yolo_config,
)
from src.foosball_skill_sequencing.image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)


# Ball-detection result.

@dataclass(frozen=True)
class BallDetection:
    """
    Representation of one detected ball in calibrated image coordinates.

    :attribute x_px: Horizontal center coordinate in pixels.
    :attribute y_px: Vertical center coordinate in pixels.
    :attribute width_px: Bounding-box width in pixels.
    :attribute height_px: Bounding-box height in pixels.
    :attribute confidence: YOLO detection confidence.
    """

    x_px: float
    y_px: float
    width_px: float
    height_px: float
    confidence: float



class ColorBallDetector:
    """
    Ball detector using the original color-trained YOLO model.

    The model checkpoint is obtained from the supplied YOLO configuration  file. Geometrically calibrated BGR images are passed directly to Ultralytics for inference.
    """

    def __init__(
        self,
        *,
        cfg_path: str | Path,
        device: str = "cuda:0",
    ) -> None:

        self.cfg_path = Path(cfg_path).resolve()

        self.device = device

        cfg = load_yolo_config(self.cfg_path)

        checkpoint = Path(str(cfg["checkpoint"]))

        self.checkpoint = (self._resolve_checkpoint(checkpoint))

        self.model = YOLO(str(self.checkpoint))


    @staticmethod
    def _resolve_checkpoint(
        checkpoint: Path,
    ) -> Path:
        """
        Resolve the YOLO checkpoint path used by the project configuration.

        Absolute paths are used directly. Relative paths are resolved against the known repository locations used by the existing YOLO configs.

        :param checkpoint: Configured checkpoint path.

        :return Path:Existing absolute checkpoint path.
        """

        if checkpoint.is_absolute():

            if not checkpoint.exists():
                raise FileNotFoundError(f"YOLO checkpoint not found: {checkpoint}")

            return checkpoint


        repo_root = project_root().resolve()

        candidates = (repo_root / "src" / "external" / "Robust_NDPs_IsaacSim" / checkpoint,
                      repo_root / checkpoint)

        for candidate in candidates:
            candidate = candidate.resolve()
            if candidate.exists():
                return candidate

        raise FileNotFoundError(f"YOLO checkpoint could not be resolved: {checkpoint}")


    def detect(
        self,
        frame_bgr: np.ndarray,
    ) -> BallDetection | None:
        """
        Detect the highest-confidence ball in one BGR image.

        :param frame_bgr: Geometrically calibrated BGR image with shape ``(H, W, 3)``.

        :return BallDetection | None: Highest-confidence ball detection, or ``None`` if no ball is detected.
        """

        frame = np.asarray(frame_bgr)

        if (frame.ndim != 3 or frame.shape[2] != 3 ):
            raise ValueError(f"ColorBallDetector expects a BGR image with shape (H, W, 3), got {frame.shape}.")

        results = self.model.predict(source=np.ascontiguousarray(frame),device=self.device,verbose=False)
        if not results: return None
        result = results[0]
        boxes_object = result.boxes
        if boxes_object is None: return None

        boxes = (boxes_object.xywh.cpu().numpy())
        classes = (boxes_object.cls.cpu().numpy().astype(int))
        confidences = (boxes_object.conf.cpu().numpy())
        names = result.names
        candidates = []

        for index, class_id in enumerate(classes):
            class_name = str(names.get(int(class_id),str(class_id))).lower()

            # Ball corresponds to class 1 in the existing foosball YOLO models.
            if class_name != "ball" and int(class_id) != 1 : continue

            x_px, y_px, width, height = (boxes[index])

            candidates.append(BallDetection(x_px=float(x_px),
                                            y_px=float(y_px),
                                            width_px=float(width),
                                            height_px=float(height),
                                            confidence=float(confidences[index]),
                                            )
            )

        if not candidates: return None

        return max(candidates,key=lambda detection:detection.confidence)

def detect_ball(
    raw_frame_bayer: np.ndarray,
    *,
    combined_map: np.ndarray,
    detector: ColorBallDetector,
    world_scaling: WorldScaling,
) -> dict | None:
    """
    Detect the ball in one raw BayerRG8 camera frame.

    The raw frame is converted to BGR, geometrically calibrated, processed by the color-trained YOLO detector and finally transformed from image coordinates to world coordinates.

    :param raw_frame_bayer: Raw BayerRG8 frame with shape ``(H, W)`` and dtype ``uint8``.
    :param combined_map: Geometric camera-calibration map.
    :param detector: Initialized color YOLO detector. One detector instance should be reused across frames.
    :param world_scaling: Loaded pixel-to-millimetre world-scaling calibration.

    :return dict | None: Ball center in pixels and millimetres together with bounding-box and confidence information. ``None`` is returned if no ball is detected.
    """

    # Convert the raw BayerRG8 frame to a three-channel BGR image.
    frame_bgr = bayer_rg8_to_bgr(raw_frame_bayer)

    # Apply the geometric camera calibration.
    calibrated_frame_bgr = cv2.remap(frame_bgr,combined_map,None,cv2.INTER_LINEAR)

    # Run the original color-trained YOLO detector.
    ball = detector.detect(calibrated_frame_bgr)

    if ball is None:
        return None

    # Convert the detected ball center from pixels to millimetres.
    x_mm, y_mm = (world_scaling.ball_px_to_mm(ball.x_px,ball.y_px))

    return {
        "x_px": ball.x_px,
        "y_px": ball.y_px,
        "x_mm": float(x_mm),
        "y_mm": float(y_mm),
        "width_px": ball.width_px,
        "height_px": ball.height_px,
        "confidence": ball.confidence,
    }


def main() -> int:
    """
    Run color ball detection on one stored BayerRG8 image.

    :return int: Process exit code.
    """

    parser = argparse.ArgumentParser(description="Detect the ball in one BayerRG8 camera image using the original color-trained YOLO model.")

    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--combined-map",type=Path,required=True)
    parser.add_argument("--yolo-config",type=Path,required=True,help="Color YOLO configuration. Use yolo_cfg_v1.yaml.")
    parser.add_argument("--world-scaling",type=Path,required=True,help="World-scaling artifact directory.")
    parser.add_argument("--device",default="cuda:0")

    args = parser.parse_args()


    # Load the stored raw image and calibration artifacts.
    raw_frame = cv2.imread(str(args.image),cv2.IMREAD_UNCHANGED)

    if raw_frame is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")

    combined_map = np.load(args.combined_map,allow_pickle=False)
    world_scaling = load_world_scaling(args.world_scaling)

    # Initialize the color-trained YOLO detector.
    detector = ColorBallDetector(cfg_path=args.yolo_config,device=args.device)

    print()
    print("[BALL DETECTION]")
    print(f"  YOLO config: {detector.cfg_path}")
    print(f"  checkpoint:  {detector.checkpoint}")
    print(f"  device:      {detector.device}")

    # Run ball detection for the selected frame.
    result = detect_ball(raw_frame,combined_map=combined_map,detector=detector,world_scaling=world_scaling)

    if result is None:
        print("No ball detected.")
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