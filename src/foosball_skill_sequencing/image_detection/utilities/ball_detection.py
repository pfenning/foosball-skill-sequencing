"""
YOLO-based ball detection using the existing external ObjectDetector.

This module performs object detection on one geometrically calibrated BGR frame. Camera calibration and pixel-to-millimetre conversion are handled elsewhere in the processing pipeline.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import numpy as np
import yaml

from src.external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import (
    ObjectDetector,
)


@dataclass(frozen=True)
class Detection:
    """
    Representation of one YOLO detection in image coordinates.

    :attribute class_id: Numerical class identifier.
    :attribute class_name: Human-readable class name.
    :attribute confidence: Detection confidence.
    :attribute x_c: Horizontal bounding-box center coordinate in pixels.
    :attribute y_c: Vertical bounding-box center coordinate in pixels.
    :attribute width: Bounding-box width in pixels.
    :attribute height: Bounding-box height in pixels.
    """

    class_id: int
    class_name: str
    confidence: float

    x_c: float
    y_c: float

    width: float
    height: float

    def to_dict(self) -> dict:
        """
        Convert the detection to a plain Python dictionary.

        :return dict: Detection attributes in JSON-compatible form.
        """

        return {
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "confidence": float(self.confidence),
            "x_c": float(self.x_c),
            "y_c": float(self.y_c),
            "width": float(self.width),
            "height": float(self.height),
        }


@dataclass(frozen=True)
class FrameDetections:
    """
    Collection of YOLO detections for one frame.
    ``best_ball`` contains the detected ball with the highest confidence.

    :attribute balls: All detections classified as balls.
    :attribute markers: All detections classified as markers.
    :attribute best_ball: Highest-confidence ball detection, or ``None`` if no ball was found.
    """

    balls: list[Detection]
    markers: list[Detection]
    best_ball: Optional[Detection]


def load_yolo_config(
    cfg_path: str | Path,
) -> dict:
    """
    Load and validate the ``object_detection`` section of the YOLO config.

    :param cfg_path: Path to the YOLO configuration file.

    :return dict: Configuration expected by the external ``ObjectDetector``.
    """

    cfg_path = Path(cfg_path)

    if not cfg_path.exists():
        raise FileNotFoundError(f"YOLO config not found: {cfg_path}")

    with cfg_path.open("r",encoding="utf-8",) as file:
        raw_cfg = yaml.safe_load(file)

    if not isinstance(raw_cfg, dict) or "object_detection" not in raw_cfg:
        raise ValueError(f"Invalid YOLO config: expected key 'object_detection' in {cfg_path}")

    cfg = dict(raw_cfg["object_detection"])

    required_keys = (
        "model",
        "checkpoint",
        "object_classes",
        "objects",
    )

    for key in required_keys:
        if key not in cfg:
            raise KeyError(f"YOLO config missing required key: {key}")

    # ``ObjectDetector`` requires this key. Saving detection results is
    # disabled by default because persistence is handled elsewhere.
    cfg.setdefault("save_results",False)

    return cfg


class YoloBallDetector:
    """
    Thin adapter around the existing external ``ObjectDetector``.

    ``ObjectDetector`` performs the actual YOLO inference. This wrapper validates the input frame, converts Ultralytics output into explicit
    detection objects, separates model classes and selects the highest-confidence ball detection.
    """

    def __init__(
        self,
        *,
        cfg_path: str | Path,
        device: str = "cuda:0",
    ) -> None:

        self.device = device

        self.cfg = load_yolo_config(cfg_path)

        self.detector = ObjectDetector(None,self.cfg,self.device,)

    # Legacy grayscale-input validation retained for reference.
    # @staticmethod
    # def _prepare_frame(
    #         frame_gray: np.ndarray,
    # ) -> np.ndarray:
    #     """
    #     Validate one geometrically calibrated grayscale frame.
    #
    #     The detector expects a two-dimensional ``uint8`` image.
    #     No color conversion is performed in this module.
    #     """
    #
    #     image = np.asarray(
    #         frame_gray
    #     )
    #
    #     if image.ndim != 2:
    #         raise ValueError(
    #             "YoloBallDetector expects a grayscale image "
    #             f"with shape (H, W), got {image.shape}."
    #         )
    #
    #     if image.dtype != np.uint8:
    #         raise ValueError(
    #             "YoloBallDetector expects dtype uint8, "
    #             f"got {image.dtype}."
    #         )
    #
    #     return np.ascontiguousarray(
    #         image
    #     )

    @staticmethod
    def _prepare_frame(
            frame_bgr: np.ndarray,
    ) -> np.ndarray:
        """
        Validate one geometrically calibrated BGR frame.

        :param frame_bgr: Input image with shape ``(H, W, 3)`` and dtype ``uint8``.

        :return np.ndarray: Contiguous BGR image suitable for YOLO inference.
        """

        image = np.asarray(frame_bgr)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"YoloBallDetector expects a BGR color image with shape (H, W, 3), got {image.shape}.")

        if image.dtype != np.uint8:
            raise ValueError(f"YoloBallDetector expects dtype uint8, got {image.dtype}.")

        return np.ascontiguousarray(image)

    def detect(
        self,
        frame_bgr: np.ndarray,
        # frame_gray: np.ndarray,
    ) -> FrameDetections:
        """
        Run YOLO inference on one geometrically calibrated BGR frame.

        :param frame_bgr: BGR image passed to the external object detector.

        :return FrameDetections: Ball and marker detections together with the highest-confidence ball detection.
        """

        image = self._prepare_frame(frame_bgr)  # frame_gray
        observation = (self.detector.get_observation(image))
        results = observation.get("detection_result",[])

        if not results:
            return FrameDetections(balls=[],markers=[],best_ball=None)

        result = results[0]
        boxes_object = getattr(result,"boxes",None)

        if boxes_object is None:
            return FrameDetections(balls=[],markers=[],best_ball=None)

        # Convert the Ultralytics result tensors to NumPy arrays.
        boxes = (boxes_object.xywh.cpu().numpy() if hasattr(boxes_object, "xywh") else np.zeros((0, 4),dtype=np.float32))
        classes = (boxes_object.cls.cpu().numpy().astype(int) if hasattr(boxes_object, "cls") else np.zeros((0,),dtype=np.int32))
        confidences = (boxes_object.conf.cpu().numpy() if hasattr(boxes_object, "conf") else np.zeros((0,),dtype=np.float32))

        names = getattr(result,"names",{})

        # Convert detector output into explicit detection objects.
        detections: list[Detection] = []

        for index, class_id in enumerate(classes):
            (x_c,y_c,width,height,) = [float(value) for value in boxes[index].tolist()]

            if isinstance(names,dict,): class_name = str(names.get(int(class_id),str(int(class_id)),))
            else: class_name = str(int(class_id))

            detections.append(
                Detection(class_id=int(class_id),
                          class_name=class_name,
                          confidence=float(confidences[index]),
                          x_c=x_c,
                          y_c=y_c,
                          width=width,
                          height=height,
                )
            )

        # Separate the two model classes:
        # class 0 = marker, class 1 = ball.
        balls = [detection for detection in detections if (detection.class_id == 1 or detection.class_name.lower() == "ball")]
        markers = [detection for detection in detections if (detection.class_id == 0 or detection.class_name.lower() == "marker")]

        # Select the highest-confidence detection if multiple balls are found.
        best_ball = (max(balls,key=lambda detection:detection.confidence) if balls else None)

        return FrameDetections(balls=balls, markers=markers,best_ball=best_ball)