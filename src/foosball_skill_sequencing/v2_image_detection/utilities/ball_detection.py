"""
YOLO-based ball detection using the existing external ObjectDetector.

This module does not perform camera calibration or pixel-to-millimetre
conversion. It only runs YOLO on one geometrically calibrated grayscale
frame and returns the detected objects.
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
    One YOLO detection in image coordinates.
    """

    class_id: int
    class_name: str
    confidence: float

    x_c: float
    y_c: float

    width: float
    height: float

    def to_dict(self) -> dict:
        """Return the detection as a plain Python dictionary."""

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
    YOLO detections for one frame.

    ``best_ball`` contains the ball detection with the highest confidence.
    """

    balls: list[Detection]
    markers: list[Detection]
    best_ball: Optional[Detection]


def load_yolo_config(
    cfg_path: str | Path,
) -> dict:
    """
    Load the ``object_detection`` section from ``yolo_cfg_improved.yaml``.
    """

    cfg_path = Path(cfg_path)

    if not cfg_path.exists():
        raise FileNotFoundError(
            f"YOLO config not found: {cfg_path}"
        )

    with cfg_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        raw_cfg = yaml.safe_load(
            file
        )

    if (
        not isinstance(raw_cfg, dict)
        or "object_detection" not in raw_cfg
    ):
        raise ValueError(
            "Invalid YOLO config: expected key "
            f"'object_detection' in {cfg_path}"
        )

    cfg = dict(
        raw_cfg["object_detection"]
    )

    required_keys = (
        "model",
        "checkpoint",
        "object_classes",
        "objects",
    )

    for key in required_keys:

        if key not in cfg:
            raise KeyError(
                f"YOLO config missing required key: {key}"
            )

    # ObjectDetector expects this key.
    # For pure post-processing/detection it should normally be False.
    cfg.setdefault(
        "save_results",
        False,
    )

    return cfg


class YoloBallDetector:
    """
    Thin adapter around the existing external ``ObjectDetector``.

    ``ObjectDetector`` performs the actual YOLO inference.

    This class only:
        - prepares the grayscale input image,
        - extracts detections from the Ultralytics result,
        - separates ball and marker detections,
        - selects the highest-confidence ball.
    """

    def __init__(
        self,
        *,
        cfg_path: str | Path,
        device: str = "cuda:0",
    ) -> None:

        self.device = device

        self.cfg = load_yolo_config(
            cfg_path
        )

        self.detector = ObjectDetector(
            None,
            self.cfg,
            self.device,
        )

    # @staticmethod
    # def _prepare_frame(
    #         frame_gray: np.ndarray,
    # ) -> np.ndarray:
    #     """
    #     Validate the grayscale input frame.
    #
    #     The detector expects a two-dimensional uint8 grayscale image.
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
        Validate one geometrically calibrated BGR color frame.

        Expected input
        --------------
        shape:
            (H, W, 3)

        dtype:
            uint8
        """

        image = np.asarray(
            frame_bgr
        )

        if (
                image.ndim != 3
                or image.shape[2] != 3
        ):
            raise ValueError(
                "YoloBallDetector expects a BGR color image "
                f"with shape (H, W, 3), got {image.shape}."
            )

        if image.dtype != np.uint8:
            raise ValueError(
                "YoloBallDetector expects dtype uint8, "
                f"got {image.dtype}."
            )

        return np.ascontiguousarray(
            image
        )

    def detect(
        self,
        frame_bgr: np.ndarray,
        # frame_gray: np.ndarray,
    ) -> FrameDetections:
        """
        Run YOLO on one grayscale frame.

        Returns
        -------
        FrameDetections
            All detected balls and markers together with the
            highest-confidence ball detection.
        """

        image = self._prepare_frame(
            frame_bgr
            # frame_gray
        )

        observation = (
            self.detector.get_observation(
                image
            )
        )

        results = observation.get(
            "detection_result",
            [],
        )

        if not results:

            return FrameDetections(
                balls=[],
                markers=[],
                best_ball=None,
            )

        result = results[0]

        boxes_object = getattr(
            result,
            "boxes",
            None,
        )

        if boxes_object is None:

            return FrameDetections(
                balls=[],
                markers=[],
                best_ball=None,
            )

        # ---------------------------------------------------------
        # Ultralytics result -> NumPy
        # ---------------------------------------------------------

        boxes = (
            boxes_object.xywh.cpu().numpy()
            if hasattr(boxes_object, "xywh")
            else np.zeros(
                (0, 4),
                dtype=np.float32,
            )
        )

        classes = (
            boxes_object.cls.cpu().numpy().astype(int)
            if hasattr(boxes_object, "cls")
            else np.zeros(
                (0,),
                dtype=np.int32,
            )
        )

        confidences = (
            boxes_object.conf.cpu().numpy()
            if hasattr(boxes_object, "conf")
            else np.zeros(
                (0,),
                dtype=np.float32,
            )
        )

        names = getattr(
            result,
            "names",
            {},
        )

        # ---------------------------------------------------------
        # Build explicit detection objects
        # ---------------------------------------------------------

        detections: list[Detection] = []

        for index, class_id in enumerate(
            classes
        ):

            (
                x_c,
                y_c,
                width,
                height,
            ) = [
                float(value)
                for value
                in boxes[index].tolist()
            ]

            if isinstance(
                names,
                dict,
            ):

                class_name = str(
                    names.get(
                        int(class_id),
                        str(int(class_id)),
                    )
                )

            else:

                class_name = str(
                    int(class_id)
                )

            detections.append(
                Detection(
                    class_id=int(
                        class_id
                    ),
                    class_name=class_name,
                    confidence=float(
                        confidences[index]
                    ),
                    x_c=x_c,
                    y_c=y_c,
                    width=width,
                    height=height,
                )
            )

        # ---------------------------------------------------------
        # Separate model classes
        #
        # Class 0 -> marker
        # Class 1 -> ball
        # ---------------------------------------------------------

        balls = [
            detection
            for detection
            in detections
            if (
                detection.class_id == 1
                or detection.class_name.lower() == "ball"
            )
        ]

        markers = [
            detection
            for detection
            in detections
            if (
                detection.class_id == 0
                or detection.class_name.lower() == "marker"
            )
        ]

        # If multiple balls are detected, use the one with the
        # highest confidence.
        best_ball = (
            max(
                balls,
                key=lambda detection:
                    detection.confidence,
            )
            if balls
            else None
        )

        return FrameDetections(
            balls=balls,
            markers=markers,
            best_ball=best_ball,
        )