from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class BallDetection:
    present: bool
    x_c: Optional[float] = None
    y_c: Optional[float] = None
    w: Optional[float] = None
    h: Optional[float] = None
    conf: Optional[float] = None


class BallDetector:
    def detect(self, img_mono: np.ndarray) -> BallDetection:
        raise NotImplementedError


class NoBallDetector(BallDetector):
    def detect(self, img_mono: np.ndarray) -> BallDetection:
        return BallDetection(present=False)


class LegacyYoloBallDetector(BallDetector):
    """
    Erwartet eine Legacy-ObjectDetector-Implementierung (z.B. utilities.system_interfaces...).
    Wenn nicht verfügbar: verwende NoBallDetector oder setze detection.enabled=false.
    """
    def __init__(self, object_detection_cfg: dict, device: str = "cuda:0"):
        self.cfg = object_detection_cfg
        self.device = device
        self.detector = self._build_detector()

    def _build_detector(self):
        try:
            # Beispielpfad aus deiner Legacy-Struktur:
            from utilities.system_interfaces.state_estimation.object_detector_maker import ObjectDetector
        except Exception as e:
            raise ImportError(
                "Legacy ObjectDetector nicht importierbar. "
                "Setze configs/cv/detection_yolo.yaml: enabled=false oder stelle Legacy-Dependencies bereit."
            ) from e
        return ObjectDetector(None, self.cfg, self.device)

    def detect(self, img_mono: np.ndarray) -> BallDetection:
        obs = self.detector.get_observation(img_mono)
        results = obs["detection_result"]
        boxes = results[0].boxes.xywh.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()
        conf = results[0].boxes.conf.cpu().numpy()

        ball_idx = np.where(cls == 1)[0]
        if len(ball_idx) == 0:
            return BallDetection(present=False)

        best = ball_idx[np.argmax(conf[ball_idx])]
        x_c, y_c, w, h = boxes[best]
        return BallDetection(True, float(x_c), float(y_c), float(w), float(h), float(conf[best]))
