"""
trennt Vorverarbeitung, Schätzung, Detektion -> FDM-Pipeline
    1. Preprocess: cv2.remap auf ein kalibriertes Koordinatensystem (kombinierte Map)
    2. Pro-Frame-Konfiguration: configure_legacy_cv_for_run(...)
    3. Pro-Stange: Linienmittelung → estimate_translation_and_rotation(...)
    4. Optional: Ball-Detektion “degrade gracefully” (kein Crash, wenn Abhängigkeiten fehlen)
"""
from dataclasses import dataclass
from typing import List, Optional, Any

import numpy as np
import cv2

from .legacy_bridge_cv import (
    LegacyCvOps,
    configure_legacy_cv_for_run,
    estimate_translation_and_rotation,
)

# Ball detection: soll nicht hart crashen, wenn Legacy-Dependencies fehlen
from .ball_detection import BallDetector, NoBallDetector, LegacyYoloBallDetector, BallDetection


@dataclass
class RodResult:
    rod_name: str
    x_line: int
    y_trans_px: float
    angle_deg: float
    angle_gray_deg: float
    angle_gray_cut_deg: float


@dataclass
class FrameResult:
    frame_idx: int
    timestamp: float
    rods: List[RodResult]
    ball: BallDetection


class CvPipeline:
    """
    Pipeline verarbeitet einen einzelnen Frame (grau) und liefert:
      - pro Stange: Translation & Rotation
      - Ball-Detektion (optional, degrade gracefully)
    """

    def __init__(
        self,
        *,
        rods_cfg: Any,
        det_cfg: Any,
        legacy_ops: LegacyCvOps,
        ref_marker: np.ndarray,
        combined_map: np.ndarray,
        x_lines: List[float],
        interpolation: int,
        device: str = "cpu",
    ):
        self.rods_cfg = rods_cfg
        self.det_cfg = det_cfg
        self.legacy_ops: LegacyCvOps = legacy_ops

        self.ref_marker = np.asarray(ref_marker, dtype=np.float32)
        self.combined_map = combined_map
        self.x_lines = list(x_lines)
        self.interpolation = interpolation
        self.device = device

        # Ball detector: optional
        self.ball_detector: BallDetector = NoBallDetector()
        self.ball_detector_error: Optional[str] = None

        # det_cfg kann unterschiedlich modelliert sein; wir prüfen defensiv.
        try:
            enabled = bool(getattr(det_cfg, "enabled", False))
            kind = getattr(det_cfg, "kind", None)
            obj_cfg = getattr(det_cfg, "object_detection", None)
            if enabled and kind == "legacy_object_detector":
                if not obj_cfg:
                    raise ValueError("detection.enabled=true aber object_detection ist leer.")
                try:
                    self.ball_detector = LegacyYoloBallDetector(obj_cfg, device=device)
                except ImportError as e:
                    # Degrade gracefully
                    self.ball_detector = NoBallDetector()
                    self.ball_detector_error = str(e)
        except Exception as e:
            # Auch hier: degrade gracefully
            self.ball_detector = NoBallDetector()
            self.ball_detector_error = f"BallDetector init failed: {e}"

    def preprocess(self, img_gray: np.ndarray) -> np.ndarray:
        # remap auf kalibriertes Koordinatensystem
        return cv2.remap(img_gray, self.combined_map, None, self.interpolation)

    def process_frame(self, img_gray: np.ndarray, frame_idx: int, timestamp: float) -> FrameResult:
        img_cal = self.preprocess(img_gray)

        # Legacy braucht häufig Bilddimensionen/scale/gamma als Globals
        configure_legacy_cv_for_run(
            self.legacy_ops,
            img_shape_hw=(img_cal.shape[0], img_cal.shape[1]),
            rods_cfg=self.rods_cfg,
            scale=0.5,
            gamma=1.0,
        )

        # Ball detection (optional)
        ball = self.ball_detector.detect(img_cal)

        rods_out: List[RodResult] = []

        # line averaging width
        w = int(getattr(self.det_cfg, "line_avg_width_px", 3))

        for rod in self.rods_cfg.rods:
            if rod.x_line_index < 0 or rod.x_line_index >= len(self.x_lines):
                raise IndexError(f"x_line_index out of range: {rod.rod_name} -> {rod.x_line_index}")

            x_line = float(self.x_lines[rod.x_line_index])
            x = int(round(x_line))
            x = int(np.clip(x, 0, img_cal.shape[1] - 1))

            # robust: Mittelung über kleine Breite
            x0 = max(0, x - w)
            x1 = min(img_cal.shape[1], x + w + 1)
            line_mean = img_cal[:, x0:x1].mean(axis=1).astype(np.float32)

            y_trans, angle_final, angle_gray, angle_gray_cut = estimate_translation_and_rotation(
                legacy_ops=self.legacy_ops,
                line_mean=line_mean,
                rod_cfg=rod,            # einzelnes Rod (o_m_mid_px, etc.)
                rods_cfg=self.rods_cfg, # Gesamtcfg (ref_marker, translation, graycode)
            )

            rods_out.append(
                RodResult(
                    rod_name=rod.rod_name,
                    x_line=int(round(x_line)),
                    y_trans_px=float(y_trans),
                    angle_deg=float(angle_final),
                    angle_gray_deg=float(angle_gray),
                    angle_gray_cut_deg=float(angle_gray_cut),
                )
            )

        return FrameResult(frame_idx=frame_idx, timestamp=timestamp, rods=rods_out, ball=ball)
