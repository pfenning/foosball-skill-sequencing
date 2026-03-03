from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RodRangeCalibrationProduct:
    """Ergebnis der Rod-Kalibrierung.

    y_min/y_max: Translatorische Anschläge pro Rod (in Pixeln aus dem *kalibrierten* Bild und in mm in
    Weltkoordinaten; Ursprung im translatorischen Zentrum der Stange).

    angle_zero_deg: Referenzwinkel pro Rod in Grad (0° entspricht "Figuren nach unten").
    """

    rod_calib_id: str
    artifacts_dir: Path

    y_min_px: List[float]
    y_max_px: List[float]
    y_min_mm: List[float]
    y_max_mm: List[float]

    angle_zero_deg: List[float]

    camera_calib_id: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "rod_calib_id": self.rod_calib_id,
            "artifacts_dir": str(self.artifacts_dir),
            "camera_calib_id": self.camera_calib_id,
            "y_min_px": self.y_min_px,
            "y_max_px": self.y_max_px,
            "y_min_mm": self.y_min_mm,
            "y_max_mm": self.y_max_mm,
            "angle_zero_deg": self.angle_zero_deg,
        }
