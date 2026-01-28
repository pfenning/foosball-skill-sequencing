import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List

import numpy as np


@dataclass(frozen=True)
class CalibrationArtifacts:
    calib_id: str
    calib_dir: Path
    combined_map_path: Path
    x_lines: List[int]

    @property
    def arrays_dir(self) -> Path:
        return self.calib_dir / "arrays"

    @property
    def json_dir(self) -> Path:
        return self.calib_dir / "json"


def _read_active_pointer(pointer_path: Path) -> Optional[str]:
    if not pointer_path.exists():
        return None
    payload = json.loads(pointer_path.read_text(encoding="utf-8"))
    cid = payload.get("calib_id")
    return str(cid) if cid else None


def resolve_active_calibration(artifacts_root: Path) -> CalibrationArtifacts:
    """
    Primär: artifacts/calibrations/registry/active_calibration_pointer.json
    Fallback: artifacts/registry/active_calibration_pointer.json (für Legacy-Repo-Zustände)
    """
    primary = artifacts_root / "calibrations" / "registry" / "active_calibration_pointer.json"
    fallback = artifacts_root / "registry" / "active_calibration_pointer.json"

    calib_id = _read_active_pointer(primary) or _read_active_pointer(fallback)
    if calib_id is None:
        raise FileNotFoundError(
            f"Kein aktiver Calibration-Pointer gefunden unter {primary} (oder fallback {fallback})."
        )

    calib_dir = artifacts_root / "calibrations" / calib_id
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration-Dir existiert nicht: {calib_dir}")

    combined_map_path = calib_dir / "arrays" / "combined_map.npy"
    if not combined_map_path.exists():
        raise FileNotFoundError(f"combined_map.npy fehlt: {combined_map_path}")

    x_lines_path = calib_dir / "json" / "x_lines.json"
    if not x_lines_path.exists():
        raise FileNotFoundError(f"x_lines.json fehlt: {x_lines_path}")

    x_payload = json.loads(x_lines_path.read_text(encoding="utf-8"))
    x_lines = x_payload.get("x_lines")
    if not isinstance(x_lines, list) or not all(isinstance(v, int) for v in x_lines):
        raise ValueError(f"x_lines.json hat unerwartetes Format: {x_lines_path}")

    return CalibrationArtifacts(
        calib_id=calib_id,
        calib_dir=calib_dir,
        combined_map_path=combined_map_path,
        x_lines=x_lines,
    )


def load_combined_map(path: Path) -> np.ndarray:
    return np.load(path)
