"""Block 3: State Estimation (rotation + translation per rod)

Design goal
-----------
Your thesis should not be forced to fully refactor the legacy CV. Therefore
this file implements a *thin adapter*:
- It imports the legacy module (CV_statedetection.py) from a configured legacy
  directory.
- It sets only the required globals (if you provide overrides).
- It reuses the legacy per-rod function `CV_stange(...)` for the actual math.

This lets you document a clean architecture (Block 1-4) while still using the
proven legacy implementation for the core estimation.

Datatypes
---------
- Input image: numpy.ndarray (OpenCV image, usually grayscale)
- Output: dict[str, RodMeasurement]

Requirements
------------
- The legacy directory must contain CV_statedetection.py (and its dependencies,
  e.g. cv_functions.py).

Minimal configuration you typically need
---------------------------------------
- stangen_namen_arr: list[str]
- x_lines: list[int] aligned with stangen_namen_arr

Optional overrides (legacy globals)
----------------------------------
- corr_on, use_corr_on, corr_interpolation_on
- ref_marker, o_c
- line_width, o_m_list_mid, s_m_all, n_ph, n_b, T_s_1, d_x_phasenmessung, d_y_phasenmessung
"""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class RodMeasurement:
    rod_name: str
    timestamp: float
    angle_mess_deg: float
    angle_gray_deg: float
    angle_gray_cut_deg: float
    phase: float
    translation_corr: float
    translation_corr_interpolated: float


class LegacyStateEstimator:
    """Adapter around the legacy CV implementation (CV_statedetection).

    Notes
    -----
    - The legacy module is stateful (globals). This adapter keeps that contained.
    - You can set overrides via `configure(...)` *once* before running.
    """

    def __init__(
        self,
        legacy_dir: str | Path,
        module_name: str = "CV_statedetection",
    ) -> None:
        self.legacy_dir = Path(legacy_dir)
        self.module_name = module_name
        self._mod = None

    def load(self) -> None:
        if not self.legacy_dir.exists():
            raise FileNotFoundError(f"Legacy directory not found: {self.legacy_dir}")

        # Ensure the legacy dir is importable
        legacy_str = str(self.legacy_dir.resolve())
        if legacy_str not in sys.path:
            sys.path.insert(0, legacy_str)

        self._mod = importlib.import_module(self.module_name)

    @property
    def mod(self):
        if self._mod is None:
            raise RuntimeError("Legacy module not loaded. Call load() first.")
        return self._mod

    def configure(self, overrides: Dict[str, Any]) -> None:
        """Set selected globals inside the legacy module."""
        m = self.mod
        for k, v in overrides.items():
            setattr(m, k, v)

    def estimate_frame(self, img: np.ndarray, timestamp: float) -> Dict[str, RodMeasurement]:
        """Estimate measurements for all rods using legacy CV_stange."""
        m = self.mod

        # Required globals
        stangen_namen_arr = getattr(m, "stangen_namen_arr", None)
        x_lines = getattr(m, "x_lines", None)
        n_detected_rods = getattr(m, "n_detected_rods", None)

        if stangen_namen_arr is None or x_lines is None:
            raise RuntimeError(
                "Legacy globals stangen_namen_arr and x_lines must be defined. "
                "Provide them via configure(...)."
            )

        # Normalize / basic validation
        names = list(stangen_namen_arr)
        xs = list(x_lines)
        if len(names) != len(xs):
            raise ValueError(f"len(stangen_namen_arr)={len(names)} must equal len(x_lines)={len(xs)}")
        if n_detected_rods is not None and len(names) != int(n_detected_rods):
            # Not fatal, but worth being explicit
            pass

        # Ensure grayscale for the legacy functions if needed
        if img.ndim == 3 and img.shape[2] in (3, 4):
            # Avoid OpenCV dependency here; legacy uses cv2 but conversion can be done by user in mapping.
            # Fallback: average.
            img_use = (img[..., :3].mean(axis=2)).astype(img.dtype)
        else:
            img_use = img

        # Legacy expects an image to draw debug points into; keep empty unless user enables.
        img_plot = np.array([[]])
        results: Dict[str, RodMeasurement] = {}

        for idx, rod_name in enumerate(names):
            pos_t_pixel = 0  # legacy: if YOLO disabled

            angle_mess, angle_gray, angle_gray_cut, phase, t_corr, t_corr_i = m.CV_stange(
                img_use, pos_t_pixel, int(xs[idx]), idx, img_plot
            )

            results[str(rod_name)] = RodMeasurement(
                rod_name=str(rod_name),
                timestamp=float(timestamp),
                angle_mess_deg=float(angle_mess),
                angle_gray_deg=float(angle_gray),
                angle_gray_cut_deg=float(angle_gray_cut),
                phase=float(phase),
                translation_corr=float(t_corr),
                translation_corr_interpolated=float(t_corr_i),
            )

        return results