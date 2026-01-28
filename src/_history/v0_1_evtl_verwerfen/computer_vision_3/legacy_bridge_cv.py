"""
Safe Import + Legacy Aufrufe kapseln
"""
# src/foosball_skill_sequencing/computer_vision_3/legacy_adapter.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Dict

import numpy as np

from foosball_skill_sequencing.calibration_2.legacy_bridge_calib import load_legacy_modules


@dataclass(frozen=True)
class LegacyModules:
    cv_state: Any
    cv_functions: Any


def load_legacy(spec) -> LegacyModules:
    """
    Uses the existing safe-import mechanism from calibration_2.legacy_bridge.
    Ensures:
      - modules are loaded under the exact names expected by legacy code
      - __safe_import__ and __safe_import_patches__ are set
    """
    cv_state, cv_functions = load_legacy_modules(
        cv_statedetection_path=Path(spec.cv_statedetection_path),
        cv_functions_path=Path(spec.cv_functions_path),
        cv_statedetection_module=spec.cv_statedetection_module,
        cv_functions_module=spec.cv_functions_module,
    )
    return LegacyModules(cv_state=cv_state, cv_functions=cv_functions)


def legacy_extract_line_mean(cv_functions: Any, img: np.ndarray, x_line: int, line_width_px: int) -> np.ndarray:
    """
    Preferred: use a legacy function if present; fallback to simple mean.
    This does not 'rewrite' algorithms; it's an IO convenience.
    """
    fn = getattr(cv_functions, "extract_line_mean", None)
    if callable(fn):
        return fn(img, x_line=x_line, line_width=line_width_px)
    # minimal fallback (safe): mean over a small vertical stripe
    x0 = max(0, int(x_line - line_width_px // 2))
    x1 = min(img.shape[1], int(x_line + (line_width_px + 1) // 2))
    stripe = img[:, x0:x1]
    if stripe.ndim == 3:
        stripe = stripe.mean(axis=2)
    return stripe.mean(axis=1)


def legacy_translation(cv_state: Any, line_mean: np.ndarray, **kwargs) -> Dict[str, Any]:
    """
    Calls the legacy translation pipeline if available.
    You will need to map the function name to your legacy version (see TODO).
    """
    # TODO: adapt to your legacy naming. Common candidates:
    # - find_barcode(line, barcode_pattern)
    # - or a wrapper function in CV_statedetection like cv_rot_trans / CV_stange
    fn = getattr(cv_state, "find_barcode", None) or getattr(cv_state, "translation", None)
    if not callable(fn):
        raise AttributeError("Legacy translation function not found. Please map function name in legacy_adapter.py.")
    out = fn(line_mean, **kwargs)
    return {"raw": out}


def legacy_rotation(cv_state: Any, img: np.ndarray, y_trans_px: float, x_line: int, **kwargs) -> Dict[str, Any]:
    """
    Calls the legacy graycode+phase rotation pipeline if available.
    """
    fn = getattr(cv_state, "cv_rot_trans", None) or getattr(cv_state, "rotation", None)
    if not callable(fn):
        raise AttributeError("Legacy rotation function not found. Please map function name in legacy_adapter.py.")
    out = fn(img=img, y_trans=y_trans_px, x_line=x_line, **kwargs)
    return {"raw": out}
