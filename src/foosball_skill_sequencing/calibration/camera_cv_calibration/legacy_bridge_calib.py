
import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Optional, Tuple, List

import numpy as np


def _import_module_from_path_with_name(module_name: str, file_path: Path) -> ModuleType:
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    if module_name in sys.modules:
        del sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for module '{module_name}' from: {file_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _import_cv_statedetection_safely(module_name: str, file_path: Path) -> ModuleType:
    """
    Safe-import for calibration use-cases:
      - removes known top-level camera/grabbing calls and main() calls
      - still loads full module (needed for UI helpers in legacy)
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    src = file_path.read_text(encoding="utf-8", errors="ignore")
    replacements: dict[str, int] = {}

    def _passify(pattern: str, label: str, text: str) -> str:
        hits = len(re.findall(pattern, text, flags=re.MULTILINE))
        if hits > 0:
            replacements[label] = hits
        return re.sub(
            pattern,
            lambda m: f"{m.group(1)}pass  # disabled by calibration_2 safe-import",
            text,
            flags=re.MULTILINE,
        )

    # common side effects
    src = _passify(r"^(\s*)BackGroundLoopSample\(\)\s*.*$", "BackGroundLoopSample()", src)
    src = _passify(r"^(\s*)main\(\)\s*$", "main()", src)
    src = _passify(r"^(\s*)cam\.StartGrabbing.*$", "cam.StartGrabbing", src)
    src = _passify(r"^(\s*)cam\.StopGrabbing\(\)\s*$", "cam.StopGrabbing", src)

    if module_name in sys.modules:
        del sys.modules[module_name]

    mod = ModuleType(module_name)
    mod.__file__ = str(file_path)
    sys.modules[module_name] = mod

    code = compile(src, str(file_path), "exec")
    exec(code, mod.__dict__)

    mod.__dict__["__safe_import__"] = True
    mod.__dict__["__safe_import_patches__"] = replacements
    mod.__dict__["__legacy_source__"] = str(file_path)
    return mod


def load_legacy_calib_modules(
    *,
    cv_statedetection_path: Path,
    cv_functions_path: Path,
) -> Tuple[Any, Any]:
    """
    Loads legacy modules for calibration UI/math.
    cv_functions must be importable as 'cv_functions' for legacy internal imports.
    """
    cv_functions_path = Path(cv_functions_path).resolve()
    cv_statedetection_path = Path(cv_statedetection_path).resolve()

    legacy_dir = str(cv_functions_path.parent)
    if legacy_dir not in sys.path:
        sys.path.insert(0, legacy_dir)

    cvfuncs = _import_module_from_path_with_name("cv_functions", cv_functions_path)
    statedet = _import_cv_statedetection_safely("CV_statedetection", cv_statedetection_path)
    return statedet, cvfuncs


def compute_H_via_legacy_get_H(statedet: Any, img_gray: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Calls legacy statedet.get_H(img_gray).

    Supports both variants:
      A) legacy returns H only (np.ndarray)  -> capture clicked points by wrapping pick_points
      B) legacy returns (H, pts_sorted)      -> use pts_sorted directly
    """
    if not hasattr(statedet, "get_H"):
        raise AttributeError("Legacy CV_statedetection.get_H(img_mono) not found.")

    h, w = img_gray.shape[:2]
    setattr(statedet, "cam_px_height", int(h))
    setattr(statedet, "cam_px_width", int(w))

    if not hasattr(statedet, "scale"):
        setattr(statedet, "scale", 0.5)
    if not hasattr(statedet, "gamma"):
        setattr(statedet, "gamma", 0.3)

    captured_points: List[List[int]] = []
    orig_pick_points = getattr(statedet, "pick_points", None)

    if callable(orig_pick_points):
        def _pick_points_wrapper(img, n):
            pts = orig_pick_points(img, n)
            arr = np.asarray(pts, dtype=float).reshape(-1, 2)
            captured_points.clear()
            captured_points.extend([[int(round(x)), int(round(y))] for x, y in arr.tolist()])
            return pts

        setattr(statedet, "pick_points", _pick_points_wrapper)

    try:
        ret = statedet.get_H(img_gray)
    finally:
        if callable(orig_pick_points):
            setattr(statedet, "pick_points", orig_pick_points)

    # Variant B: (H, pts_sorted)
    if isinstance(ret, (tuple, list)) and len(ret) == 2:
        H, pts = ret
        H = np.asarray(H, dtype=float)
        pts_arr = np.asarray(pts, dtype=float).reshape(-1, 2)
        pts_list = [[int(round(x)), int(round(y))] for x, y in pts_arr.tolist()]
    # Variant A: H only
    else:
        H = np.asarray(ret, dtype=float)
        pts_list = captured_points  # <-- comes from wrapped pick_points

    if H.shape != (3, 3):
        raise ValueError(f"Legacy H has invalid shape {H.shape}; expected (3,3)")

    if len(pts_list) != 4:
        raise ValueError(
            f"Could not obtain 4 points from legacy. Got {len(pts_list)} points. "
            f"If your legacy get_H returns only H, pick_points must be used and wrapped."
        )

    return H, pts_list




def pick_x_lines_via_legacy(cvfuncs: Any, img_bgr: np.ndarray, n_lines: int) -> List[int]:
    """
    Calls legacy cv_functions.pick_lines_cv2(img_bgr, n_lines).
    """
    if not hasattr(cvfuncs, "pick_lines_cv2"):
        raise AttributeError("Legacy cv_functions.pick_lines_cv2(img, n) not found.")

    arr = np.asarray(cvfuncs.pick_lines_cv2(img_bgr, int(n_lines))).astype(float)
    return [int(round(x)) for x in arr.tolist()]
