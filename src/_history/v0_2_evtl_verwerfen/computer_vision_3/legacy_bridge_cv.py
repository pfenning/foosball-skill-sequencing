import importlib
import importlib.util
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------
# Low-level import helpers (analog zu legacy_bridge_calib.py)
# ---------------------------------------------------------------------
import ast
from types import ModuleType
from typing import Iterable, Dict

import ast
from types import ModuleType
from typing import Iterable, Dict

def import_selected_functions_from_file(module_name: str, file_path: Path, fn_names: Iterable[str]) -> ModuleType:
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    src = file_path.read_text(encoding="utf-8", errors="ignore")
    tree = ast.parse(src, filename=str(file_path))

    wanted = set(fn_names)
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    found = {n.name for n in selected}
    missing = sorted(wanted - found)
    if missing:
        raise ImportError(f"Missing legacy function(s) in {file_path.name}: {missing}")

    mod = ModuleType(module_name)
    mod.__file__ = str(file_path)

    scope: Dict[str, object] = {"np": np}

    mod_ast = ast.Module(body=selected, type_ignores=[])
    code = compile(mod_ast, str(file_path), "exec")
    exec(code, scope, scope)

    for name in wanted:
        mod.__dict__[name] = scope[name]

    mod.__dict__["__function_only_import__"] = True
    mod.__dict__["__function_only_names__"] = sorted(wanted)
    mod.__dict__["__legacy_source__"] = str(file_path)
    return mod




def _import_module_from_path_with_name(module_name: str, file_path: Path) -> ModuleType:
    """
    Importiert eine .py-Datei so, dass sie im Interpreter unter exakt module_name
    als sys.modules[module_name] verfügbar ist.
    Wichtig für Legacy, die absolute Imports wie `import cv_functions` erwartet.
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    # stale/cached module entfernen
    if module_name in sys.modules:
        del sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for module '{module_name}' from: {file_path}")

    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod  # vor exec registrieren
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _safe_import_legacy_module(
    module_name: str,
    file_path: Path,
    *,
    disable_patterns: Optional[Dict[str, str]] = None,
) -> ModuleType:
    """
    Importiert Legacy-Datei als Modul, neutralisiert aber bekannte Top-Level Side-Effects.
    Das ist eine "safe import" Strategie: Code bleibt inhaltlich, aber run-at-import wird deaktiviert.

    disable_patterns: dict[label -> regex], jede Zeile/Statement, das matcht, wird zu 'pass' umgeschrieben.
    """
    file_path = Path(file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    src = file_path.read_text(encoding="utf-8", errors="ignore")

    replacements: Dict[str, int] = {}

    def _passify(pattern: str, label: str, text: str) -> str:
        hits = len(re.findall(pattern, text, flags=re.MULTILINE))
        if hits:
            replacements[label] = hits
        return re.sub(
            pattern,
            lambda m: f"{m.group(1)}pass  # disabled by safe-import",
            text,
            flags=re.MULTILINE,
        )

    # Default: sehr konservativ, nur klar gefährliche Side-Effects
    patterns = disable_patterns or {
        "main_call": r"^(\s*)main\(\)\s*$",
        "background_loop_call": r"^(\s*)BackGroundLoopSample\(\)\s*.*$",
        "start_grabbing": r"^(\s*)cam\.StartGrabbing.*$",
        "stop_grabbing": r"^(\s*)cam\.StopGrabbing\(\)\s*$",
        "thread_start": r"^(\s*)threading\.Thread\(.+\)\.start\(\)\s*$",
        "os_makedirs": r"^(\s*)os\.makedirs\(.+\)\s*$",
    }

    for label, pat in patterns.items():
        src = _passify(pat, label, src)

    # stale entfernen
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


# ---------------------------------------------------------------------
# Public Ops container
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class LegacyCvOps:
    # Translation / Rotation primitives used by our pipeline
    decode_grycode: Callable
    phase_of_main_frequenz: Callable
    combine_angle_gray_phase_v4: Callable

    # Optional (falls du irgendwann wieder Barcode willst):
    # find_barcode: Optional[Callable] = None

    # For provenance/debug
    cv_functions_mod: Optional[ModuleType] = None
    cv_statedetection_mod: Optional[ModuleType] = None


def load_legacy_cv_ops(*, cv_functions_path: Path, cv_statedetection_path: Path) -> LegacyCvOps:
    """
    Full-import der Legacy Module:
      - cv_functions wird unter exakt 'cv_functions' geladen
      - CV_statedetection wird unter exakt 'CV_statedetection' geladen (safe-import)

    Dadurch sind alle internen Helper/Imports verfügbar -> keine NameError-Kaskaden.
    """
    cv_functions_path = Path(cv_functions_path).resolve()
    cv_statedetection_path = Path(cv_statedetection_path).resolve()

    legacy_dir = cv_functions_path.parent
    legacy_dir_str = str(legacy_dir)

    if legacy_dir_str not in sys.path:
        sys.path.insert(0, legacy_dir_str)

    # 1) cv_functions "normal" importieren (meist side-effect-frei)
    cvf = _import_module_from_path_with_name("cv_functions", cv_functions_path)

    # 2) Aus CV_statedetection nur die eine benötigte Funktion ziehen
    cvs = import_selected_functions_from_file(
        "CV_statedetection_functions_only",
        cv_statedetection_path,
        fn_names=[
            "combine_angle_gray_phase_v4",
            "wrap_to",
        ],
    )

    # --- Inject dependencies into functions-only CV_statedetection module
    # combine_angle_gray_phase_v4 expects decode_grycode as a global
    # --- PATCH: inject required globals into the extracted function scope
    combine = getattr(cvs, "combine_angle_gray_phase_v4")
    combine.__globals__["decode_grycode"] = getattr(cvf, "decode_grycode")

    # Legacy expects n_b as global for scaling inside combine_angle_gray_phase_v4
    # (If you already set it elsewhere, keeping it here is still harmless.)
    combine.__globals__.setdefault("n_b", 3)
    combine.__globals__.setdefault("n_ph", 5)

    # helper from the same functions-only module
    combine.__globals__["wrap_to"] = getattr(cvs, "wrap_to")

    # defaults; besser später pro-run aus YAML setzen
    combine.__globals__.setdefault("phase_shift", 0.0)
    combine.__globals__.setdefault("wrap_min", -8)
    combine.__globals__.setdefault("wrap_max", 8)

    # required fns
    for fn in ("decode_grycode", "phase_of_main_frequenz"):
        if not hasattr(cvf, fn):
            raise AttributeError(f"Legacy cv_functions.{fn} not found.")

    if not hasattr(cvs, "combine_angle_gray_phase_v4"):
        raise AttributeError("Legacy CV_statedetection.combine_angle_gray_phase_v4 not found.")

    # optional
    # find_barcode = getattr(cvs, "find_barcode", None)

    return LegacyCvOps(
        decode_grycode=getattr(cvf, "decode_grycode"),
        phase_of_main_frequenz=getattr(cvf, "phase_of_main_frequenz"),
        combine_angle_gray_phase_v4=combine,
        # find_barcode=None,
        cv_functions_mod=cvf,
        cv_statedetection_mod=cvs,
    )


# ---------------------------------------------------------------------
# Parameter injection (FDM: Werte kommen aus Config/Artefakten, nicht Legacy)
# ---------------------------------------------------------------------

def configure_legacy_cv_for_run(
    ops,
    *,
    img_shape_hw: Tuple[int, int],
    rods_cfg: Any,
    scale: float = 0.5,
    gamma: float = 1.0,
) -> None:
    h, w = int(img_shape_hw[0]), int(img_shape_hw[1])

    # --- Always configure cv_functions module globals (often used across legacy funcs)
    if getattr(ops, "cv_functions_mod", None) is not None:
        cvf = ops.cv_functions_mod
        cvf.__dict__["cam_px_height"] = h
        cvf.__dict__["cam_px_width"] = w
        cvf.__dict__["scale"] = float(scale)
        cvf.__dict__["gamma"] = float(gamma)

    # --- If we have a functions-only statedetection module, do NOT rely on its module globals.
    #     Instead, set globals on the extracted combine function itself.
    combine = ops.combine_angle_gray_phase_v4

    combine.__globals__["n_b"] = int(rods_cfg.graycode.n_bits_graycode)
    combine.__globals__["n_ph"] = int(rods_cfg.graycode.n_bits_phasecode)
    combine.__globals__["phase_shift"] = float(rods_cfg.graycode.phase_shift)
    combine.__globals__["wrap_min"] = float(rods_cfg.graycode.wrap_min)
    combine.__globals__["wrap_max"] = float(rods_cfg.graycode.wrap_max)

    # required helper for combine (must have been imported via functions-only import)
    cvs = getattr(ops, "cv_statedetection_mod", None)
    if cvs is None or "wrap_to" not in getattr(cvs, "__dict__", {}):
        raise RuntimeError(
            "configure_legacy_cv_for_fun: wrap_to not available. "
            "Ensure legacy_bridge_cv imports ['combine_angle_gray_phase_v4','wrap_to'] from CV_statedetection.py."
        )
    combine.__globals__["wrap_to"] = cvs.__dict__["wrap_to"]

    # also ensure decode_grycode is available inside combine (needed by legacy combine implementation)
    if getattr(ops, "decode_grycode", None) is None:
        raise RuntimeError("configure_legacy_cv_for_fun: ops.decode_grycode is missing.")
    combine.__globals__["decode_grycode"] = ops.decode_grycode


# ---------------------------------------------------------------------
# Core estimation (Translation via ref_marker, Rotation via legacy funcs)
# ---------------------------------------------------------------------

def _norm_xcorr(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32, copy=False)
    b = b.astype(np.float32, copy=False)
    a = a - float(np.mean(a))
    b = b - float(np.mean(b))
    da = float(np.dot(a, a))
    db = float(np.dot(b, b))
    if da <= 1e-12 or db <= 1e-12:
        return -1.0
    return float(np.dot(a, b) / np.sqrt(da * db))


def estimate_y_trans_via_ref_marker(
    *,
    line_mean: np.ndarray,
    ref_marker: np.ndarray,
    o_m_mid_px: float,
    o_c_px: int,
    corr_interpolation: bool,
) -> float:
    line_mean = np.asarray(line_mean).astype(np.float32, copy=False)
    tmpl = np.asarray(ref_marker).astype(np.float32, copy=False)

    L = int(tmpl.shape[0])
    half = L // 2

    c0 = int(round(o_m_mid_px))
    lo_c = max(half, c0 - int(o_c_px))
    hi_c = min(len(line_mean) - (L - half), c0 + int(o_c_px) + 1)

    if hi_c <= lo_c:
        lo_c = half
        hi_c = len(line_mean) - (L - half)

    best_c = None
    best_s = -1e9
    scores = []

    for c in range(lo_c, hi_c):
        seg = line_mean[c - half : c - half + L]
        s = _norm_xcorr(seg, tmpl)
        scores.append(s)
        if s > best_s:
            best_s = s
            best_c = c

    if best_c is None:
        return 0.0

    best_c_f = float(best_c)
    if corr_interpolation:
        idx = best_c - lo_c
        if 1 <= idx < len(scores) - 1:
            y1, y2, y3 = scores[idx - 1], scores[idx], scores[idx + 1]
            denom = (y1 - 2.0 * y2 + y3)
            if abs(denom) > 1e-12:
                delta = 0.5 * (y1 - y3) / denom
                best_c_f = float(best_c) + float(delta)

    return best_c_f - float(o_m_mid_px)


def estimate_translation_and_rotation(
    *,
    legacy_ops: LegacyCvOps,
    line_mean: np.ndarray,
    rod_cfg: Any,     # einzelnes Rod (o_m_mid_px, etc.)
    rods_cfg: Any,    # Gesamt cfg (ref_marker, graycode, translation)
    **kwargs: Any,
) -> Tuple[float, float, float, float]:
    """
    Translation:
      - cross correlation of line_mean vs. rods_cfg.ref_marker.values within ±o_c_px around o_m_mid_px

    Rotation:
      - graycode sampling + phase estimation + combine via legacy functions
    """

    # --- translation
    ref_marker = np.asarray(rods_cfg.ref_marker.values, dtype=np.float32)
    o_c_px = int(rods_cfg.translation.o_c_px)
    corr_interp = bool(rods_cfg.translation.corr_interpolation)
    y_trans_px = float(
        estimate_y_trans_via_ref_marker(
            line_mean=np.asarray(line_mean),
            ref_marker=ref_marker,
            o_m_mid_px=float(rod_cfg.o_m_mid_px),
            o_c_px=o_c_px,
            corr_interpolation=corr_interp,
        )
    )

    # --- graycode parameters
    gc = rods_cfg.graycode
    if not bool(getattr(gc, "enabled", True)):
        return y_trans_px, 0.0, 0.0, 0.0

    n_ph = int(gc.n_bits_phasecode)
    s_m_px = float(gc.s_m_px)
    d_y_phase_px = int(gc.d_y_phase_px)
    d_x_phase_px = int(gc.d_x_phase_px)
    T_s_1_px = int(gc.T_s_1_px)
    phase_shift = float(gc.phase_shift)
    wrap_min = float(gc.wrap_min)
    wrap_max = float(gc.wrap_max)

    # --- build gray_code by sampling around marker
    thresh = float(np.mean(line_mean))
    gray_code = 0
    for i in range(1, n_ph + 1):
        idx = int(round(y_trans_px + float(rod_cfg.o_m_mid_px) + (i - 3) * s_m_px))
        idx = int(np.clip(idx, 0, len(line_mean) - 1))
        gray_code = (gray_code << 1) | (0 if line_mean[idx] >= thresh else 1)

    angle_gray_deg = float(legacy_ops.decode_grycode(gray_code) / (2 ** n_ph) * 360.0)
    cut_bits = max(1, n_ph - 2)
    angle_gray_cut_deg = float(legacy_ops.decode_grycode(gray_code >> 2) / (2 ** cut_bits) * 360.0)

    # --- phase patch around marker location
    idx_ref = int(round(y_trans_px + float(rod_cfg.o_m_mid_px)))
    idx_ref = int(np.clip(idx_ref, 0, len(line_mean) - 1))
    lo = max(0, idx_ref - d_x_phase_px)
    hi = min(len(line_mean), idx_ref + d_x_phase_px + 1)
    phase_patch = np.asarray(line_mean[lo:hi], dtype=np.float32)

    # NOTE: Legacy-Signatur: in deiner Legacy nimmt phase_of_main_frequenz offenbar 2 Args.
    # Wir callen daher defensiv (erst n_ph, dann fallback T_s_1).
    try:
        phase = float(legacy_ops.phase_of_main_frequenz(phase_patch, n_ph))
    except TypeError:
        phase = float(legacy_ops.phase_of_main_frequenz(phase_patch, T_s_1_px))

    # systematische Parameter (falls Legacy sie intern nutzt)
    # Wenn deine Legacy eine Korrektur via phase_shift/wrap erwartet,
    # dann muss das in legacy combine oder in phase_of_main_frequenz selbst passieren.
    # Wir geben phase_shift/wrap nicht als args rein, weil die Signatur abweicht.
    # (Wenn nötig: setze diese als Legacy-Globals via configure_legacy_cv_for_run.)

    angle_final_deg, _aux = legacy_ops.combine_angle_gray_phase_v4(gray_code, phase)
    angle_final_deg = float(angle_final_deg)

    return y_trans_px, angle_final_deg, angle_gray_deg, angle_gray_cut_deg
