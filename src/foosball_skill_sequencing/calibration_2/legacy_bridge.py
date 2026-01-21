"""
Ziel: exakt dieselbe Interaktion/Mathematik wie Legacy – aber kapsuliert.
Funktionen (konzeptionell):
    - pick_points_cv2(img, n=4) -> list[tuple[int,int]]
        (implementiert wie Legacy pick_points() inkl. Skalierung/Gamma; Legacy hat genau diese UI-Mechanik)
    - compute_H_from_points(img, points) -> np.ndarray
        (Legacy: Punkte sortieren, cv2.getPerspectiveTransform, optional Preview via warpPerspective)
    - pick_x_lines_cv2(img, n_lines) -> list[int]
        (entspricht der Legacy-Idee “Linien wählen”, die in cv_functions.py existiert bzw. im Legacy-Skript referenziert wird)
Wichtig: legacy_bridge.py darf keine Kamera öffnen und keine globalen Parameter enthalten. Es ist reine UI/Mathe.
"""

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any, Tuple, Optional, List
import sys

import numpy as np


def _import_module_from_path_with_name(module_name: str, file_path: Path) -> ModuleType:
    """
    Importiert eine .py-Datei so, dass sie im Interpreter unter exakt module_name
    als sys.modules[module_name] verfügbar ist.

    Das ist entscheidend für Legacy-Code, der 'import cv_functions' oder
    'from cv_functions import ...' erwartet.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    # stale/cached module entfernen (PyCharm/Windows besonders relevant)
    if module_name in sys.modules:
        del sys.modules[module_name]

    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create spec for module '{module_name}' from: {file_path}")

    mod = importlib.util.module_from_spec(spec)

    # wichtig: vor exec_module registrieren (für zirkuläre Imports im Legacy)
    sys.modules[module_name] = mod

    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod

from types import ModuleType

def _import_cv_statedetection_safely(module_name: str, file_path: Path):
    """
    Importiert CV_statedetection.py ohne Top-Level Side-Effects.
    Dokumentiert explizit, welche Eingriffe vorgenommen wurden.
    """
    import sys
    import re
    from types import ModuleType

    if not file_path.exists():
        raise FileNotFoundError(f"Legacy file not found: {file_path}")

    src = file_path.read_text(encoding="utf-8", errors="ignore")

    # --- Patch-Zähler (DAS ist dein `replacements`) ---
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

    # --- bekannte Side-Effects neutralisieren ---
    src = _passify(r"^(\s*)BackGroundLoopSample\(\)\s*.*$", "BackGroundLoopSample", src)
    src = _passify(r"^(\s*)os\.makedirs\(.+\)\s*$", "os.makedirs", src)
    src = _passify(r"^(\s*)main\(\)\s*$", "main()", src)
    src = _passify(r"^(\s*)cam\.StartGrabbing.*$", "cam.StartGrabbing", src)
    src = _passify(r"^(\s*)cam\.StopGrabbing\(\)\s*$", "cam.StopGrabbing", src)

    # --- Modul sauber laden ---
    if module_name in sys.modules:
        del sys.modules[module_name]

    mod = ModuleType(module_name)
    mod.__file__ = str(file_path)
    sys.modules[module_name] = mod

    code = compile(src, str(file_path), "exec")
    exec(code, mod.__dict__)

    # --- HIER (und NUR hier!) die Provenance-Flags setzen ---
    mod.__dict__["__safe_import__"] = True
    mod.__dict__["__safe_import_patches__"] = replacements

    return mod




def load_legacy_modules(
    *,
    cv_statedetection_path: Optional[Path] = None,
    cv_functions_path: Optional[Path] = None,
    cv_statedetection_module: Optional[str] = None,
    cv_functions_module: Optional[str] = None,
) -> Tuple[Any, Any]:
    """
    Lädt Legacy so, dass interne Legacy-Imports funktionieren.

    Kernprinzip:
      - cv_functions wird unter dem *exakten Namen* 'cv_functions' importiert
      - CV_statedetection wird unter dem *exakten Namen* 'CV_statedetection' importiert
      - der Legacy-Ordner wird temporär an sys.path angehängt
    """

    # --- Modul-Import via "echtem" Package (wenn Legacy sauber paketiert ist) ---
    if cv_statedetection_module is not None and cv_functions_module is not None:
        statedet = importlib.import_module(cv_statedetection_module)
        cvfuncs = importlib.import_module(cv_functions_module)
        return statedet, cvfuncs

    # --- Pfad-Import (robust für unstrukturierte Legacy) ---
    if cv_statedetection_path is None or cv_functions_path is None:
        raise ValueError("For path-based loading, both cv_statedetection_path and cv_functions_path are required.")

    cv_statedetection_path = Path(cv_statedetection_path).resolve()
    cv_functions_path = Path(cv_functions_path).resolve()

    # Beide sollten im gleichen Legacy-Verzeichnis liegen
    legacy_dir = cv_functions_path.parent

    # sys.path so erweitern, dass 'import cv_functions' im Legacy funktioniert
    # (und auch andere lokale Legacy-Dateien importierbar sind)
    legacy_dir_str = str(legacy_dir)
    added_to_syspath = False
    if legacy_dir_str not in sys.path:
        sys.path.insert(0, legacy_dir_str)
        added_to_syspath = True

    try:
        # 1) cv_functions MUSS zuerst unter dem Namen 'cv_functions' geladen werden
        cvfuncs = _import_module_from_path_with_name("cv_functions", cv_functions_path)

        # 2) anschließend CV_statedetection unter dem Namen 'CV_statedetection'
        #    (damit evtl. 'import CV_statedetection' / Relikte funktionieren)
        statedet = _import_cv_statedetection_safely("CV_statedetection", cv_statedetection_path)

        return statedet, cvfuncs

    finally:
        # sys.path Cleanup: optional.
        # Ich empfehle es NICHT zu entfernen, weil Legacy oft weitere Module nachlädt (lazy imports).
        # Falls du es dennoch strikt halten willst, dann nur entfernen, wenn du sicher bist,
        # dass Legacy später nichts mehr nachimportiert.
        if False and added_to_syspath:
            try:
                sys.path.remove(legacy_dir_str)
            except ValueError:
                pass


def compute_H_via_legacy_get_H(statedet: Any, img_gray: np.ndarray) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Reproduziert Legacy exakt:
      H = CV_statedetection.get_H(img_mono)

    Zusätzlich: greift die interaktiv geklickten Punkte ab (falls get_H intern pick_points nutzt).
    Rückgabe:
      - H (3x3)
      - points: [[x,y], ...] (Liste, typischerweise 4 Punkte)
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

    # --- monkeypatch pick_points, falls vorhanden ---
    orig_pick_points = getattr(statedet, "pick_points", None)

    if callable(orig_pick_points):
        def _pick_points_wrapper(img, n):
            pts = orig_pick_points(img, n)
            # pts kann Liste oder np.array sein
            arr = np.asarray(pts).reshape(-1, 2)
            captured_points.clear()
            captured_points.extend([[int(round(x)), int(round(y))] for x, y in arr.tolist()])
            return pts

        setattr(statedet, "pick_points", _pick_points_wrapper)

    try:
        H = np.asarray(statedet.get_H(img_gray), dtype=float)
    finally:
        # restore
        if callable(orig_pick_points):
            setattr(statedet, "pick_points", orig_pick_points)

    if H.shape != (3, 3):
        raise ValueError(f"Legacy H has invalid shape {H.shape}; expected (3,3)")

    return H, captured_points


def pick_x_lines_via_legacy(cvfuncs: Any, img_bgr: np.ndarray, n_lines: int) -> List[int]:
    """
    Reproduziert Legacy x_lines Auswahl:
      x_lines = cv_functions.pick_lines_cv2(img_bgr, n)
    (Legacy speichert x_lines als Mittellinien der Stangen.) :contentReference[oaicite:4]{index=4}
    """
    if not hasattr(cvfuncs, "pick_lines_cv2"):
        raise AttributeError("Legacy cv_functions.pick_lines_cv2(img, n) not found.")

    arr = np.asarray(cvfuncs.pick_lines_cv2(img_bgr, int(n_lines))).astype(float)
    # pick_lines_cv2 liefert x in float (weil /scale), wir runden auf int Pixel.
    x_lines = [int(round(x)) for x in arr.tolist()]
    return x_lines
