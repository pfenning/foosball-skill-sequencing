"""
Ziel: Minimalprüfungen und Previews, damit Fehlkalibrierungen früh auffallen.
    Prüfen: H invertierbar, Determinante nicht degeneriert
    Prüfen: combined_map dtype/shape plausibel
    Preview: base_calibrated + eingzeichnete x_lines als PNG
"""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class QCResult:
    ok: bool
    messages: List[str]


def qc_homography(H: np.ndarray) -> QCResult:
    msgs: List[str] = []
    if H.shape != (3, 3):
        return QCResult(False, [f"H has shape {H.shape}, expected (3,3)."])

    det = np.linalg.det(H)
    if not np.isfinite(det) or abs(det) < 1e-12:
        msgs.append(f"H determinant suspicious/degenerate: det={det}")
        return QCResult(False, msgs)

    # Invertibility check
    try:
        _ = np.linalg.inv(H)
    except Exception as e:
        return QCResult(False, [f"H not invertible: {type(e).__name__}: {e}"])

    return QCResult(True, ["H OK"])


def qc_x_lines(x_lines: List[int], width: int, expected_n: int) -> QCResult:
    msgs: List[str] = []
    if len(x_lines) != expected_n:
        msgs.append(f"x_lines count={len(x_lines)} != expected_n={expected_n}")

    for x in x_lines:
        if x < 0 or x >= width:
            msgs.append(f"x_line out of bounds: {x} (width={width})")

    ok = len(msgs) == 0
    return QCResult(ok, msgs if msgs else ["x_lines OK"])
