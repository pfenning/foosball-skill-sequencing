# src/foosball_skill_sequencing/computer_vision_3/qc.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class QCResult:
    ok: bool
    reason: Optional[str] = None


def qc_corr_peak(corr_peak: Optional[float], min_corr_peak: float) -> QCResult:
    if corr_peak is None:
        return QCResult(ok=False, reason="corr_peak_missing")
    if corr_peak < min_corr_peak:
        return QCResult(ok=False, reason=f"corr_peak_below_threshold:{corr_peak:.4f}<{min_corr_peak:.4f}")
    return QCResult(ok=True)
