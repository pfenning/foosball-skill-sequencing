import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Iterable, Tuple

import numpy as np


# ======================
#   Unwrap helper
# ======================

def unwrap_deg(prev_wrapped: float, prev_unwrapped: float, curr_wrapped: float) -> float:
    """
    Unwrap wrapped angles in degrees (assumed [0,360)) into a continuous signal.
    Uses minimal-delta step mapped to [-180, 180).
    """
    delta = curr_wrapped - prev_wrapped
    delta = (delta + 180.0) % 360.0 - 180.0
    return prev_unwrapped + delta


# ======================
#   CSV Recorder (per rod)
# ======================

class PerRodPerFrame_Recorder:
    """
    CSV-Recorder: schreibt pro Rod×Frame genau eine Zeile.
    Unterstützt flaches Schema (keine verschachtelten Dicts/Listen).

    Zusätzlich: hält Unwrap-State (persistent über Frames) für mehrere Winkelsignale.
    """

    def __init__(self, path: Union[str, Path], header: Iterable[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = list(header)

        self._f = self.path.open("a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.header)

        # Unwrap state pro Signalname:
        # key -> (prev_wrapped, prev_unwrapped)
        self._unwrap_state: Dict[str, Tuple[float, float]] = {}

        # Header nur schreiben, wenn Datei neu ist/leer
        if self.path.stat().st_size == 0:
            self._w.writeheader()

    def unwrap_angle(self, key: str, angle_wrapped_deg: float) -> float:
        """
        Stateful unwrap: keeps continuity over time for this rod (recorder instance).
        key: separates states per signal, e.g. "combined", "gray_corr", "gray_cut_corr".
        """
        a = float(angle_wrapped_deg)

        if key not in self._unwrap_state:
            self._unwrap_state[key] = (a, a)
            return a

        prev_wrapped, prev_unwrapped = self._unwrap_state[key]
        out = unwrap_deg(prev_wrapped, prev_unwrapped, a)
        self._unwrap_state[key] = (a, float(out))
        return float(out)

    def log(self, row: Dict[str, Any]) -> None:
        # fehlende Felder auffüllen, extra Felder ignorieren
        out = {k: row.get(k, None) for k in self.header}
        self._w.writerow(out)

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


CV_LOG_HEADER = [
    "run_id",
    "frame_idx",
    "timestamp_ns",
    "rod_index",

    # outputs
    "y_trans_px",
    "y_trans_mm",
    "angle_combined_deg",
    "angle_combined_unwrapped_deg",
    "angle_gray_corr_deg",
    "angle_gray_corr_unwrapped_deg",
    "angle_gray_cut_corr_deg",
    "angle_gray_cut_corr_unwrapped_deg",
    "phase_corrected_deg",

    # timing (ns)
    "t_roi_line_mean_ns",
    "t_translation_corr_ns",
    "t_gray_threshold_bits_ns",
    "t_phase_patch_dft_ns",
    "t_fusion_ns",
    "t_total_estimate_fn_ns",

    # key QC indicators (optional but useful)
    "corr_peak",
    "corr_peak_ratio",
    "corr_width",
    "bit_margin_min",
    "dft_amp",
    "did_sector_shift",
]


def _to_py(v: Any) -> Any:
    """Konvertiert numpy scalars/arrays in JSON-serialisierbare Python-Typen."""
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


# ======================
#   Translation px -> mm
# ======================

@dataclass(frozen=True)
class RodYCalibration:
    """
    Lineare Umrechnung y_px -> y_mm pro Stange.
    Du misst zwei Punkte im Bild (px) und am realen System (mm).
    """
    y_min_px: float
    y_max_px: float
    y_min_mm: float
    y_max_mm: float

    @property
    def mm_per_px(self) -> float:
        denom = (self.y_max_px - self.y_min_px)
        if abs(denom) < 1e-9:
            raise ValueError("Invalid rod calibration: y_max_px == y_min_px")
        return (self.y_max_mm - self.y_min_mm) / denom

    def px_to_mm(self, y_px: float, *, clamp: bool = True) -> float:
        """
        y_mm = y_min_mm + (y_px - y_min_px) * mm_per_px
        clamp=True: auf [min,max] mm begrenzen (physikalischer Freiraum).
        """
        y_mm = self.y_min_mm + (float(y_px) - self.y_min_px) * self.mm_per_px
        if not clamp:
            return float(y_mm)
        lo, hi = (self.y_min_mm, self.y_max_mm) if self.y_min_mm <= self.y_max_mm else (self.y_max_mm, self.y_min_mm)
        return float(np.clip(y_mm, lo, hi))


@dataclass(frozen=True)
class YMmCalibrationPerRod:
    """Mapping rod_index -> RodYCalibration"""
    rods: Dict[int, RodYCalibration]

    def get(self, rod_index: int) -> RodYCalibration:
        if rod_index not in self.rods:
            raise KeyError(f"Missing y_mm calibration for rod_index={rod_index}")
        return self.rods[rod_index]


# ======================
#   Rotation zero offset
# ======================

@dataclass(frozen=True)
class RodAngleZeroCalibration:
    """
    Nullwinkel-Offset pro Stange.
    angle_zero_deg ist der gemessene absolute Winkel (deg) im Zustand "Figuren zeigen nach unten".
    Später: angle_out = (angle_measured - angle_zero_deg) mod 360
    """
    angle_zero_deg: float

    def apply(self, angle_deg: float) -> float:
        return float(np.mod(float(angle_deg) - float(self.angle_zero_deg), 360.0))


@dataclass(frozen=True)
class AngleZeroPerRod:
    rods: Dict[int, RodAngleZeroCalibration]

    def get(self, rod_index: int) -> RodAngleZeroCalibration:
        if rod_index not in self.rods:
            raise KeyError(f"Missing angle zero calibration for rod_index={rod_index}")
        return self.rods[rod_index]


# ======================
#   CV params
# ======================

@dataclass(frozen=True)
class QcCvParams:
    # --- Translation (Korrelation)
    o_c: float = 40.0

    # --- Graycode / Rotation
    n_b: int = 3
    n_ph: int = 5
    s_m: float = 13.0

    # Offset zwischen Translationsmarker und Rotationsmarker pro Stange
    o_m_list_mid: Optional[np.ndarray] = None  # shape (n_rods,)

    # --- Phase (DFT)
    d_y_phase: int = 3
    d_x_phase: int = 20
    T_s_1: float = 16.0

    # Legacy-Phase-Korrekturen
    phase_shift: float = 3.7197203970856743
    dft_correction_amp: float = 0.3
    dft_correction_phase: float = 1.0


# ======================
#   Core CV building blocks
# ======================

def zscore(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < eps:
        return x.astype(np.float32) * 0.0
    return ((x - mu) / sd).astype(np.float32)


def find_barcode_corr(line_1d: np.ndarray, pattern_1d: np.ndarray) -> Tuple[int, float, np.ndarray]:
    line_norm = zscore(line_1d)
    pattern_norm = zscore(pattern_1d)

    corr = np.correlate(line_norm, pattern_norm, mode="valid")
    pos = int(np.argmax(corr))

    # subpixel parabola interpolation
    if 0 < pos < len(corr) - 1:
        y_left = float(corr[pos - 1])
        y_mid = float(corr[pos])
        y_right = float(corr[pos + 1])
        denom = 2.0 * (y_left - 2.0 * y_mid + y_right)
        delta = (y_left - y_right) / denom if abs(denom) > 1e-12 else 0.0
        pos_int = float(pos) + float(delta)
    else:
        pos_int = float(pos)

    return pos, pos_int, corr


def decode_graycode(gray_code: int) -> int:
    res = gray_code
    mask = gray_code
    while mask:
        mask >>= 1
        res ^= mask
    return res


def wrap_to(val: float, vmin: float, vmax: float) -> float:
    span = vmax - vmin
    if span <= 0:
        raise ValueError("Invalid wrap span")
    out = val
    while out > vmax:
        out -= span
    while out < vmin:
        out += span
    return out


def systematic_shift_correction_cos(shift: float, f: float, amp: float = 0.3, phase: float = 1.0) -> float:
    shift_mod = float(np.mod(shift, 1.0 / f))
    return shift_mod + amp * math.cos(2.0 * math.pi * f * shift_mod + phase)


def phase_of_main_frequency(
    line_1d: np.ndarray,
    f: float,
    *,
    amp: float = 0.3,
    phase: float = 1.0,
    return_cv_logging: bool = False,
) -> Union[float, Tuple[float, Dict[str, Any]]]:
    line_ac = (line_1d.astype(np.float32) - float(np.mean(line_1d))).astype(np.float32)

    N = int(line_ac.shape[0])
    if N <= 1:
        return (0.0, {"N": N, "dft_amp": 0.0, "dft_phase": 0.0, "shift_raw": 0.0, "shift_corrected": 0.0, "f": float(f)}) if return_cv_logging else 0.0

    n = np.arange(N, dtype=np.float32)
    w = 1.0 - np.abs((n - (N - 1) / 2.0) / ((N + 1) / 2.0))
    w = np.clip(w, 0.0, 1.0)

    line_w = line_ac * w
    k = np.arange(N, dtype=np.float32)

    dft_f = np.dot(line_w, np.exp(-2j * np.pi * f * k))
    dft_phase = float(np.angle(dft_f))
    dft_amp = float(np.abs(dft_f))

    shift_raw = (-dft_phase) / (2.0 * np.pi * f)
    shift_corr = systematic_shift_correction_cos(shift_raw, f, amp=amp, phase=phase)

    if not return_cv_logging:
        return float(shift_corr)

    dbg = {
        "N": N,
        "dft_amp": dft_amp,
        "dft_phase": dft_phase,
        "shift_raw": float(shift_raw),
        "shift_corrected": float(shift_corr),
        "f": float(f),
        "window_min": float(np.min(w)),
        "window_max": float(np.max(w)),
        "line_ac_rms": float(np.sqrt(np.mean(line_ac ** 2))),
        "line_w_rms": float(np.sqrt(np.mean(line_w ** 2))),
    }
    return float(shift_corr), dbg


def combine_angle_gray_phase_v4(
    gray_code: int,
    phase_shift_meas: float,
    *,
    params: QcCvParams,
    return_cv_logging: bool = False,
) -> Union[Tuple[float, float, float, float], Tuple[Tuple[float, float, float, float], Dict[str, Any]]]:
    gray_code_cut = int(gray_code >> 2)

    angle_gray_cut = decode_graycode(gray_code_cut) / (2 ** params.n_b) * 360.0
    angle_gray = decode_graycode(gray_code) / (2 ** params.n_ph) * 360.0

    phase_shift = phase_shift_meas + params.phase_shift
    phase_wrapped = wrap_to(phase_shift, -8.0, 8.0)
    phase_scaled = phase_wrapped / 8.0 * 45.0 / 2.0

    correction_term = phase_scaled + (360.0 - angle_gray_cut) - (360.0 - angle_gray)
    angle_combined = phase_scaled + (360.0 - angle_gray_cut)
    phase_corrected = phase_scaled

    did_sector_shift = False

    if correction_term > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    if (angle_combined - (360.0 - angle_gray)) > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    out = (float(angle_combined), float(phase_corrected), float(angle_gray_cut), float(angle_gray))

    if not return_cv_logging:
        return out

    dbg = {
        "gray_code": int(gray_code),
        "gray_code_cut": int(gray_code_cut),
        "angle_gray": float(angle_gray),
        "angle_gray_cut": float(angle_gray_cut),
        "phase_shift_meas": float(phase_shift_meas),
        "phase_shift": float(phase_shift),
        "phase_wrapped": float(phase_wrapped),
        "phase_scaled": float(phase_scaled),
        "phase_corrected": float(phase_corrected),
        "correction_term": float(correction_term),
        "did_sector_shift": bool(did_sector_shift),
        "delta_combined_vs_gray": float(angle_combined - (360.0 - angle_gray)),
        "delta_combined_vs_cut": float(angle_combined - (360.0 - angle_gray_cut)),
    }
    return out, dbg


# ======================
#   Main estimation
# ======================

def estimate_translation_and_rotation(
    img_gray: np.ndarray,
    *,
    x_line: int,
    line_width: int,
    ref_marker: np.ndarray,
    rod_index: int,
    params: QcCvParams,
    y_trans_hint: float = 0.0,
    y_mm_calib: Optional[YMmCalibrationPerRod] = None,
    angle_zero_calib: Optional[AngleZeroPerRod] = None,
    clamp_mm: bool = True,
    return_cv_logging: bool = False,
) -> Union[
    Tuple[float, float, float, float, float, float],
    Tuple[Tuple[float, float, float, float, float, float], Dict[str, Any]],
]:
    t0 = time.perf_counter_ns()

    def _dt(a: int, b: int) -> int:
        return int(b - a)

    if return_cv_logging:
        t_roi0 = time.perf_counter_ns()

    if img_gray.ndim != 2:
        raise ValueError("img_gray must be 2D grayscale")

    # ROI stripe
    w = int(line_width)
    x0 = max(0, int(x_line - w // 2))
    x1 = min(img_gray.shape[1], int(x_line + w // 2))
    if x1 <= x0:
        raise ValueError("Invalid ROI width")

    stripe = img_gray[:, x0:x1]
    line_mean = np.mean(stripe, axis=1).astype(np.float32)

    if return_cv_logging:
        t_roi1 = time.perf_counter_ns()

    # 1) translation via correlation
    if return_cv_logging:
        t_corr0 = time.perf_counter_ns()

    pos, pos_int, corr = find_barcode_corr(line_mean, ref_marker)
    y_trans = pos_int + float(params.o_c)

    used_y_trans_hint = False
    if y_trans_hint and abs(float(y_trans_hint)) > 1e-6:
        y_trans = float(y_trans_hint)
        used_y_trans_hint = True

    if return_cv_logging:
        t_corr1 = time.perf_counter_ns()

    # px -> mm (optional)
    y_trans_mm = None
    if y_mm_calib is not None:
        rod_cal = y_mm_calib.get(int(rod_index))
        y_trans_mm = rod_cal.px_to_mm(y_trans, clamp=clamp_mm)
    y_trans_mm_out = float(y_trans_mm) if y_trans_mm is not None else float("nan")

    # correlation QC
    corr_peak = float(corr[pos]) if corr.size > 0 else 0.0

    if corr.size >= 3:
        corr_masked = corr.copy()
        r = 2
        a = max(0, pos - r)
        b = min(corr_masked.shape[0], pos + r + 1)
        corr_masked[a:b] = -np.inf
        second_peak = float(np.max(corr_masked)) if np.isfinite(np.max(corr_masked)) else float("-inf")
        corr_peak_ratio = float(corr_peak / second_peak) if second_peak > 1e-12 else float("inf")
    else:
        second_peak = float("-inf")
        corr_peak_ratio = float("inf")

    corr_delta = float(pos_int - float(pos))

    corr_width = 0.0
    if corr.size > 0 and np.isfinite(corr_peak) and corr_peak > 0:
        half = 0.5 * corr_peak
        li = pos
        while li > 0 and corr[li] > half:
            li -= 1
        ri = pos
        while ri < corr.shape[0] - 1 and corr[ri] > half:
            ri += 1
        corr_width = float(ri - li)

    # 2) Rotation via Graycode + Phase
    if params.o_m_list_mid is None:
        raise ValueError("params.o_m_list_mid is required for rotation")
    o_m = float(params.o_m_list_mid[int(rod_index)])

    idx_min = int(round(y_trans + o_m - 3.0 * params.s_m))
    idx_max = int(round(y_trans + o_m + 3.0 * params.s_m))
    idx_min = int(np.clip(idx_min, 0, img_gray.shape[0] - 1))
    idx_max = int(np.clip(idx_max, 0, img_gray.shape[0] - 1))

    def robust_threshold(line: np.ndarray, a_: int, b_: int, w_: int = 6) -> float:
        n_ = line.shape[0]
        a0, a1 = max(0, a_ - w_), min(n_, a_ + w_ + 1)
        b0, b1 = max(0, b_ - w_), min(n_, b_ + w_ + 1)
        va = float(np.median(line[a0:a1]))
        vb = float(np.median(line[b0:b1]))
        return 0.5 * (va + vb)

    if return_cv_logging:
        t_gray0 = time.perf_counter_ns()

    thr = robust_threshold(line_mean, idx_min, idx_max, w_=6)

    def sample_bit(line: np.ndarray, idx: int, w_: int = 2) -> float:
        n_ = line.shape[0]
        i0, i1 = max(0, idx - w_), min(n_, idx + w_ + 1)
        return float(np.mean(line[i0:i1]))

    gray_code = 0
    bits: List[int] = []
    idx_bits: List[int] = []
    bit_samples: List[float] = []
    bit_margins: List[float] = []

    for i in range(1, params.n_ph + 1):
        idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
        idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
        v = sample_bit(line_mean, idx, w_=2)
        b = 1 if (v < thr) else 0
        gray_code = (gray_code << 1) | b

        bits.append(b)
        idx_bits.append(idx)
        bit_samples.append(float(v))
        bit_margins.append(float(abs(v - thr)))

    if return_cv_logging:
        t_gray1 = time.perf_counter_ns()

    bit_margin_min = float(np.min(bit_margins)) if len(bit_margins) else 0.0
    bit_margin_mean = float(np.mean(bit_margins)) if len(bit_margins) else 0.0

    # phase patch extraction
    if return_cv_logging:
        t_phase0 = time.perf_counter_ns()

    y0 = int(round(y_trans + o_m + params.n_ph * params.s_m - 3.0 * params.s_m))
    y_a = int(np.clip(y0 - params.d_y_phase, 0, img_gray.shape[0] - 1))
    y_b = int(np.clip(y0 + params.d_y_phase, 0, img_gray.shape[0]))
    x_a = int(np.clip(x_line - params.d_x_phase, 0, img_gray.shape[1] - 1))
    x_b = int(np.clip(x_line + params.d_x_phase, 0, img_gray.shape[1]))

    patch = img_gray[y_a:y_b, x_a:x_b]
    dft_dbg: Dict[str, Any] = {}
    if patch.size == 0:
        phase_shift_meas = 0.0
        dft_dbg = {"patch_empty": True, "dft_amp": 0.0, "dft_phase": 0.0, "shift_raw": 0.0, "shift_corrected": 0.0}
    else:
        patch_mean = np.mean(patch, axis=0).astype(np.float32)
        phase_shift_meas, dft_dbg = phase_of_main_frequency(
            patch_mean,
            1.0 / float(params.T_s_1),
            amp=float(params.dft_correction_amp),
            phase=float(params.dft_correction_phase),
            return_cv_logging=True,
        )

    if return_cv_logging:
        t_phase1 = time.perf_counter_ns()

    # fusion
    if return_cv_logging:
        t_fuse0 = time.perf_counter_ns()

    (angle_combined, phase_corrected, angle_gray_cut, angle_gray), fuse_dbg = combine_angle_gray_phase_v4(
        gray_code, float(phase_shift_meas), params=params, return_cv_logging=True
    )

    angle_gray_corr = 360.0 - angle_gray
    angle_gray_cut_corr = 360.0 - angle_gray_cut

    # --- Nullwinkel-Kalibrierung (optional) ---
    if angle_zero_calib is not None:
        a0 = angle_zero_calib.get(int(rod_index))
        angle_combined = a0.apply(float(angle_combined))
        angle_gray_corr = a0.apply(float(angle_gray_corr))
        angle_gray_cut_corr = a0.apply(float(angle_gray_cut_corr))

    if return_cv_logging:
        t_fuse1 = time.perf_counter_ns()

    outputs = (
        float(pos_int),
        float(angle_combined),
        float(angle_gray_corr),
        float(angle_gray_cut_corr),
        float(phase_corrected),
        float(y_trans_mm_out),
    )

    if not return_cv_logging:
        return outputs

    t1 = time.perf_counter_ns()
    cv_logging: Dict[str, Any] = {
        "rod_index": int(rod_index),

        "x_line": int(x_line),
        "line_width": int(line_width),
        "x0": int(x0),
        "x1": int(x1),

        "pos": int(pos),
        "pos_int": float(pos_int),
        "y_trans": float(y_trans),
        "y_trans_mm": float(y_trans_mm) if y_trans_mm is not None else None,
        "clamp_mm": bool(clamp_mm),
        "o_c": float(params.o_c),
        "used_y_trans_hint": bool(used_y_trans_hint),
        "y_trans_hint": float(y_trans_hint),

        "corr_peak": float(corr_peak),
        "corr_second_peak": float(second_peak) if np.isfinite(second_peak) else None,
        "corr_peak_ratio": float(corr_peak_ratio) if np.isfinite(corr_peak_ratio) else None,
        "corr_delta": float(corr_delta),
        "corr_width": float(corr_width),
        "corr_len": int(corr.shape[0]),

        "o_m": float(o_m),
        "idx_min": int(idx_min),
        "idx_max": int(idx_max),
        "idx_bits": idx_bits,

        "thr": float(thr),
        "gray_code": int(gray_code),
        "bits": bits,
        "bit_samples": bit_samples,
        "bit_margins": bit_margins,
        "bit_margin_min": float(bit_margin_min),
        "bit_margin_mean": float(bit_margin_mean),

        "y_a": int(y_a),
        "y_b": int(y_b),
        "x_a": int(x_a),
        "x_b": int(x_b),

        "dft": {k: _to_py(v) for k, v in dft_dbg.items()},
        "fusion": {k: _to_py(v) for k, v in fuse_dbg.items()},

        "angle_combined_deg": float(angle_combined),
        "angle_gray_corr_deg": float(angle_gray_corr),
        "angle_gray_cut_corr_deg": float(angle_gray_cut_corr),
        "phase_corrected_deg": float(phase_corrected),

        "params": {
            "o_c": float(params.o_c),
            "n_b": int(params.n_b),
            "n_ph": int(params.n_ph),
            "s_m": float(params.s_m),
            "o_m_list_mid": _to_py(params.o_m_list_mid) if params.o_m_list_mid is not None else None,
            "d_y_phase": int(params.d_y_phase),
            "d_x_phase": int(params.d_x_phase),
            "T_s_1": float(params.T_s_1),
            "phase_shift": float(params.phase_shift),
            "dft_correction_amp": float(params.dft_correction_amp),
            "dft_correction_phase": float(params.dft_correction_phase),
        },
        "timing_ns": {
            "roi_line_mean": _dt(t_roi0, t_roi1),
            "translation_corr": _dt(t_corr0, t_corr1),
            "gray_threshold_bits": _dt(t_gray0, t_gray1),
            "phase_patch_dft": _dt(t_phase0, t_phase1),
            "fusion": _dt(t_fuse0, t_fuse1),
            "total_estimate_fn": _dt(t0, t1),
        },
    }

    return outputs, cv_logging


# ======================
#   Estimate + log
# ======================

def estimate_and_log(
    recorder: PerRodPerFrame_Recorder,
    *,
    run_id: str,
    frame_idx: int,
    timestamp_ns: Optional[int],
    img_gray: np.ndarray,
    x_line: int,
    line_width: int,
    ref_marker: np.ndarray,
    rod_index: int,
    params: QcCvParams,
    y_trans_hint: float = 0.0,
    y_mm_calib: Optional[YMmCalibrationPerRod] = None,
    angle_zero_calib: Optional[AngleZeroPerRod] = None,
) -> Tuple[float, float, float, float, float, float]:
    """
    Ruft estimate_translation_and_rotation(return_cv_logging=True) auf und loggt eine CSV-Zeile.
    Unwrapping passiert hier, weil:
      - hier pro Rod ein persistenter Recorder existiert
      - outputs bereits Nullwinkel-korrigiert sind
    """
    outputs, dbg = estimate_translation_and_rotation(
        img_gray,
        x_line=x_line,
        line_width=line_width,
        ref_marker=ref_marker,
        rod_index=rod_index,
        params=params,
        y_trans_hint=y_trans_hint,
        y_mm_calib=y_mm_calib,
        angle_zero_calib=angle_zero_calib,
        clamp_mm=True,
        return_cv_logging=True,
    )

    # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
    pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs

    # --- UNWRAP (per rod recorder) ---
    angle_combined_unwrapped = recorder.unwrap_angle("combined", float(angle_combined))
    angle_gray_corr_unwrapped = recorder.unwrap_angle("gray_corr", float(angle_gray_corr))
    angle_gray_cut_corr_unwrapped = recorder.unwrap_angle("gray_cut_corr", float(angle_gray_cut_corr))

    timing = dbg.get("timing_ns", {})
    dft = dbg.get("dft", {})
    fusion = dbg.get("fusion", {})

    row = {
        "run_id": run_id,
        "frame_idx": int(frame_idx),
        "timestamp_ns": int(timestamp_ns) if timestamp_ns is not None else None,
        "rod_index": int(rod_index),

        "y_trans_px": float(dbg["y_trans"]),
        "y_trans_mm": float(dbg["y_trans_mm"]) if dbg.get("y_trans_mm") is not None else float("nan"),

        "angle_combined_deg": float(angle_combined),
        "angle_combined_unwrapped_deg": float(angle_combined_unwrapped),

        "angle_gray_corr_deg": float(angle_gray_corr),
        "angle_gray_corr_unwrapped_deg": float(angle_gray_corr_unwrapped),

        "angle_gray_cut_corr_deg": float(angle_gray_cut_corr),
        "angle_gray_cut_corr_unwrapped_deg": float(angle_gray_cut_corr_unwrapped),

        "phase_corrected_deg": float(phase_corrected),

        "t_roi_line_mean_ns": int(timing.get("roi_line_mean", 0)),
        "t_translation_corr_ns": int(timing.get("translation_corr", 0)),
        "t_gray_threshold_bits_ns": int(timing.get("gray_threshold_bits", 0)),
        "t_phase_patch_dft_ns": int(timing.get("phase_patch_dft", 0)),
        "t_fusion_ns": int(timing.get("fusion", 0)),
        "t_total_estimate_fn_ns": int(timing.get("total_estimate_fn", 0)),

        "corr_peak": dbg.get("corr_peak", None),
        "corr_peak_ratio": dbg.get("corr_peak_ratio", None),
        "corr_width": dbg.get("corr_width", None),
        "bit_margin_min": dbg.get("bit_margin_min", None),
        "dft_amp": dft.get("dft_amp", None),
        "did_sector_shift": fusion.get("did_sector_shift", None),
    }

    recorder.log(row)
    return outputs



# import math
# import csv
# import time
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Optional, Dict, Any, List, Union, Iterable, Tuple
#
# import numpy as np
#
#
# # ----------------------
# #   Documentation
# # ----------------------
#
# class PerRodPerFrame_Recorder:
#     """
#     CSV-Recorder: schreibt pro Rod×Frame genau eine Zeile.
#     Unterstützt flaches Schema (keine verschachtelten Dicts/Listen).
#     """
#
#     def __init__(self, path: Union[str, Path], header: Iterable[str]):
#         self.path = Path(path)
#         self.path.parent.mkdir(parents=True, exist_ok=True)
#         self.header = list(header)
#         self._f = self.path.open("a", newline="", encoding="utf-8")
#         self._w = csv.DictWriter(self._f, fieldnames=self.header)
#         # --- unwrap state (per rod recorder instance) ---
#         self._prev_angle_wrapped: float | None = None
#         self._prev_angle_unwrapped: float | None = None
#
#         # Header nur schreiben, wenn Datei neu ist/leer
#         if self.path.stat().st_size == 0:
#             self._w.writeheader()
#
#     def unwrap_angle(self, angle_wrapped_deg: float) -> float:
#         """
#         Stateful unwrap: keeps continuity over time for this rod.
#         """
#         if self._prev_angle_wrapped is None or self._prev_angle_unwrapped is None:
#             self._prev_angle_wrapped = float(angle_wrapped_deg)
#             self._prev_angle_unwrapped = float(angle_wrapped_deg)
#             return float(angle_wrapped_deg)
#
#         angle_unwrapped = unwrap_deg(
#             self._prev_angle_wrapped,
#             self._prev_angle_unwrapped,
#             float(angle_wrapped_deg),
#         )
#         self._prev_angle_wrapped = float(angle_wrapped_deg)
#         self._prev_angle_unwrapped = float(angle_unwrapped)
#         return float(angle_unwrapped)
#
#     def log(self, row: Dict[str, Any]) -> None:
#         # fehlende Felder auffüllen, extra Felder ignorieren
#         out = {k: row.get(k, None) for k in self.header}
#         self._w.writerow(out)
#
#     def close(self) -> None:
#         try:
#             self._f.close()
#         except Exception:
#             pass
#
#     def __enter__(self):
#         return self
#
#     def __exit__(self, exc_type, exc, tb):
#         self.close()
#
#
# CV_LOG_HEADER = [
#     "run_id",
#     "frame_idx",
#     "timestamp_ns",
#     "rod_index",
#
#     # outputs
#     "y_trans_px",
#     "y_trans_mm",
#     "angle_combined_deg",
#     "angle_combined_unwrapped_deg",
#     "angle_gray_corr_deg",
#     "angle_gray_cut_corr_deg",
#     "angle_gray_corr_unwrapped_deg",
#     "angle_gray_cut_corr_unwrapped_deg",
#     "phase_corrected_deg",
#
#     # timing (ns)
#     "t_roi_line_mean_ns",
#     "t_translation_corr_ns",
#     "t_gray_threshold_bits_ns",
#     "t_phase_patch_dft_ns",
#     "t_fusion_ns",
#     "t_total_estimate_fn_ns",
#
#     # key QC indicators (optional but useful)
#     "corr_peak",
#     "corr_peak_ratio",
#     "corr_width",
#     "bit_margin_min",
#     "dft_amp",
#     "did_sector_shift",
# ]
#
#
# def _to_py(v: Any) -> Any:
#     """
#     Konvertiert numpy scalars/arrays in JSON-serialisierbare Python-Typen.
#     """
#     if isinstance(v, (np.floating,)):
#         return float(v)
#     if isinstance(v, (np.integer,)):
#         return int(v)
#     if isinstance(v, np.ndarray):
#         return v.tolist()
#     return v
#
#
# # ----------------------
# #   Transformation pixel->mm
# # ----------------------
#
# @dataclass(frozen=True)
# class RodYCalibration:
#     """
#     Lineare Umrechnung y_px -> y_mm pro Stange.
#     Du misst zwei Punkte im Bild (px) und am realen System (mm).
#     """
#     y_min_px: float
#     y_max_px: float
#     y_min_mm: float
#     y_max_mm: float
#
#     @property
#     def mm_per_px(self) -> float:  # entspricht k
#         denom = (self.y_max_px - self.y_min_px)
#         if abs(denom) < 1e-9:
#             raise ValueError("Invalid rod calibration: y_max_px == y_min_px")
#         return (self.y_max_mm - self.y_min_mm) / denom
#
#     #
#     # """ Leonis Umrechnung """
#     # @property
#     # def half_range(self) -> float:  # entspricht o
#     #     return (self.y_max_px + self.y_min_px) / 2.0
#     #
#     # def px_to_mm(self, y_px: float, *, clamp: bool = True) -> float:
#     #     """
#     #     y_mm = (y_px - o) * k
#     #
#     #     y_mm = y_min_mm + (y_px - y_min_px) * mm_per_px
#     #     clamp=True: auf [min,max] mm begrenzen (physikalischer Freiraum).
#     #     """
#     #     y_mm = (y_px - self.half_range) * self.mm_per_px
#     #     if not clamp:
#     #         return float(y_mm)
#     #     lo, hi = (self.y_min_mm, self.y_max_mm) if self.y_min_mm <= self.y_max_mm else (self.y_max_mm, self.y_min_mm)
#     #     return float(np.clip(y_mm, lo, hi))
#
#     def px_to_mm(self, y_px: float, *, clamp: bool = True) -> float:
#         """
#         y_mm = y_min_mm + (y_px - y_min_px) * mm_per_px
#         clamp=True: auf [min,max] mm begrenzen (physikalischer Freiraum).
#         """
#         y_mm = self.y_min_mm + (float(y_px) - self.y_min_px) * self.mm_per_px
#         if not clamp:
#             return float(y_mm)
#         lo, hi = (self.y_min_mm, self.y_max_mm) if self.y_min_mm <= self.y_max_mm else (self.y_max_mm, self.y_min_mm)
#         return float(np.clip(y_mm, lo, hi))
#
#
# @dataclass(frozen=True)
# class YMmCalibrationPerRod:
#     """
#     Mapping rod_index -> RodYCalibration
#     """
#     rods: Dict[int, RodYCalibration]
#
#     def get(self, rod_index: int) -> RodYCalibration:
#         if rod_index not in self.rods:
#             raise KeyError(f"Missing y_mm calibration for rod_index={rod_index}")
#         return self.rods[rod_index]
#
#
# # ----------------------
# #   Rotation Nullstellung
# # ----------------------
#
#
# @dataclass(frozen=True)
# class RodAngleZeroCalibration:
#     """Nullwinkel-Offset pro Stange.
#
#     angle_zero_deg ist der gemessene absolute Winkel (deg) im Zustand "Figuren zeigen nach unten".
#     Später wird angle_out = (angle_measured - angle_zero_deg) mod 360 berechnet.
#     """
#
#     angle_zero_deg: float
#
#     def apply(self, angle_deg: float) -> float:
#         return float(np.mod(float(angle_deg) - float(self.angle_zero_deg), 360.0))
#
#
# @dataclass(frozen=True)
# class AngleZeroPerRod:
#     rods: Dict[int, RodAngleZeroCalibration]
#
#     def get(self, rod_index: int) -> RodAngleZeroCalibration:
#         if rod_index not in self.rods:
#             raise KeyError(f"Missing angle zero calibration for rod_index={rod_index}")
#         return self.rods[rod_index]
#
#
# # ----------------------
# #   CV
# # ----------------------
#
# @dataclass(frozen=True)  # frozen=immutable, fixes parameters --> read-only!
# class QcCvParams:
#     """
#     übergibt die Parameter, die für die spätere CV gebraucht werden.
#     Waren vorher von Leoni als globale Variablen vorm Code gehängt
#     CV-Parameter for:
#         - Rod-Rotation
#         - Rod-Translation
#         - Ball-Position
#
#     ACHTUNG: HIER SIND ~KEINE~ LEGACY VORGABEN ENTHALTEN!!
#         Dh. ref_marker und o_m_list_mid werden in cv_config.yaml vorgegeben, diese wurden aber durch legacy vorher bestimmt!
#     """
#
#     # DAS SIND ALLES DIE DEFAULT WERTE
#     # --- Translation (Korrelation)
#     o_c: float = 40.0  # Offset correlation: y_trans = corr_pos + o_c  # shifts correlation-peak position to desired spot = half height of translation markers (middle of marker) (Offset Korrelationsmessug)
#
#     # --- Graycode / Rotation
#     n_b: int = 3  # 3 bits: scale for gray_code_cu --> decode(gray_code_cut)/(2^n_b)*360
#     n_ph: int = 5  # number of bits read for phase/graycode
#     s_m: float = 13.0  # bit height in px in image (sampling distance along y) # Leoni: "s_m_all"
#
#     # Offset zwischen Translationsmarker und Rotationsmarker pro Stange
#     o_m_list_mid: Optional[
#         np.ndarray] = None  # per rod offset between translational & rotational marker  # TODO: shape (n_rods,)
#
#     # --- Phase (DFT)
#     d_y_phase: int = 3  # path-size around the phase pattern (y-half-height)
#     d_x_phase: int = 20  # --"-- (x-half-width)
#     T_s_1: float = 16.0  # period length of the pattern used in px: frequency f = 1 / T_s_1 = 0.625
#
#     # Legacy-Phase-Korrekturen
#     phase_shift: float = 3.7197203970856743  # global additive offset (calibration constant)
#     # parameters for systematic DFT error correction term:
#     dft_correction_amp: float = 0.3
#     dft_correction_phase: float = 1.0
#
#
# def zscore(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
#     """
#     z-score normalization
#         mean 0
#         standard 1
#     :param x:  line or barcode to be normalized
#     :param eps:  edge case: if std~0: retun 0
#     :return:
#     """
#     mu = float(np.mean(x))
#     sd = float(np.std(x))
#     if sd < eps:
#         return x.astype(np.float32) * 0.0  # prevents NaNs, also stabilizes correlation
#     return ((x - mu) / sd).astype(np.float32)
#
#
# def find_barcode_corr(line_1d: np.ndarray, pattern_1d: np.ndarray) -> Tuple[int, float, np.ndarray]:
#     """
#     Findet die Position des Translationsmarkers via Kreuzkorrelation.
#     :param line_1d:
#     :param pattern_1d:
#     :return:
#         pos : int  - integer Peak-Position
#         pos_int : float  - subpixel interpolated peak position (Parabelapprox.)
#         corr : np.ndarray  - Korrelationssequenz
#     """
#     # z-score normalization for line and pattern
#     line_norm = zscore(line_1d)
#     pattern_norm = zscore(pattern_1d)
#
#     corr = np.correlate(line_norm, pattern_norm, mode="valid")
#     pos = int(np.argmax(corr))  # Leoni: np.argmax(corr)
#     # max_corr = corr[pos]  # TODO: wird bei Leoni geplotted, hier aber nicht?
#
#     #
#     """
#     subpixel-interpolation via parabola around the peak
#         delta = (y_left - y_right) / (2*(y_left - 2*y_mid + y_right))
#         pos_int = pos + delta
#     """
#     if 0 < pos < len(corr) - 1:
#         y_left = float(corr[pos - 1])
#         y_mid = float(corr[pos])
#         y_right = float(corr[pos + 1])
#         denom = 2.0 * (y_left - 2.0 * y_mid + y_right)  # denom = denominator (Nenner)
#         # interpolation only occurs if the peak is not located at the edge  -> numeric guard
#         delta = (y_left - y_right) / denom if abs(denom) > 1e-12 else 0.0
#         pos_int = float(pos) + float(delta)
#     else:
#         pos_int = float(pos)
#
#     # TODO: Hier hat Leoni plotting der Pixelreihe, Korrelation
#
#     return pos, pos_int, corr
#
#
# def decode_graycode(gray_code: int) -> int:
#     """
#     standard convertion of gray code to binary (XOR-shift)
#     :param gray_code:
#     :return:
#     """
#     """Graycode -> Binär (Wikipedia-Algorithmus; wie Legacy)."""
#     res = gray_code
#     mask = gray_code
#     while mask:
#         mask >>= 1
#         res ^= mask
#     return res
#
#
# def wrap_to(val: float, vmin: float, vmax: float) -> float:
#     """
#     Iterative wrapping into an interval. Advantages:
#         - no recursion overhead,
#         - no recursion depth risks
#     :param val:  value to wrap
#     :param vmin:  lower bound of interval
#     :param vmax:   upper bound of interval
#     :return:
#     """
#     span = vmax - vmin
#     if span <= 0:
#         raise ValueError("Invalid wrap span")
#     out = val
#     while out > vmax:
#         out -= span
#     while out < vmin:
#         out += span
#     return out
#
#
# def unwrap_deg(prev_wrapped: float, prev_unwrapped: float, curr_wrapped: float) -> float:
#     """
#     Unwrap wrapped angles in degrees (typically [0,360)) into a continuous signal.
#     Uses minimal-delta step in [-180, 180).
#     """
#     delta = curr_wrapped - prev_wrapped
#     delta = (delta + 180.0) % 360.0 - 180.0
#     return prev_unwrapped + delta
#
#
#
# # ==== DFT phase ==== (Discrete Fourier Transformation)
# # TODO:
# # Ein f entfernt aus return!! (Leoni hat f^2) !!!
# def systematic_shift_correction_cos(shift: float, f: float, amp: float = 0.3, phase: float = 1.0) -> float:
#     """
#     Correction term for systematic DFT error
#     :param shift:
#     :param f:
#     :param amp:
#     :param phase:
#     :return:
#     """
#     """Legacy-Korrekturterm für systematischen DFT-Fehler."""
#     shift_mod = float(np.mod(shift, 1.0 / f))
#     # return shift_mod + 0.3 * math.cos(2 * np.pi * f * shift_mod * f + phase)  # LEONIs Code!!
#     return shift_mod + amp * math.cos(
#         2.0 * math.pi * f * shift_mod + phase)  # TODO (verringert Phase um ~1-2 grad und reduziert Schwingungsamplitude)
#
#
# def phase_of_main_frequency(
#         line_1d: np.ndarray,
#         f: float,
#         *,
#         amp: float = 0.3,
#         phase: float = 1.0,
#         return_cv_logging: bool = False,
# ) -> Union[float, Tuple[float, Dict[str, Any]]]:  # -> float:
#     """
#     Determines the phase of a known frequency from a 1D signal (intensity profile) and converts it into a shift estimate (pixel shift) [Phasenverschiebung].
#     If k from FFT:
#         f = k/N
#     :param line_1d:
#     :param f:
#     :param amp:
#     :param phase:
#     :param return_cv_logging:
#     :return:
#     """
#     line_ac = (line_1d.astype(np.float32) - float(np.mean(line_1d))).astype(
#         np.float32)  # equal proportions removed; type: float32
#
#     # recreate triang window (scipy.signal.triang) in numpy
#     N = int(line_ac.shape[0])  # = len(line_ac)
#     if N <= 1:
#         return 0.0
#     n = np.arange(N, dtype=np.float32)  # only used for calculating w (window)
#     # window = triang(len(line_ac))  # LEONI
#     w = 1.0 - np.abs((n - (N - 1) / 2.0) / ((N + 1) / 2.0))
#     w = np.clip(w, 0.0, 1.0)
#
#     line_w = line_ac * w
#     k = np.arange(N, dtype=np.float32)  # k = np.arange(len(line_ac))
#
#     # calculation of a "DFT at f" using the scalar product
#     dft_f = np.dot(line_w, np.exp(-2j * np.pi * f * k))
#     dft_phase = float(np.angle(dft_f))
#     dft_amp = float(np.abs(dft_f))
#
#     shift_raw = (-dft_phase) / (2.0 * np.pi * f)
#     shift_corr = systematic_shift_correction_cos(shift_raw, f, amp=amp, phase=phase)
#
#     if not return_cv_logging:
#         return shift_corr
#
#     dbg = {
#         "N": N,
#         "dft_amp": dft_amp,
#         "dft_phase": dft_phase,
#         "shift_raw": float(shift_raw),
#         "shift_corrected": float(shift_corr),
#         "f": float(f),
#         "window_min": float(np.min(w)),
#         "window_max": float(np.max(w)),
#         "line_ac_rms": float(np.sqrt(np.mean(line_ac ** 2))),
#         "line_w_rms": float(np.sqrt(np.mean(line_w ** 2))),
#     }
#     return float(shift_corr), dbg
#
#
# # ==== Graycode + phase fusion ====
#
# def combine_angle_gray_phase_v4(
#         gray_code: int,
#         phase_shift_meas: float,
#         *,
#         params: QcCvParams,
#         return_cv_logging: bool = False,
# ) -> Union[Tuple[float, float, float, float], Tuple[Tuple[float, float, float, float], Dict[str, Any]]]:
#     """
#     Combines the results of the Gray code with the result of the phase shift (DFT).
#         Graycode provides the unambiguous absolute position,
#         phase provides the high-resolution local information.
#     :param gray_code:  5 Bits
#     :param phase_shift_meas:  from DFT (see above)
#     :param params:
#     :param return_cv_logging:
#     :return:
#     """
#     gray_code_cut = int(gray_code >> 2)  # 3 bit graycode
#
#     angle_gray_cut = decode_graycode(gray_code_cut) / (2 ** params.n_b) * 360.0
#     angle_gray = decode_graycode(gray_code) / (2 ** params.n_ph) * 360.0
#
#     phase_shift = phase_shift_meas + params.phase_shift
#     phase_wrapped = wrap_to(phase_shift, -8.0, 8.0)
#     phase_scaled = phase_wrapped / 8.0 * 45.0 / 2.0
#
#     correction_term = phase_scaled + (360.0 - angle_gray_cut) - (360.0 - angle_gray)
#     angle_combined = phase_scaled + (360.0 - angle_gray_cut)
#     phase_corrected = phase_scaled
#
#     did_sector_shift = False
#
#     if correction_term > 5.0:
#         angle_combined -= 45.0
#         phase_corrected -= 45.0
#         did_sector_shift = True
#
#     if (angle_combined - (360.0 - angle_gray)) > 5.0:
#         angle_combined -= 45.0
#         phase_corrected -= 45.0
#         did_sector_shift = True
#
#     # return angle_combined,            phase_corrected,        angle_gray_cut,         angle_gray
#     out = (float(angle_combined), float(phase_corrected), float(angle_gray_cut), float(angle_gray))
#
#     if not return_cv_logging:
#         return out
#
#     dbg = {
#         "gray_code": int(gray_code),
#         "gray_code_cut": int(gray_code_cut),
#         "angle_gray": float(angle_gray),
#         "angle_gray_cut": float(angle_gray_cut),
#         "phase_shift_meas": float(phase_shift_meas),
#         "phase_shift": float(phase_shift),
#         "phase_wrapped": float(phase_wrapped),
#         "phase_scaled": float(phase_scaled),
#         "phase_corrected": float(phase_corrected),
#         "correction_term": float(correction_term),
#         "did_sector_shift": bool(did_sector_shift),
#         "delta_combined_vs_gray": float(angle_combined - (360.0 - angle_gray)),
#         "delta_combined_vs_cut": float(angle_combined - (360.0 - angle_gray_cut)),
#     }
#     return out, dbg
#
#     # relevant zu wissen ist vllt, dass diese Kombination auch zu Sprüngen führen kann! Die Logik hier versucht, den Graycode (coarse) und die Phase (fine) konsistent auf denselben 45°-Sektor zu zwingen.
#     # Typische FehlerbildeR
#     #   - Graycode kippt    -> angle_gray springt um 45/90°     -> logik versucht das zu reparieren
#     #   - kombi springt auf 45° Sektor      -> man siht -45°-Korrektur
#
#
# # ==== main function ====
# # cv_rot_trans-logic with CV_stange included!
# def estimate_translation_and_rotation(
#         img_gray: np.ndarray,
#         *,
#         x_line: int,
#         line_width: int,
#         ref_marker: np.ndarray,
#         rod_index: int,
#         params: QcCvParams,
#         y_trans_hint: float = 0.0,
#         y_mm_calib: Optional[YMmCalibrationPerRod] = None,
#         angle_zero_calib: Optional[AngleZeroPerRod] = None,
#         clamp_mm: bool = True,
#         return_cv_logging: bool = False,
# ) -> Union[
#     Tuple[float, float, float, float, float, float],
#     Tuple[Tuple[float, float, float, float, float, float], Dict[str, Any]],
# ]:
#     """
#     Estimates translation & rotation for a bar in a frame
#     :param img_gray:  image to be analyzed as a numpy array
#     :param x_line:
#     :param line_width:
#     :param ref_marker:
#     :param rod_index:
#     :param params:
#     :param y_trans_hint:  # sollte nur übergeben werden, wenn corr_on=False!
#     :param y_mm_calib:
#     :param angle_zero_calib:
#     :param clamp_mm:
#     :param return_cv_logging:
#     :return:
#         corr_pos_int : float
#             subpixel Korrelationspeak (Translation)
#         angle_combined_deg : float
#             kombinierter Winkel (Graycode + Phase), optional um Nullwinkel kalibriert
#         angle_gray_deg : float
#             korrigierter Graycode-Winkel (360 - angle_gray)
#         angle_gray_cut_deg : float
#             korrigierter gray_cut-Winkel (360 - angle_gray_cut)
#         phase_corrected : float
#             skaliertes Phase-Measure (mit Legacy-Wrapping)
#         y_trans_mm: float
#             Translation in mm
#     """
#     t0 = time.perf_counter_ns()
#
#     def _dt(a: int, b: int) -> int:
#         return int(b - a)
#
#     if return_cv_logging:
#         t_roi0 = time.perf_counter_ns()
#
#     if img_gray.ndim != 2:
#         raise ValueError("img_gray must be 2D grayscale")
#
#     # !! CV_stange-Logik !!
#     # legacy:   line = img[:, x_line - line_width // 2: x_line + line_width // 2]
#     w = int(line_width)
#     x0 = max(0, int(x_line - w // 2))
#     x1 = min(img_gray.shape[1], int(x_line + w // 2))
#     if x1 <= x0:
#         raise ValueError("Invalid ROI width")
#
#     # 0) ROI / line profile
#     # if x_line isn't exactly the center of the pole or line_width is poorly chosen, the signal becomes diluted
#     stripe = img_gray[:, x0:x1]  # vertical "strip-ROI" around x_line
#     line_mean = np.mean(stripe, axis=1).astype(np.float32)  # 1D signal along y (average horizontally)
#
#     if return_cv_logging:
#         t_roi1 = time.perf_counter_ns()
#
#     # hier wird dann cv_rot_trans ausgeführt
#
#     # 1) translation via correlation
#     if return_cv_logging:
#         t_corr0 = time.perf_counter_ns()
#     # y_trans_hint overwrites the entire measurement if != 0 --> for Debug or translation via different method to be used
#     pos, pos_int, corr = find_barcode_corr(line_mean, ref_marker)  # pos, pos_int, corr
#     y_trans = pos_int + float(params.o_c)
#     used_y_trans_hint = False
#     if y_trans_hint and abs(float(y_trans_hint)) > 1e-6:
#         y_trans = float(y_trans_hint)
#         used_y_trans_hint = True
#
#     if return_cv_logging:
#         t_corr1 = time.perf_counter_ns()  # find_barcode UND Berechnung von trans, OHNE Umrechnungen & Features
#
#     # recalculation of translation into mm: px -> mm (optional, pro rod)
#     y_trans_mm = None
#     if y_mm_calib is not None:
#         rod_cal = y_mm_calib.get(int(rod_index))
#         y_trans_mm = rod_cal.px_to_mm(y_trans, clamp=clamp_mm)
#     y_trans_mm_out = float(y_trans_mm) if y_trans_mm is not None else float("nan")
#
#     # FEHLT:
#     #     if use_corr_on:
#     #         if corr_interpolation_on:
#     #             y_trans = translation_corr_interpoliert + o_c
#     #     !!  else:
#     #             y_trans = translation_corr + o_c
#
#     # ===========
#     # correlation QC features
#     corr_peak = float(corr[pos]) if corr.size > 0 else 0.0
#     # second peak: mask a neighborhood around pos and take argmax
#     if corr.size >= 3:
#         corr_masked = corr.copy()
#         r = 2  # small exclusion radius
#         a = max(0, pos - r)
#         b = min(corr_masked.shape[0], pos + r + 1)
#         corr_masked[a:b] = -np.inf
#         second_peak = float(np.max(corr_masked)) if np.isfinite(np.max(corr_masked)) else float("-inf")
#         corr_peak_ratio = float(corr_peak / second_peak) if second_peak > 1e-12 else float("inf")
#     else:
#         second_peak = float("-inf")
#         corr_peak_ratio = float("inf")
#
#     corr_delta = float(pos_int - float(pos))
#
#     # crude peak width at half max
#     corr_width = 0.0
#     if corr.size > 0 and np.isfinite(corr_peak) and corr_peak > 0:
#         half = 0.5 * corr_peak
#         # search left
#         li = pos
#         while li > 0 and corr[li] > half:
#             li -= 1
#         ri = pos
#         while ri < corr.shape[0] - 1 and corr[ri] > half:
#             ri += 1
#         corr_width = float(ri - li)
#
#     # ================
#
#     # 2) Rotation via Graycode + Phase
#     if params.o_m_list_mid is None:
#         raise ValueError("params.o_m_list_mid is required for rotation")
#     o_m = float(params.o_m_list_mid[int(rod_index)])
#
#     # two reference points for threshold
#     idx_min = int(round(y_trans + o_m - 3.0 * params.s_m))
#     idx_max = int(round(y_trans + o_m + 3.0 * params.s_m))
#     idx_min = int(np.clip(idx_min, 0, img_gray.shape[0] - 1))
#     idx_max = int(np.clip(idx_max, 0, img_gray.shape[0] - 1))
#
#     # val_min = float(line_mean[idx_min])
#     # val_max = float(line_mean[idx_max])
#     # thr = 0.5 * (val_min + val_max)
#     def robust_threshold(line: np.ndarray, a: int, b: int, w: int = 5) -> float:
#         """
#         Uses the median in windows around idx_min and idx_max.
#         Threshold = mean of both these medians.
#         Legacy:
#             val_min = line[idx_min]
#             val_max = line[idx_max]
#         Reasoning of change:
#             If translation is slightly off or the signal has noise/lighting, median-based thresholding is significantly more stable than line[idx_min], line[idx_max]
#         :param line:  line to be looked at
#         :param a:  idx_min
#         :param b:  idx_max
#         :param w:
#         :return:
#         """
#         n = line.shape[0]
#         a0, a1 = max(0, a - w), min(n, a + w + 1)
#         b0, b1 = max(0, b - w), min(n, b + w + 1)
#         va = float(np.median(line[a0:a1]))
#         vb = float(np.median(line[b0:b1]))
#         return 0.5 * (va + vb)
#
#     # LEONI Legacy:
#     # val_min = line[idx_min]
#     # val_max = line[idx_max]
#     if return_cv_logging:
#         t_gray0 = time.perf_counter_ns()
#
#     thr = robust_threshold(line_mean, idx_min, idx_max, w=6)  # TODO: warum 6??
#
#     def sample_bit(line: np.ndarray, idx: int, w: int = 2) -> float:
#         n = line.shape[0]
#         i0, i1 = max(0, idx - w), min(n, idx + w + 1)
#         return float(np.mean(line[i0:i1]))
#
#     # TODO: Hier kommt eig if show_messpunkte_img_on
#     # if show_messpunkte_img_on:
#     #     cv2.circle(img_plot_messpunkte_gray, (x_line, int(round(y_trans))), 2, (255, 255, 255), 3)
#     #     cv2.circle(img_plot_messpunkte_gray, (x_line, idx_min), 2, (0, 255, 255), 3)
#     #     cv2.circle(img_plot_messpunkte_gray, (x_line, idx_max), 2, (0, 0, 0), 3)
#     #     cv2.line(img_plot_messpunkte_gray, (x_line, 0), (x_line, img_plot_messpunkte_gray.shape[0]), (0, 0, 255), 1)
#
#     # gray_code = 0
#     # for i in range(1, params.n_ph + 1):
#     #     idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
#     #     idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
#     #     bit_is_one = float(line_mean[idx]) < thr
#     #     gray_code = (gray_code << 1) | (1 if bit_is_one else 0)
#
#     # Bit-Sampling
#     gray_code = 0
#     bits: List[int] = []
#     idx_bits: List[int] = []
#     bit_samples: List[float] = []
#     bit_margins: List[float] = []
#
#     for i in range(1, params.n_ph + 1):
#         idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
#         idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
#         v = sample_bit(line_mean, idx, w=2)  # in small window around idx
#         bit_is_one = v < thr  # is a polarity assumption
#         b = 1 if bit_is_one else 0
#         gray_code = (gray_code << 1) | b
#
#         bits.append(b)
#         idx_bits.append(idx)
#         bit_samples.append(float(v))
#         bit_margins.append(float(abs(v - thr)))
#
#     if return_cv_logging:
#         t_gray1 = time.perf_counter_ns()  # threshold + bit sampling
#
#     bit_margin_min = float(np.min(bit_margins)) if len(bit_margins) else 0.0
#     bit_margin_mean = float(np.mean(bit_margins)) if len(bit_margins) else 0.0
#
#     # phase patch extraction  - legacy patch == line_hor_1
#     if return_cv_logging:
#         t_phase0 = time.perf_counter_ns()
#     y0 = int(round(y_trans + o_m + params.n_ph * params.s_m - 3.0 * params.s_m))
#     y_a = int(np.clip(y0 - params.d_y_phase, 0, img_gray.shape[0] - 1))
#     y_b = int(np.clip(y0 + params.d_y_phase, 0, img_gray.shape[0]))
#     x_a = int(np.clip(x_line - params.d_x_phase, 0, img_gray.shape[1] - 1))
#     x_b = int(np.clip(x_line + params.d_x_phase, 0, img_gray.shape[1]))
#
#     patch = img_gray[y_a:y_b, x_a:x_b]
#     dft_dbg: Dict[str, Any] = {}
#     if patch.size == 0:
#         phase_shift_meas = 0.0
#         dft_dbg = {"patch_empty": True, "dft_amp": 0.0, "dft_phase": 0.0, "shift_raw": 0.0, "shift_corrected": 0.0}
#     else:
#         # taking a horizontal barcode section and measuring its phase position
#         patch_mean = np.mean(patch, axis=0).astype(np.float32)  # 1D signal along x
#         phase_shift_meas, dft_dbg = phase_of_main_frequency(
#             patch_mean,
#             1.0 / float(params.T_s_1),
#             amp=float(params.dft_correction_amp),
#             phase=float(params.dft_correction_phase),
#             return_cv_logging=True,
#         )
#     if return_cv_logging:
#         t_phase1 = time.perf_counter_ns()  # patch + phase_of_main_frequency
#
#     # fusion and return
#     # !! CV_stange-Logik !!
#     if return_cv_logging:
#         t_fuse0 = time.perf_counter_ns()
#     (angle_combined, phase_corrected, angle_gray_cut, angle_gray), fuse_dbg = combine_angle_gray_phase_v4(
#         gray_code, float(phase_shift_meas), params=params, return_cv_logging=True
#     )
#
#     angle_gray_corr = 360.0 - angle_gray  # angle_gray_corrected
#     angle_gray_cut_corr = 360.0 - angle_gray_cut  # angle_gray_cut_corrected
#
#     # --- Nullwinkel-Kalibrierung (optional) ---
#     # Nach Kalibrierung soll 0° exakt der Stellung "Figuren zeigen nach unten" entsprechen.
#     if angle_zero_calib is not None:
#         a0 = angle_zero_calib.get(int(rod_index))
#         angle_combined = a0.apply(float(angle_combined))
#         angle_gray_corr = a0.apply(float(angle_gray_corr))
#         angle_gray_cut_corr = a0.apply(float(angle_gray_cut_corr))
#     if return_cv_logging:
#         t_fuse1 = time.perf_counter_ns()  # combination
#
#     # FEHLT HIER:
#     #   phase_corrected = phase (wird nirgendwo benutzt)
#     #   angle_mess_corrected = np.mod(angle_mess - 307, 360) ??
#
#     # return (float(pos_int),  #          subpixel translation peak
#     #         float(angle_combined),  #   final angle
#     #         float(angle_gray_corr),  #
#     #         float(angle_gray_cut_corr),
#     #         float(phase_scaled))  #     after wrapping/scaling, perhaps -45° corrected
#     #             # (angle_mess_corrected,
#     #             #  angle_gray_corrected,
#     #             #  angle_gray_cut_corrected,
#     #             #  - phase_corrected, (not used)
#     #             #   - translation_corr, (not used)
#     #             #  translation_corr_interpoliert)
#
#     outputs = (
#         float(pos_int),  # translation peak (px)
#         float(angle_combined),  # final angle (deg)
#         float(angle_gray_corr),  # corrected gray (deg)
#         float(angle_gray_cut_corr),  # corrected gray cut (deg)
#         float(phase_corrected),  # corrected phase contribution (deg)
#         y_trans_mm_out,  # translation of rod in mm
#     )
#
#     if not return_cv_logging:
#         return outputs
#
#     t1 = time.perf_counter_ns()
#     cv_logging: Dict[str, Any] = {
#         # identifiers / context (fülle run_id/frame_idx/timestamp im Caller ein)
#         "rod_index": int(rod_index),
#
#         # ROI context
#         "x_line": int(x_line),
#         "line_width": int(line_width),
#         "x0": int(x0),
#         "x1": int(x1),
#
#         # translation outputs
#         "pos": int(pos),
#         "pos_int": float(pos_int),
#         "y_trans": float(y_trans),
#         "y_trans_mm": float(y_trans_mm) if y_trans_mm is not None else None,
#         "clamp_mm": bool(clamp_mm),
#         "o_c": float(params.o_c),
#         "used_y_trans_hint": bool(used_y_trans_hint),
#         "y_trans_hint": float(y_trans_hint),
#
#         # correlation QC
#         "corr_peak": float(corr_peak),
#         "corr_second_peak": float(second_peak) if np.isfinite(second_peak) else None,
#         "corr_peak_ratio": float(corr_peak_ratio) if np.isfinite(corr_peak_ratio) else None,
#         "corr_delta": float(corr_delta),
#         "corr_width": float(corr_width),
#         "corr_len": int(corr.shape[0]),
#
#         # rotation geometry/indexing
#         "o_m": float(o_m),
#         "idx_min": int(idx_min),
#         "idx_max": int(idx_max),
#         "idx_bits": idx_bits,
#
#         # gray raw + QC
#         "thr": float(thr),
#         "gray_code": int(gray_code),
#         "bits": bits,
#         "bit_samples": bit_samples,
#         "bit_margins": bit_margins,
#         "bit_margin_min": float(bit_margin_min),
#         "bit_margin_mean": float(bit_margin_mean),
#
#         # phase patch context
#         "y_a": int(y_a),
#         "y_b": int(y_b),
#         "x_a": int(x_a),
#         "x_b": int(x_b),
#
#         # DFT cv_logging
#         "dft": {k: _to_py(v) for k, v in dft_dbg.items()},
#
#         # fusion cv_logging
#         "fusion": {k: _to_py(v) for k, v in fuse_dbg.items()},
#
#         # final outputs (redundant, aber praktisch)
#         "angle_combined_deg": float(angle_combined),
#         "angle_gray_corr_deg": float(angle_gray_corr),
#         "angle_gray_cut_corr_deg": float(angle_gray_cut_corr),
#         "phase_corrected_deg": float(phase_corrected),
#
#         # params snapshot (repro)
#         "params": {
#             "o_c": float(params.o_c),
#             "n_b": int(params.n_b),
#             "n_ph": int(params.n_ph),
#             "s_m": float(params.s_m),
#             "o_m_list_mid": _to_py(params.o_m_list_mid) if params.o_m_list_mid is not None else None,
#             "d_y_phase": int(params.d_y_phase),
#             "d_x_phase": int(params.d_x_phase),
#             "T_s_1": float(params.T_s_1),
#             "phase_shift": float(params.phase_shift),
#             "dft_correction_amp": float(params.dft_correction_amp),
#             "dft_correction_phase": float(params.dft_correction_phase),
#         },
#         "timing_ns": {
#             "roi_line_mean": _dt(t_roi0, t_roi1),
#             "translation_corr": _dt(t_corr0, t_corr1),
#             "gray_threshold_bits": _dt(t_gray0, t_gray1),
#             "phase_patch_dft": _dt(t_phase0, t_phase1),
#             "fusion": _dt(t_fuse0, t_fuse1),
#             "total_estimate_fn": _dt(t0, t1),
#
#         },
#     }
#
#     return outputs, cv_logging
#
#
# # ---------------
# #   combines all above
# # ---------------
#
# def estimate_and_log(
#         recorder: PerRodPerFrame_Recorder,
#         *,
#         run_id: str,
#         frame_idx: int,
#         timestamp_ns: Optional[int],
#         img_gray: np.ndarray,
#         x_line: int,
#         line_width: int,
#         ref_marker: np.ndarray,
#         rod_index: int,
#         params: QcCvParams,
#         y_trans_hint: float = 0.0,
#         y_mm_calib: Optional[YMmCalibrationPerRod] = None,
#         angle_zero_calib: Optional[AngleZeroPerRod] = None,
# ) -> Tuple[float, float, float, float, float, float]:
#     """
#     Ruft estimate_translation_and_rotation(return_cv_logging=True) auf und loggt eine CSV-Zeile.
#     """
#     outputs, dbg = estimate_translation_and_rotation(
#         img_gray,
#         x_line=x_line,
#         line_width=line_width,
#         ref_marker=ref_marker,
#         rod_index=rod_index,
#         params=params,
#         y_trans_hint=y_trans_hint,
#         y_mm_calib=y_mm_calib,
#         angle_zero_calib=angle_zero_calib,
#         clamp_mm=True,
#         return_cv_logging=True,
#     )
#
#     # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
#     pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
#
#     timing = dbg.get("timing_ns", {})
#     dft = dbg.get("dft", {})
#     fusion = dbg.get("fusion", {})
#
#     row = {
#         "run_id": run_id,
#         "frame_idx": int(frame_idx),
#         "timestamp_ns": int(timestamp_ns) if timestamp_ns is not None else None,
#         "rod_index": int(rod_index),
#
#         "y_trans_px": float(dbg["y_trans"]),
#         "y_trans_mm": float(dbg["y_trans_mm"]) if dbg.get("y_trans_mm") is not None else float("nan"),
#         "angle_combined_deg": float(angle_combined),
#         "angle_gray_corr_deg": float(angle_gray_corr),
#         "angle_gray_cut_corr_deg": float(angle_gray_cut_corr),
#         "phase_corrected_deg": float(phase_corrected),
#
#         "t_roi_line_mean_ns": int(timing.get("roi_line_mean", 0)),
#         "t_translation_corr_ns": int(timing.get("translation_corr", 0)),
#         "t_gray_threshold_bits_ns": int(timing.get("gray_threshold_bits", 0)),
#         "t_phase_patch_dft_ns": int(timing.get("phase_patch_dft", 0)),
#         "t_fusion_ns": int(timing.get("fusion", 0)),
#         "t_total_estimate_fn_ns": int(timing.get("total_estimate_fn", 0)),
#
#         "corr_peak": dbg.get("corr_peak", None),
#         "corr_peak_ratio": dbg.get("corr_peak_ratio", None),
#         "corr_width": dbg.get("corr_width", None),
#         "bit_margin_min": dbg.get("bit_margin_min", None),
#         "dft_amp": dft.get("dft_amp", None),
#         "did_sector_shift": fusion.get("did_sector_shift", None),
#     }
#
#     recorder.log(row)
#     return outputs
#
#
