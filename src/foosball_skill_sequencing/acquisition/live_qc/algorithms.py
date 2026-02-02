from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class QcCvParams:
    """CV-Parameter für Translation/Rotation (legacy-kompatibel)."""

    # --- Translation (Korrelation)
    o_c: float = 40.0  # Offset: y_trans = corr_pos + o_c

    # --- Graycode / Rotation
    n_b: int = 3       # Skalierung für gray_code_cut
    n_ph: int = 5      # Anzahl gelesener Bits für Phase/Graycode
    s_m: float = 13.0  # Bit-Höhe in Pixel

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


def zscore(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < eps:
        return x.astype(np.float32) * 0.0
    return ((x - mu) / sd).astype(np.float32)


def find_barcode_corr(line_1d: np.ndarray, pattern_1d: np.ndarray) -> Tuple[int, float, np.ndarray]:
    """Findet die Position des Translationsmarkers via Kreuzkorrelation.

    Returns
    -------
    pos : int
        integer Peak-Position
    pos_int : float
        subpixel interpolierte Peak-Position (Parabelapprox.)
    corr : np.ndarray
        Korrelationssequenz
    """
    line_norm = zscore(line_1d)
    pattern_norm = zscore(pattern_1d)

    corr = np.correlate(line_norm, pattern_norm, mode="valid")
    pos = int(np.argmax(corr))

    # Parabel-Interpolation wie in der Legacy (pos + delta)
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
    """Graycode -> Binär (Wikipedia-Algorithmus; wie Legacy)."""
    res = gray_code
    mask = gray_code
    while mask:
        mask >>= 1
        res ^= mask
    return res


def wrap_to(val: float, vmin: float, vmax: float) -> float:
    """Wrap `val` in [vmin, vmax] (Legacy rekursiv; hier iterativ)."""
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
    """Legacy-Korrekturterm für systematischen DFT-Fehler."""
    shift_mod = float(np.mod(shift, 1.0 / f))
    return shift_mod + amp * math.cos(2.0 * math.pi * f * shift_mod * f + phase)


def phase_of_main_frequency(line_1d: np.ndarray, f: float, *, amp: float = 0.3, phase: float = 1.0) -> float:
    """Phase/Shift der Hauptfrequenz-Komponente über 1D-DFT (Legacy-äquivalent)."""
    line_ac = (line_1d.astype(np.float32) - float(np.mean(line_1d))).astype(np.float32)

    # triang window (scipy.signal.triang) in numpy nachbilden
    N = int(line_ac.shape[0])
    if N <= 1:
        return 0.0
    n = np.arange(N, dtype=np.float32)
    w = 1.0 - np.abs((n - (N - 1) / 2.0) / ((N + 1) / 2.0))
    w = np.clip(w, 0.0, 1.0)

    line_w = line_ac * w
    k = np.arange(N, dtype=np.float32)
    dft_f = np.dot(line_w, np.exp(-2j * np.pi * f * k))
    phase_f = float(np.angle(dft_f))
    shift_f = (-phase_f) / (2.0 * np.pi * f)
    return systematic_shift_correction_cos(shift_f, f, amp=amp, phase=phase)


def combine_angle_gray_phase_v4(gray_code: int, phase_shift_meas: float, *, params: QcCvParams) -> Tuple[float, float, float, float]:
    """Kombiniert Graycode + Phase (Legacy combine_angle_gray_phase_v4)."""
    gray_code_cut = int(gray_code >> 2)

    angle_gray_cut = decode_graycode(gray_code_cut) / (2 ** params.n_b) * 360.0
    angle_gray = decode_graycode(gray_code) / (2 ** params.n_ph) * 360.0

    phase_shift = phase_shift_meas + params.phase_shift
    phase_wrapped = wrap_to(phase_shift, -8.0, 8.0)
    phase_scaled = phase_wrapped / 8.0 * 45.0 / 2.0

    correction_term = phase_scaled + (360.0 - angle_gray_cut) - (360.0 - angle_gray)
    angle_combined = phase_scaled + (360.0 - angle_gray_cut)
    phase_corrected = phase_scaled

    if correction_term > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0

    if (angle_combined - (360.0 - angle_gray)) > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0

    return angle_combined, phase_corrected, angle_gray_cut, angle_gray


def estimate_translation_and_rotation(
    img_gray: np.ndarray,
    *,
    x_line: int,
    line_width: int,
    ref_marker: np.ndarray,
    rod_index: int,
    params: QcCvParams,
    y_trans_hint: float = 0.0,
) -> Tuple[float, float, float, float, float]:
    """Schätzt (Translation, Rotation) für eine Stange in einem Frame.

    Returns
    -------
    corr_pos_int : float
        subpixel Korrelationspeak (Translation)
    angle_combined_deg : float
        kombinierter Winkel (Graycode + Phase)
    angle_gray_deg : float
        korrigierter Graycode-Winkel (360 - angle_gray)
    angle_gray_cut_deg : float
        korrigierter gray_cut-Winkel (360 - angle_gray_cut)
    phase_scaled_deg : float
        skaliertes Phase-Measure (mit Legacy-Wrapping)
    """
    if img_gray.ndim != 2:
        raise ValueError("img_gray must be 2D grayscale")

    w = int(line_width)
    x0 = max(0, int(x_line - w // 2))
    x1 = min(img_gray.shape[1], int(x_line + w // 2))
    if x1 <= x0:
        raise ValueError("Invalid ROI width")

    stripe = img_gray[:, x0:x1]
    line_mean = np.mean(stripe, axis=1).astype(np.float32)

    # 1) Translation via Korrelation
    _, pos_int, _ = find_barcode_corr(line_mean, ref_marker)
    y_trans = pos_int + float(params.o_c)
    if y_trans_hint and abs(float(y_trans_hint)) > 1e-6:
        y_trans = float(y_trans_hint)

    # 2) Rotation via Graycode + Phase
    if params.o_m_list_mid is None:
        raise ValueError("params.o_m_list_mid is required for rotation")
    o_m = float(params.o_m_list_mid[int(rod_index)])

    idx_min = int(round(y_trans + o_m - 3.0 * params.s_m))
    idx_max = int(round(y_trans + o_m + 3.0 * params.s_m))
    idx_min = int(np.clip(idx_min, 0, img_gray.shape[0] - 1))
    idx_max = int(np.clip(idx_max, 0, img_gray.shape[0] - 1))

    # val_min = float(line_mean[idx_min])
    # val_max = float(line_mean[idx_max])
    # thr = 0.5 * (val_min + val_max)
    def robust_threshold(line: np.ndarray, a: int, b: int, w: int = 5) -> float:
        """
        Robust threshold aus zwei lokalen Regionen um a und b.
        Nutzt Median über Fensterbreite.
        """
        n = line.shape[0]
        a0, a1 = max(0, a - w), min(n, a + w + 1)
        b0, b1 = max(0, b - w), min(n, b + w + 1)
        va = float(np.median(line[a0:a1]))
        vb = float(np.median(line[b0:b1]))
        return 0.5 * (va + vb)

    thr = robust_threshold(line_mean, idx_min, idx_max, w=6)

    def sample_bit(line: np.ndarray, idx: int, w: int = 2) -> float:
        n = line.shape[0]
        i0, i1 = max(0, idx - w), min(n, idx + w + 1)
        return float(np.mean(line[i0:i1]))

    # gray_code = 0
    # for i in range(1, params.n_ph + 1):
    #     idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
    #     idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
    #     bit_is_one = float(line_mean[idx]) < thr
    #     gray_code = (gray_code << 1) | (1 if bit_is_one else 0)

    gray_code = 0
    for i in range(1, params.n_ph + 1):
        idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
        idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
        v = sample_bit(line_mean, idx, w=2)
        bit_is_one = v < thr
        gray_code = (gray_code << 1) | (1 if bit_is_one else 0)

    y0 = int(round(y_trans + o_m + params.n_ph * params.s_m - 3.0 * params.s_m))
    y_a = int(np.clip(y0 - params.d_y_phase, 0, img_gray.shape[0] - 1))
    y_b = int(np.clip(y0 + params.d_y_phase, 0, img_gray.shape[0]))
    x_a = int(np.clip(x_line - params.d_x_phase, 0, img_gray.shape[1] - 1))
    x_b = int(np.clip(x_line + params.d_x_phase, 0, img_gray.shape[1]))

    patch = img_gray[y_a:y_b, x_a:x_b]
    if patch.size == 0:
        phase_shift_meas = 0.0
    else:
        patch_mean = np.mean(patch, axis=0).astype(np.float32)
        phase_shift_meas = phase_of_main_frequency(
            patch_mean,
            1.0 / float(params.T_s_1),
            amp=float(params.dft_correction_amp),
            phase=float(params.dft_correction_phase),
        )

    angle_combined, phase_scaled, angle_gray_cut, angle_gray = combine_angle_gray_phase_v4(
        gray_code, phase_shift_meas, params=params
    )

    angle_gray_corr = 360.0 - angle_gray
    angle_gray_cut_corr = 360.0 - angle_gray_cut

    return float(pos_int), float(angle_combined), float(angle_gray_corr), float(angle_gray_cut_corr), float(phase_scaled)
