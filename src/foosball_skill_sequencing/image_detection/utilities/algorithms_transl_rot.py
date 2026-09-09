import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Iterable, Tuple
import numpy as np


class PerRodPerFrame_Recorder:
    """
    Record computer-vision results for one rod on a frame-by-frame basis.

    The recorder maintains a separate unwrapping state for each angular signal and writes one CSV row per processed frame.
    """

    def __init__(self, path: Union[str, Path], header: Iterable[str]):
        """
        Initialize the per-rod CSV recorder.
        The parent directory is created if necessary and the CSV file is opened in append mode. A header is written only if the file is empty.

        :param path: Output path of the CSV file.
        :param header: Ordered CSV column names.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = list(header)

        self._f = self.path.open("a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._f, fieldnames=self.header)

        # Store previous wrapped and unwrapped values separately for each angular signal.
        self._unwrap_state: Dict[str, Tuple[float, float]] = {}

        # Write the CSV header only for a new or empty file.
        if self.path.stat().st_size == 0:
            self._w.writeheader()

    def unwrap_angle(self, key: str, angle_wrapped_deg: float) -> float:
        """
        Unwrap a wrapped angular signal while preserving temporal continuity.
        A separate state is maintained for every signal identifier.

        :param key: Identifier used to maintain an independent unwrapping state.
        :param angle_wrapped_deg: Current wrapped angle in degrees.

        :return float: Continuous unwrapped angle in degrees.
        """
        a = float(angle_wrapped_deg)

        if key not in self._unwrap_state:
            self._unwrap_state[key] = (a, a)
            return a

        prev_wrapped, prev_unwrapped = self._unwrap_state[key]

        """
        Unwrap-Logik:  wrapped angles in degrees (assumed [0,360)) into a continuous signal. Uses minimal-delta step mapped to [-180, 180).
        """
        delta = a - prev_wrapped
        delta = (delta + 180.0) % 360.0 - 180.0
        out = prev_unwrapped + delta

        self._unwrap_state[key] = (a, float(out))
        return float(out)


    def log(self, row: Dict[str, Any]) -> None:
        # Fill missing columns with None and ignore additional values.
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
    "rod_index",

    # Primary state-estimation outputs.
    "y_trans_px",
    # "y_trans_mm",
    "gray_code",
    "angle_gray",
    "gray_code_cut",
    "angle_gray_cut",
    "phase_scaled",
    "phase_corrected",
    "angle_combined",
    "angle_comb_unwrapped",
    "angle_zero_deg",
    "angle_comb_calib",
    "angle_comb_calib_unwrapped",

    # Legacy output fields retained for reference.
    # "angle_combined_deg",
    # "angle_combined_unwrapped_deg",
    # "angle_gray_corr_deg",
    # "angle_gray_corr_unwrapped_deg",
    # "angle_gray_cut_corr_deg",
    # "angle_gray_cut_corr_unwrapped_deg",
    # "phase_corrected_deg",

    # Optional timing information.
    # "t_roi_line_mean_ns",
    # "t_translation_corr_ns",
    # "t_gray_threshold_bits_ns",
    # "t_phase_patch_dft_ns",
    # "t_fusion_ns",
    # "t_total_estimate_fn_ns",

    # Optional QC indicators.
    # "corr_peak",
    # "corr_peak_ratio",
    # "corr_width",
    # "bit_margin_min",
    # "dft_amp",
    # "did_sector_shift",
]


def _to_py(v: Any) -> Any:
    """
    Convert NumPy values into standard Python types.

    :param v: Value to convert.

    :return Any: JSON-compatible Python representation where applicable.
    """
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


# Angular zero calibration.

@dataclass(frozen=True)
class RodAngleZeroCalibration:
    """
    Angular zero calibration for one rod.

    ``angle_zero_deg`` represents the measured absolute angle at the defined mechanical zero configuration. Applying the calibration subtracts this offset and wraps the resulting angle to [0, 360).
    """
    angle_zero_deg: float

    def apply_calib(self, angle_deg: float) -> float:
        # Apply the rod-specific angular zero offset.
        return float(np.mod(float(angle_deg) - float(self.angle_zero_deg), 360.0))


@dataclass(frozen=True)
class AngleZeroPerRod:
    """
    Collection of angular zero calibrations indexed by rod.
    """
    rods: Dict[int, RodAngleZeroCalibration]

    def get(self, rod_index: int) -> RodAngleZeroCalibration:
        """
        Return the angular zero calibration of one rod.

        :param rod_index: Rod index.

        :return RodAngleZeroCalibration: Calibration associated with the requested rod.
        """
        if rod_index not in self.rods:
            raise KeyError(f"Missing angle zero calibration for rod_index={rod_index}")
        return self.rods[rod_index]


# Computer-vision parameters.

@dataclass(frozen=True)
class QcCvParams:
    """
    Parameters used by the rod translation and rotation algorithms.
    """

    # Translation-marker correlation.
    o_c: float = 40.0

    # Gray-code rotation estimation.
    n_b: int = 3
    n_ph: int = 5
    s_m: float = 13.0

    # Rod-specific offset between translation and rotation markers.
    o_m_list_mid: Optional[np.ndarray] = None  # shape (n_rods,)

    # DFT-based phase estimation.
    d_y_phase: int = 3
    d_x_phase: int = 20
    T_s_1: float = 16.0

    # Empirical phase-correction parameters.
    phase_shift: float = 3.7197203970856743
    dft_correction_amp: float = 0.3
    dft_correction_phase: float = 1.0


# Core computer-vision operations.

def zscore(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """
    Standardize a one-dimensional signal using its mean and standard deviation.

    Standardization removes absolute brightness and contrast differences between signals before correlation. If the standard deviation is below ``eps``, a zero-valued signal is returned.

    :param x: Input signal.
    :param eps: Minimum standard deviation required for normalization.

    :return np.ndarray: Standardized signal in ``float32`` representation.
    """
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < eps:
        return x.astype(np.float32) * 0.0
    return ((x - mu) / sd).astype(np.float32)


def find_barcode_corr(line_1d: np.ndarray, pattern_1d: np.ndarray): # -> Tuple[int, float, np.ndarray]:
    """
    Locate the translation marker using normalized cross-correlation.

    Both signals are standardized before correlation. The discrete correlation maximum provides the integer marker position and a local
    parabolic interpolation refines this position to subpixel resolution.

    :param line_1d: Measured one-dimensional intensity profile along the rod.
    :param pattern_1d: Reference signal of the translation marker.

    :return tuple: Integer correlation maximum, subpixel marker position and complete correlation vector.
    """
    # Standardize both signals before correlation.
    line_norm = zscore(line_1d)
    pattern_norm = zscore(pattern_1d)

    # Determine the position with the highest similarity to the reference.
    corr = np.correlate(line_norm, pattern_norm, mode="valid")

    # Use the discrete correlation maximum as the initial marker position.
    pos = np.argmax(corr)

    # Refine the correlation maximum by local parabolic interpolation.
    """Hier wird das Maximum lokal durch eine Parabel angenähert. Statt nur ganzzahlige Pixelpositionen zu verwenden, wird das Maximum zwischen drei Korrelationswerten feiner geschätzt."""
    if 0 < pos < len(corr) - 1:
        y_left = float(corr[pos - 1])
        y_mid = float(corr[pos])
        y_right = float(corr[pos + 1])
        denom = 2.0 * (y_left - 2.0 * y_mid + y_right)
        delta = (y_left - y_right) / denom if abs(denom) > 1e-12 else 0.0
        pos_int = float(pos) + float(delta)
    else:
        pos_int = float(pos)

    # Return the discrete position, subpixel position and correlation profile.
    return pos, pos_int, corr


def decode_graycode(gray_code: int) -> int:
    """
    Decode an integer Gray-code value into its binary representation.

    :param gray_code: Encoded Gray-code value.

    :return int: Decoded integer value used as the discrete angular index.
    """
    res = gray_code
    mask = gray_code

    # Successively propagate the Gray-code bits toward the least significant bit.
    while mask:
        mask >>= 1
        res ^= mask

    return res


def wrap_to(val: float, vmin: float, vmax: float): # -> float:
    """
    Wrap a value cyclically into a specified interval.

    :param val: Input value.
    :param vmin: Lower interval boundary.
    :param vmax: Upper interval boundary.

    :return float: Equivalent value within the requested interval.
    """
    span = vmax - vmin
    if span <= 0:
        raise ValueError("Invalid wrap span")
    out = val
    while out > vmax:
        out -= span
    while out < vmin:
        out += span
    return out


def systematic_shift_correction_cos(shift: float, f: float, amp: float = 0.3, phase: float = 1.0): # -> float:
    """
    Apply an empirical cosine correction to a DFT-based phase shift.

    :param shift: Measured spatial phase shift.
    :param f: Spatial frequency of the periodic signal.
    :param amp: Amplitude of the empirical correction term.
    :param phase: Phase offset of the empirical correction term.

    :return float: Corrected spatial phase shift.
    """
    # Wrap the shift to one spatial period before applying the correction.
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
    """
    Estimate the phase shift of a periodic one-dimensional signal.

    The signal mean is removed before applying a triangular window. The complex DFT is then evaluated only at the specified spatial frequency. The resulting phase is converted into a spatial shift and corrected using the empirical systematic-error model.

    :param line_1d: One-dimensional periodic intensity signal.
    :param f: Spatial frequency at which the DFT is evaluated.
    :param amp: Amplitude of the empirical phase-shift correction.
    :param phase: Phase parameter of the empirical phase-shift correction.
    :param return_cv_logging: Whether to return additional diagnostic values.

    :return float or tuple: Corrected spatial phase shift, optionally together with diagnostic
        information.
    """
    # Remove the signal mean so that the DFT responds to the periodic pattern
    # rather than the intensity offset.
    line_ac = (line_1d.astype(np.float32) - float(np.mean(line_1d))).astype(np.float32)


    # Return a neutral result if the signal is too short for phase estimation.
    N = int(line_ac.shape[0])
    if N <= 1:
        return (0.0, {"N": N, "dft_amp": 0.0, "dft_phase": 0.0, "shift_raw": 0.0, "shift_corrected": 0.0, "f": float(f)}) if return_cv_logging else 0.0

    # Apply a triangular window to reduce boundary effects.
    n = np.arange(N, dtype=np.float32)
    w = 1.0 - np.abs((n - (N - 1) / 2.0) / ((N + 1) / 2.0))
    w = np.clip(w, 0.0, 1.0)

    line_w = line_ac * w

    # Evaluate the DFT directly at the specified spatial frequency.
    k = np.arange(N, dtype=np.float32)

    dft_f = np.dot(line_w, np.exp(-2j * np.pi * f * k))

    # Extract phase and amplitude of the selected frequency component.
    dft_phase = float(np.angle(dft_f))
    dft_amp = float(np.abs(dft_f))

    # Convert the phase into a spatial shift and apply the empirical correction.
    shift_raw = (-dft_phase) / (2.0 * np.pi * f)
    shift_corr = systematic_shift_correction_cos(shift_raw, f, amp=amp, phase=phase)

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
    rod_index: int,
    phase_shift_meas: float,
    *,
    params: QcCvParams,
    return_cv_logging: bool = False,
) -> Union[Tuple[float, float, float, float], Tuple[Tuple[float, float, float, float], Dict[str, Any]]]:
    """
    Combine Gray-code and phase measurements into one rotation estimate.

    The full Gray code provides the fine discrete angular reference, while a reduced Gray code defines the coarse 45-degree sector. The measured phase provides the continuous correction within that sector. Consistency checks between both Gray-code resolutions and the phase estimate correct possible sector offsets.

    :param gray_code: Measured full Gray-code value.
    :param rod_index: Index of the processed rod.
    :param phase_shift_meas: Measured spatial phase shift obtained from the DFT.
    :param params: Computer-vision parameters.
    :param return_cv_logging: Whether diagnostic fusion information should be returned.

    :return tuple: Combined angle, corrected phase contribution, coarse Gray-code angle and full Gray-code angle, together with diagnostic information.
    """
    # Reduce the full Gray code to the coarse angular sector.
    gray_code_cut = int(gray_code >> 2)

    # Decode the reduced and complete Gray codes into angular positions.
    angle_gray_cut = decode_graycode(gray_code_cut) / (2 ** params.n_b) * 360.0
    angle_gray = decode_graycode(gray_code) / (2 ** params.n_ph) * 360.0

    # Correct, wrap and scale the measured phase to an angular contribution.
    phase_shift = phase_shift_meas + params.phase_shift
    phase_wrapped = wrap_to(phase_shift, -8.0, 8.0)
    phase_scaled = phase_wrapped / 8.0 * 45.0 / 2.0

    # Fuse the coarse Gray-code sector with the phase-based fine correction.
    correction_term = phase_scaled + (360.0 - angle_gray_cut) - (360.0 - angle_gray)
    angle_combined = phase_scaled + (360.0 - angle_gray_cut)
    phase_corrected = phase_scaled

    # Track whether a sector correction was applied.
    did_sector_shift = False

    # Correct a sector mismatch identified by the fusion term.
    if correction_term > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    # Perform a second consistency check against the full Gray-code angle.
    if (angle_combined - (360.0 - angle_gray)) > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    out = (float(angle_combined), float(phase_corrected), float(angle_gray_cut), float(angle_gray))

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




def estimate_translation_and_rotation(
    img_gray: np.ndarray,
    *,
    x_line: int,
    line_width: int,
    ref_marker: np.ndarray,
    rod_index: int,
    params: QcCvParams,
    # angle_zero_calib: Optional[AngleZeroPerRod] = None,
):
    """
    Estimate translation and rotation of one rod from a grayscale image.

    A vertical image stripe around the rod centerline is first reduced to a one-dimensional intensity profile. Translation is estimated by
    cross-correlation with the reference marker. The resulting translation determines the expected location of the rotation marker, from which the Gray-code bits and the DFT-based phase shift are evaluated.

    :param img_gray: Complete grayscale camera image.
    :param x_line: Horizontal image coordinate of the rod centerline.
    :param line_width: Width of the vertical rod region of interest.
    :param ref_marker: Reference signal used for translation-marker correlation.
    :param rod_index: Index of the processed rod.
    :param params: Computer-vision parameters.

    :return tuple: Rod-state outputs and detailed computer-vision logging information.
    """
    t0 = time.perf_counter_ns()

    def _dt(a: int, b: int) -> int:
        """
        Compute the elapsed time between two nanosecond timestamps.

        :param a: Start timestamp.
        :param b: End timestamp.
        :return int: Elapsed time in nanoseconds.
        """
        return int(b - a)

    # Extract a vertical stripe around the rod centerline and average it
    # horizontally to obtain a one-dimensional intensity profile.
    w = int(line_width)
    x0 = max(0, int(x_line - w // 2))
    x1 = min(img_gray.shape[1], int(x_line + w // 2))
    if x1 <= x0:
        raise ValueError("Invalid ROI width")

    stripe = img_gray[:, x0:x1]
    line_mean = np.mean(stripe, axis=1).astype(np.float32)

    # Estimate the vertical translation from the reference-marker correlation.
    pos, pos_int, corr = find_barcode_corr(line_mean, ref_marker)
    y_trans = pos_int + float(params.o_c)

    # Determine the expected vertical extent of the rotation marker.
    if params.o_m_list_mid is None:
        raise ValueError("params.o_m_list_mid is required for rotation")
    o_m = float(params.o_m_list_mid[int(rod_index)])

    idx_min = int(round(y_trans + o_m - 3.0 * params.s_m))
    idx_max = int(round(y_trans + o_m + 3.0 * params.s_m))

    # Restrict the expected marker boundaries to valid image coordinates.
    idx_min = int(np.clip(idx_min, 0, img_gray.shape[0] - 1))
    idx_max = int(np.clip(idx_max, 0, img_gray.shape[0] - 1))

    def robust_threshold(line: np.ndarray, a_: int, b_: int, w_: int = 6) -> float:
        """
        Estimate the intensity threshold separating dark and bright marker areas.

        Median intensities are evaluated around both boundaries of the rotation-marker region and their midpoint defines the threshold.

        :param line: One-dimensional rod intensity profile.
        :param a_: First reference index.
        :param b_: Second reference index.
        :param w_: Half-width of the local averaging region.

        :return float: Intensity threshold used for Gray-code classification.
        """
        n_ = line.shape[0]
        a0, a1 = max(0, a_ - w_),   min(n_, a_ + w_ + 1)
        b0, b1 = max(0, b_ - w_),   min(n_, b_ + w_ + 1)
        va = float(np.median(line[a0:a1]))
        vb = float(np.median(line[b0:b1]))
        return 0.5 * (va + vb)

    thr = robust_threshold(line_mean, idx_min, idx_max, w_=6)


    def sample_bit(line: np.ndarray, idx: int, w_: int = 2) -> float:
        """
        Compute the local mean intensity around one Gray-code sampling point.

        :param line: One-dimensional rod intensity profile.
        :param idx: Center index of the sampling point.
        :param w_: Half-width of the local sampling region.

        :return float: Mean local intensity.
        """
        n_ = line.shape[0]
        i0, i1 = max(0, idx - w_), min(n_, idx + w_ + 1)
        return float(np.mean(line[i0:i1]))

    # Assemble the Gray-code value from the sampled rotation-marker bits.
    gray_code = 0

    for i in range(1, params.n_ph + 1):
        idx = int(round(y_trans + o_m + (i - 3) * params.s_m))
        idx = int(np.clip(idx, 0, img_gray.shape[0] - 1))
        v = sample_bit(line_mean, idx, w_=2)
        b = 1 if (v < thr) else 0
        gray_code = (gray_code << 1) | b

    # Extract the image patch used for DFT-based phase estimation.
    y0 = int(round(y_trans + o_m + params.n_ph * params.s_m - 3.0 * params.s_m))

    y_a = int(np.clip(y0 - params.d_y_phase,        0, img_gray.shape[0] - 1))
    y_b = int(np.clip(y0 + params.d_y_phase,        0, img_gray.shape[0]))
    x_a = int(np.clip(x_line - params.d_x_phase,    0, img_gray.shape[1] - 1))
    x_b = int(np.clip(x_line + params.d_x_phase,    0, img_gray.shape[1]))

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

    # Fuse the discrete Gray-code estimate with the continuous phase estimate.
    (angle_combined, phase_corrected, angle_gray_cut, angle_gray), fuse_dbg = combine_angle_gray_phase_v4(
        gray_code, rod_index, float(phase_shift_meas), params=params, return_cv_logging=True,
    )

    # Convert Gray-code angles to the selected angular direction convention.
    angle_gray_corr = 360.0 - angle_gray
    angle_gray_cut_corr = 360.0 - angle_gray_cut

    outputs = (
        float(pos_int),
        float(angle_combined),
        # float(angle_gray_corr),
        # float(angle_gray_cut_corr),
        float(phase_corrected),
        float(y_trans),  # Translation is returned in pixels; world scaling is applied separately.
    )

    cv_logging: Dict[str, Any] = {
        "rod_index": int(rod_index),

        "x_line": int(x_line),
        "line_width": int(line_width),
        "x0": int(x0),
        "x1": int(x1),

        "pos": int(pos),
        "pos_int": float(pos_int),
        "y_trans": float(y_trans),

        "y_a": int(y_a),
        "y_b": int(y_b),
        "x_a": int(x_a),
        "x_b": int(x_b),

        "dft": {k: _to_py(v) for k, v in dft_dbg.items()},
        "fusion": {k: _to_py(v) for k, v in fuse_dbg.items()},

        # Full Gray-code measurement.
        "gray_code": int(gray_code),
        "angle_gray": float(angle_gray),

        # Reduced Gray-code measurement defining the coarse sector.
        "gray_code_cut": float(fuse_dbg["gray_code_cut"]),
        "angle_gray_cut": float(fuse_dbg["angle_gray_cut"]),

        # Phase contribution before sector correction.
        "phase_scaled": float(fuse_dbg["phase_scaled"]),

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
    }

    return outputs, cv_logging


# Per-frame logging, angular calibration, and unwrapping.

def estimate_and_log(
    recorder: PerRodPerFrame_Recorder,
    *,
    run_id: str,
    frame_idx: int,
    img_gray: np.ndarray,
    x_line: int,
    line_width: int,
    ref_marker: np.ndarray,
    rod_index: int,
    params: QcCvParams,
    angle_zero_deg: Optional[AngleZeroPerRod] = None,
): ## -> Tuple[float, float, float, float, float, float]:
    """
    Estimate and log the translation and rotation state of one rod.

    The raw state estimate is obtained from ``estimate_translation_and_rotation``. The angular zero calibration and temporal angle unwrapping are then applied before all relevant values are written to the rod-specific CSV recorder.

    :param recorder: Persistent per-rod recorder used for CSV logging and angle unwrapping.
    :param run_id: Acquisition run identifier.
    :param frame_idx: Frame index within the run.
    :param img_gray: Grayscale camera image.
    :param x_line: Horizontal image coordinate of the rod centerline.
    :param line_width: Width of the vertical rod region of interest.
    :param ref_marker: Reference signal used for translation estimation.
    :param rod_index: Index of the processed rod.
    :param params: Computer-vision parameters.
    :param angle_zero_deg: Rod-specific angular zero calibrations.

    :return tuple: State-estimation outputs and the corresponding logging row.
    """
    outputs, dbg = estimate_translation_and_rotation(
        img_gray,
        x_line=x_line,
        line_width=line_width,
        ref_marker=ref_marker,
        rod_index=rod_index,
        params=params,
        # angle_zero_deg=angle_zero_deg,
        # clamp_mm=True,
        # return_cv_logging=True,
    )

    # Unpack the state-estimation outputs.
    pos_int_px, angle_combined, phase_corrected, y_trans_px = outputs

    a0 = angle_zero_deg.get(int(rod_index))

    # Apply the rod-specific angular zero calibration.
    if angle_zero_deg is not None:
        angle_comb_calib = a0.apply_calib(float(angle_combined))
    else:
        angle_comb_calib = float(angle_combined)

    # Unwrap raw and calibrated angles independently for this rod.
    angle_comb_unwrapped = recorder.unwrap_angle("combined_raw", float(angle_combined))
    angle_comb_calib_unwrapped = recorder.unwrap_angle("combined_calib", float(angle_comb_calib))

    row = {
        "run_id": run_id,
        "frame_idx": int(frame_idx),
        "rod_index": int(rod_index),

        "y_trans_px": float(dbg["y_trans"]),

        # Full Gray-code measurement.
        "gray_code": float(dbg["gray_code"]),
        "angle_gray": float(dbg["angle_gray"]),

        # Reduced Gray-code measurement.
        "gray_code_cut": float(dbg["gray_code_cut"]),
        "angle_gray_cut": float(dbg["angle_gray_cut"]),

        # Phase contribution before and after sector correction.
        "phase_scaled": float(dbg["phase_scaled"]),
        "phase_corrected": float(phase_corrected),

        # Combined raw angle and its continuous unwrapped representation.
        "angle_combined": float(angle_combined),
        "angle_comb_unwrapped": float(angle_comb_unwrapped),

        "angle_zero_deg": float(a0.angle_zero_deg),

        # Zero-calibrated angle and its continuous unwrapped representation.
        "angle_comb_calib": float(angle_comb_calib),
        "angle_comb_calib_unwrapped": float(angle_comb_calib_unwrapped),
    }

    try:
        recorder.log(row)
        return outputs, row
    except Exception as e:
        print(f"[ERROR] estimate_and_log rod={rod_index} frame={frame_idx}: {e}")
        raise