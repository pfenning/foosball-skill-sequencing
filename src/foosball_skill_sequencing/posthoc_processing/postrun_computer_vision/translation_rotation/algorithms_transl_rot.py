import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, List, Union, Iterable, Tuple

import numpy as np




# ======================
#   CSV Recorder (per rod)
# ======================

class PerRodPerFrame_Recorder:
    """
    Sie schreibt pro Rod eine CSV-Datei
     --> der Recorder schreibt für jedes Frame eine Zeile in eine CSV


     DAS WIRD FÜRS UNWRAPPING BENUTZT!!!
    """

    def __init__(self, path: Union[str, Path], header: Iterable[str]):
        """
        Ausgabepfad wird gesetzt,
        Ordner wird bei Bedarf angelegt
        CSV-Datei wird mit append-Modus "a" geöffnet
        ein DictWriter wird vorbereitet
        :param path:
        :param header:
        """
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
            WIRD NUR HIER SPÄTER BENUTZT!!
        Stateful unwrap: keeps continuity over time for this rod (recorder instance).
        key: separates states per signal, e.g. "combined", "gray_corr", "gray_cut_corr".
        """
        a = float(angle_wrapped_deg)

        if key not in self._unwrap_state:
            self._unwrap_state[key] = (a, a)
            return a

        prev_wrapped, prev_unwrapped = self._unwrap_state[key]

        """
        Unwrap wrapped angles in degrees (assumed [0,360)) into a continuous signal.
        Uses minimal-delta step mapped to [-180, 180).
        """
        delta = a - prev_wrapped
        delta = (delta + 180.0) % 360.0 - 180.0
        out = prev_unwrapped + delta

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

# TODO: warum muss ich das hier schreiben? Wird das nicht durch "RodFrameQc" vorgegeben?
CV_LOG_HEADER = [
    "run_id",
    "frame_idx",
    "timestamp_ns",
    "rod_index",

    # outputs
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
    "angle_zero_calib",
    "angle_comb_calib",
    "angle_comb_calib_unwrapped",

    #
    # ALTE VERSION
    # "angle_combined_deg",
    # "angle_combined_unwrapped_deg",
    # "angle_gray_corr_deg",
    # "angle_gray_corr_unwrapped_deg",
    # "angle_gray_cut_corr_deg",
    # "angle_gray_cut_corr_unwrapped_deg",
    # "phase_corrected_deg",

# TODO: timing wieder rein nehmen...aber durchdachter
    # # timing (ns)
    # "t_roi_line_mean_ns",
    # "t_translation_corr_ns",
    # "t_gray_threshold_bits_ns",
    # "t_phase_patch_dft_ns",
    # "t_fusion_ns",
    # "t_total_estimate_fn_ns",
    #
    # # key QC indicators (optional but useful)
    # "corr_peak",
    # "corr_peak_ratio",
    # "corr_width",
    # "bit_margin_min",
    # "dft_amp",
    # "did_sector_shift",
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
#     def mm_per_px(self) -> float:
#         denom = (self.y_max_px - self.y_min_px)
#         if abs(denom) < 1e-9:
#             raise ValueError("Invalid rod calibration: y_max_px == y_min_px")
#         return (self.y_max_mm - self.y_min_mm) / denom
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


# @dataclass(frozen=True)
# class YMmCalibrationPerRod:
#     """Mapping rod_index -> RodYCalibration"""
#     rods: Dict[int, RodYCalibration]
#
#     def get(self, rod_index: int) -> RodYCalibration:
#         if rod_index not in self.rods:
#             raise KeyError(f"Missing y_mm calibration for rod_index={rod_index}")
#         return self.rods[rod_index]





# ======================
#   Rotation zero offset
# ======================

# TODO: Kann man das noch vereinfachen?? Mit Sicherheit!!

@dataclass(frozen=True)
class RodAngleZeroCalibration:
    """
    -- Nullwinkel-Offset pro Stange ANWENDEN!!!
    angle_zero_deg ist der gemessene absolute Winkel (deg) im Zustand "Figuren zeigen nach unten".
    Später: angle_out = (angle_measured - angle_zero_deg) mod 360
    """
    angle_zero_deg: float

    def apply_calib(self, angle_deg: float) -> float:
        # print(f"[DBG] angle_zero_deg={self.angle_zero_deg}")
        return float(np.mod(float(angle_deg) - float(self.angle_zero_deg), 360.0))


@dataclass(frozen=True)
class AngleZeroPerRod:
    """
    HOLT den ZeroWinkel für einen bestimmten Index!
    """
    rods: Dict[int, RodAngleZeroCalibration]

    def get(self, rod_index: int) -> RodAngleZeroCalibration:
        if rod_index not in self.rods:
            raise KeyError(f"Missing angle zero calibration for rod_index={rod_index}")
        return self.rods[rod_index]


# ======================
#   CV params
# ======================

# TODO: warum hier "QcCvParams" und dann noch in qc_types.py "LiveQcConfig"??
# Alle möglichen Parameter aus der Config!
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

# Leoni
def zscore(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """
    Ein 1d-Signal wird standardisiert: z_i = (x_i - mu) / (sigma) = (x - mu) / sd
    Grund: Damit zwei Signale unabhängig von ihrem absoluten Helligkeitsniveau und Kontrast besser vergleichbar sind.
        Also wenn mu (Mittelwert von x) =0 ist sd=1
        wenn sd fast 0, wied stattdessen Nullsignal zurückgegeben
    :param x:
    :param eps:
    :return:
    """
    mu = float(np.mean(x))
    sd = float(np.std(x))
    if sd < eps:  # -------------------------------------------------Leoni hat kein Fall für sd=0---------------------------------------
        return x.astype(np.float32) * 0.0
    return ((x - mu) / sd).astype(np.float32)

# Leonis Code
def find_barcode_corr(line_1d: np.ndarray, pattern_1d: np.ndarray): # -> Tuple[int, float, np.ndarray]:
    """

    :param line_1d: gemessenes 1D-Identitätsprofil entlang der Stange
    :param pattern_1d: Referenzmarker für die Translation
    :return:
    """
    # 1) beide Signale werden z-Standardisiert
    line_norm = zscore(line_1d)  # line_norm = (line - np.mean(line)) / np.std(line)
    pattern_norm = zscore(pattern_1d)  # Leoni: pattern_norm = (barcode_pattern - np.mean(barcode_pattern)) / np.std(barcode_pattern)

    # 2) Kreuzkorrelation: an welcher Position passt das Referenzmuster am besten in das Signal?
    corr = np.correlate(line_norm, pattern_norm, mode="valid") # 1:1 Leoni
    # 3) Maximum der Korrelation liefert grob die beste Position
    # pos = int(np.argmax(corr))  # ich habs zu int gemacht----------------------------------------------------------------------------
    pos = np.argmax(corr) # TODO so.
    # max_corr = corr[pos]  # Ist das nicht das gleiche wei davor? ---------------------------------------------------------------------------------------------------


    # 4) subpixel parabola interpolation --------------warum in float?--------------------------------------------------------------
    """Hier wird das Maximum lokal durch eine Parabel angenähert. Statt nur ganzzahlige Pixelpositionen zu verwenden, wird das Maximum zwischen drei Korrelationswerten feiner geschätzt."""
    if 0 < pos < len(corr) - 1:
        y_left = float(corr[pos - 1])
        y_mid = float(corr[pos])
        y_right = float(corr[pos + 1])
        denom = 2.0 * (y_left - 2.0 * y_mid + y_right)
        delta = (y_left - y_right) / denom if abs(denom) > 1e-12 else 0.0  # sicherheit für Null...numerisch nie 0.0-------------------------
        pos_int = float(pos) + float(delta)
    else:
        pos_int = float(pos)  # Kein Interpolieren möglich am Rand
    # if 0 < pos < len(corr) - 1:
    #     y_left = corr[pos - 1]
    #     y_mid = corr[pos]
    #     y_right = corr[pos + 1]
    #     # Parabelinterpolation
    #     nenner = 2 * (y_left - 2 * y_mid + y_right)
    #     delta = (y_left - y_right) / nenner if abs(nenner) > 1e-12 else 0.0  # sicherheit für Null...numerisch nie 0.0-------------------------
    #     pos_int = pos + delta
    # else:
    #     pos_int = pos  # Kein Interpolieren möglich am Rand

    # pos_int ist die geschätzte Translationslage des Markers.
    return pos, pos_int, corr  # pos: ganzzahliges Maximum der Korrelation, pos_int: subpixelgenaue Position, corr: vollständiger Korrelationsvektor



# Leonis Funktion
def decode_graycode(gray_code: int) -> int:
    """
    Ein Gray-Code-Wert wird in einen normalen Binärwert umgewandelt.
    Grund: Gray-Code ist robust gegen Bit-Umschaltfehler, aber zur Winkelberechnung brauchst du den dekodierten Zahlenwert.
    :param gray_code:
    :return:
    """
    res = gray_code
    mask = gray_code  # Die Bitmaske ist der Gray-Code res mit einer Rechtsverschiebung der Bits
    while mask:  # Solange nicht alle gesetzten Bits nach rechts verschoben sind und der Wert ungleich 0 ist ...
        mask >>= 1  # Rechtsverschiebung um 1 Bit
        res ^= mask  # Exklusives Oder mit der Bitmaske
    return res  # = Ein Integer, der als diskreter Winkelindex interpretiert wird.



# Leonis Funktion
def wrap_to(val: float, vmin: float, vmax: float): # -> float:
    """
    Ein Wert wird zyklisch in ein Intervall zurückgefaltet. Wird für die Phasenlage verwendet, damit sie immer in einem festen Intervall liegt.
    Wenn bspw [-8,8] ist und val=11, dann wird 11-16=-5
    :param val:
    :param vmin:
    :param vmax:
    :return:
    """
    span = vmax - vmin
    if span <= 0:
        raise ValueError("Invalid wrap span")  # ----sicherheit--------------------------------------------------------------------
    out = val  # -----logik nur etwas verständlicher------------------------------------------------------------------------------
    while out > vmax:
        out -= span
    while out < vmin:
        out += span
    return out  # = Der äquivalente Wert innerhalb des gewünschten Bereichs.



# Leonis Funktion
def systematic_shift_correction_cos(shift: float, f: float, amp: float = 0.3, phase: float = 1.0): # -> float:
    """
    Ein gemessener Phasenshift wird empirisch korrigiert: kosinusförmige Korrektur des Systematischen fehlers der DFT-basierten Phasenschätzung
    :param shift:
    :param f:
    :param amp: = 0.3, vorgegeben als dft_correction_amp = 0.3
    :param phase: = 1, vorgegeben als dft_correction_phase = 1.0
    :return:
    """
    shift_mod = float(np.mod(shift, 1.0 / f))  # auf gewünschten bereich wrappen
    return shift_mod + amp * math.cos(2.0 * math.pi * f * shift_mod + phase)  #  = korrigierter Shiftwert


# Leonis Funktion
def phase_of_main_frequency(
    line_1d: np.ndarray,
    f: float,
    *,
    amp: float = 0.3,
    phase: float = 1.0,
    return_cv_logging: bool = False,
) -> Union[float, Tuple[float, Dict[str, Any]]]:
    """
    Diese Funktion bestimmt die Phase eines periodischen Musters.
        1) Mittelwert entfernen: Die DFT soll auf die periodische Struktur reagieren, nicht auf den Helligkeitsoffset.
        2) Sonderfall: sehr kurze Signale: Wenn das Signal zu kurz ist, gibt es keine sinnvolle Phase.
        3) Fensterung: dreieckfärmiges Fenster: Um Randartefakte zu reduzieren. Phasenschätzung wird dadurch stabiler
        4) DFT bei einer festen Frequenz: Hier wird nicht die volle FFT berechnet, sondern nur die komplexe DFT bei genau einer Frequenz f.
        5) Phase und Amplitude
    :param line_1d:
    :param f:
    :param amp: = 0.3, vorgegeben als dft_correction_amp = 0.3
    :param phase: = 1, vorgegeben als dft_correction_phase = 1.0
    :param return_cv_logging:
    :return:
    """
    # 1) Mittelwert entfernen
    # Leoni: line_ac = line - line.mean()---------ich habs zu float gemacht---------------------------------------------------------------------------------------
    line_ac = (line_1d.astype(np.float32) - float(np.mean(line_1d))).astype(np.float32)  # Gleichanteil entfernen


    # 2) ----------------------------------------------------------------------------------------------------------------------------------------------
    N = int(line_ac.shape[0])
    if N <= 1:
        return (0.0, {"N": N, "dft_amp": 0.0, "dft_phase": 0.0, "shift_raw": 0.0, "shift_corrected": 0.0, "f": float(f)}) if return_cv_logging else 0.0

    # 3)
    # Leoni:  window = triang(len(line_ac)) -----numpy hat keine triang-Funktion-------------------------------------------------------------------------
    n = np.arange(N, dtype=np.float32)
    w = 1.0 - np.abs((n - (N - 1) / 2.0) / ((N + 1) / 2.0))
    w = np.clip(w, 0.0, 1.0)
    # -----

    line_w = line_ac * w  # gleich zu Leoni

    # 4) DFT bei einer festen Frequenz
    k = np.arange(N, dtype=np.float32) # n = np.arange(len(line_ac)) nur damit N berücksichtigt, und float-------------------------------------------------

    dft_f = np.dot(line_w, np.exp(-2j * np.pi * f * k))  # DFT, 1:1 # Betrag & Winkel der Frequenz
    # 5) Phase und Amplitude
    dft_phase = float(np.angle(dft_f))  # 1:1, nur float, winkel zur komplexen Zahl
    dft_amp = float(np.abs(dft_f))  # ----neu, amplitude--------------------------------------------------------------------------------------------------------------

    # 6) Shift aus Phase
    shift_raw = (-dft_phase) / (2.0 * np.pi * f)  # 1:1, nur float
    shift_corr = systematic_shift_correction_cos(shift_raw, f, amp=amp, phase=phase)  # shift_corr ist deine fein aufgelöste Phasenverschiebung des periodischen Rotationsmusters

    # if not return_cv_logging:  # sicherheit für kurze Signale & ohne logging direkt hier raus!
    #     return float(shift_corr)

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






# Leonis Funktion
def combine_angle_gray_phase_v4(
    gray_code: int,
    rod_index: int,
    phase_shift_meas: float,
    *,
    params: QcCvParams,
    return_cv_logging: bool = False,
) -> Union[Tuple[float, float, float, float], Tuple[Tuple[float, float, float, float], Dict[str, Any]]]:
    """
    Der Winkel aus Gray-Code und Phase wird zusammengeführt
        1) Gray-Code grob kürzen
        2) Gray-Code dekodieren
            zB angle_gray_cut = grober Winkel aus n_b Bits (=3!!) --> 360 / 2^3 = 45°, also 8 Sektoren à 45°
                                                 n_ph Bits (=5!!) --> 360 / 2^5 = 11.25°, !!
         3) Phase korrigieren -> Phase = Feinkorrektur innerhalb eines Sektors.
            - Offset verrechnen: params.phase_shift = 3.7197203970856743 (vorgegeben, globaler Offset)
            - Skalierung auf Wertebereich
            - Skalierung auf Winkel:
                phase_scaled = (phase_wrapped / 8) * 22.5°
        4) Fusion:
            - (360-angle_gray_cut) = Umkehr des Drehsinns bzw Umrechnung in die verwendete Winkelkonvention
            - angle_combined = grober Sektor plus Phasen-Feinkorrektur
            - correction:
                was sagt der grobe Cut-Sektor? Was sagt der feinere Cut-Sektor? => Wenn Differenz zu groß, dann Sektorsprung
        5) Sektorkorrektur: Wenn der grobe Sektor und die Feinkorrektur nicht zum vollen Gray-Code passen, wird um 45° zurückgeschaltet.
        6) zweite Plausibilitätsprüfung gegen den FEINEN gray-code

        !! ALLES ÜBERNOMMEN OHNE JEGLICHE ÄNDERUNGEN !!

    :param gray_code:
    :param rod_index:
    :param phase_shift_meas:  gemessene Phase aus DFT
    :param params:
    :param return_cv_logging:
    :return:
    """
    # 1) Gray-Code kürzen: # definiert, in welchem 45° Winkel sich marker befindet
    if rod_index==1: print(f"gray_code: {gray_code}")
    gray_code_cut = int(gray_code >> 2)  # Die letzten 2 Bits werden entfernt: --> 3 bit Graycode
    if rod_index==1: print(f"gray_code_cut: {gray_code_cut}")

    # 2) Gray-Code codieren
    angle_gray_cut = decode_graycode(gray_code_cut) / (2 ** params.n_b) * 360.0   # Skalierung: absolute Winkelposition aus dem REDUZIERTEN Graycode! (höheres Bit abgeschnitten)
    if rod_index==1: print(f"angle_gray_cut: {angle_gray_cut}")
    angle_gray = decode_graycode(gray_code) / (2 ** params.n_ph) * 360.0  # Skalierung: absolute Winkelposition aus dem VOLLST. Graycode!
    if rod_index==1: print(f"angle_gray: {angle_gray}")

    # 3) Phase korrigieren
    phase_shift = phase_shift_meas + params.phase_shift  # korrektur der Phase um globalen Offset
    if rod_index==1: print(f"phase_shift: {phase_shift}")
    phase_wrapped = wrap_to(phase_shift, -8.0, 8.0)  # wrap auf gewünschten wertebereich
    if rod_index==1: print(f"phase_wrapped: {phase_wrapped}")
    phase_scaled = phase_wrapped / 8.0 * 45.0 / 2.0  # skalierung auf Winkel, feine Unterteilung INNERHALB des Sektors
    if rod_index==1: print(f"phase_scaled: {phase_scaled}")

    # 4) Fusion
    correction_term = phase_scaled + (360.0 - angle_gray_cut) - (360.0 - angle_gray)  # Korrektur falls winkel 45 grad zu groß ist
    if rod_index==1: print(f"correction_term: {correction_term}")
    angle_combined = phase_scaled + (360.0 - angle_gray_cut)  # Grober Sektor plus Phasen-Feinkorrektur.
    if rod_index==1: print(f"angle_combined: {angle_combined}")
    phase_corrected = phase_scaled
    if rod_index==1: print(f"phase_corrected: {phase_corrected}")

    did_sector_shift = False  # Flag für mich

    # 5) Sektorkorrektur
    if correction_term > 5.0:
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    # 6) zweite Plausbilitätsprüfung
    if (angle_combined - (360.0 - angle_gray)) > 5.0:  # WARUM HIER DANN MINUS???
        angle_combined -= 45.0
        phase_corrected -= 45.0
        did_sector_shift = True

    out = (float(angle_combined), float(phase_corrected), float(angle_gray_cut), float(angle_gray))
    if rod_index==1: print(f"out: {out}")

    # if not return_cv_logging:
    #     return out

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






# Meins, aber mit Leoni vergleichen? (def cv_rot_trans, def CV_stange?)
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
    # y_trans_hint: float = 0.0,
    # y_mm_calib: Optional[YMmCalibrationPerRod] = None,
    angle_zero_calib: Optional[AngleZeroPerRod] = None,
    clamp_mm: bool = True,
    return_cv_logging: bool = True,
# ) -> Union[
#     Tuple[float, float, float, float, float],
#     Tuple[Tuple[float, float, float, float, float], Dict[str, Any]],
# ]:
):
    """
    HAUPTFUNKTION:
        CV_Stange:
            1) ROI für die Stange bestimmen
            2) cv_rot_trans ausführen:
                2.1) Translation durch Korrelation (!! ANNAHME: IMMER MIT CORR !!)
                2.2) Rotationsbereich festlegen: o_m = Stangenspezifischer Offset zur Rotationsmarke (definiert den Bereich entlang der y-Achse, in dem die Gray-Code-Bits erwartet werden)
    :param img_gray: gesamtes Graustufenbild
    :param x_line: x-Koordinate der betrachteten Stange
    :param line_width: Breite des ROI-Streifens
    :param ref_marker: Referenzmarker für die Translation
    :param rod_index: welche Stange
    :param params: CV-Parameter
    :param y_trans_hint:
    :param y_mm_calib:
    :param angle_zero_calib:
    :param clamp_mm:
    :param return_cv_logging:
    :return:
    """
    t0 = time.perf_counter_ns()

    def _dt(a: int, b: int) -> int:
        """
        Nebenfunktion, um timestamps zu setzen!--------------
        :param a:
        :param b:
        :return:
        """
        return int(b - a)

    # if return_cv_logging:
    #     t_roi0 = time.perf_counter_ns()

    # 1) Anfang von CV_Stange: ROI für die Stange
    # Wird erst in CV_stange() bei Leoni gemacht!----------------------------------------------------
    #   (cv_rot_trans und CV_Stange sind hier kombiniert)
    #     # Line entlang stangenmitte
    #     line = img[:,
    #            x_line - line_width // 2: x_line + line_width // 2]
    #     line_mean = np.mean(line, axis=1)  # horizontal mitteln
    # ROI stripe
    w = int(line_width)
    x0 = max(0, int(x_line - w // 2))
    x1 = min(img_gray.shape[1], int(x_line + w // 2))
    if x1 <= x0:
        raise ValueError("Invalid ROI width")

    stripe = img_gray[:, x0:x1]
    line_mean = np.mean(stripe, axis=1).astype(np.float32)  # horizontal mitteln, ich arbeite dann wieder in float

    # if return_cv_logging:
    #     t_roi1 = time.perf_counter_ns()

    # # 1) translation via correlation
    # if return_cv_logging:
    #     t_corr0 = time.perf_counter_ns()

    # 2) CV_Stange:
    #   2.1) Translation durch Korrelation (!! ANNAHME: IMMER MIT CORR !!) ---------------------------------------------
    #           (wurde mir so übergeben)
    #           sonst ohne: y_trans = pos + o_c
    pos, pos_int, corr = find_barcode_corr(line_mean, ref_marker)
        # pos = Integer Position des Markers (ganzzahliges Maximum der Korrelation)
        # pos_int = subpixelgenaue Position (subpixelgenaue Position)
        # corr = vollständiger Korrelationsvektor

    y_trans = pos_int + float(params.o_c)  # die geschätzte vertikale Lage der Stange im Bild.
    print(f"[DEBUG] pos: {pos}, pos_int: {pos_int}, y_trans: {y_trans}")
    # used_y_trans_hint = False
    # # y_trans_hint wird uaf 0.0 gesetzt
    # if y_trans_hint and abs(float(y_trans_hint)) > 1e-6:
    #     y_trans = float(y_trans_hint)
    #     used_y_trans_hint = True

    # if return_cv_logging:
    #     t_corr1 = time.perf_counter_ns()

    # px -> mm (optional)
    # y_trans_mm = None
    # if y_mm_calib is not None:
    #     rod_cal = y_mm_calib.get(int(rod_index))
    #     y_trans_mm = rod_cal.px_to_mm(y_trans, clamp=clamp_mm)
    # y_trans_mm_out = float(y_trans_mm) if y_trans_mm is not None else float("nan")
    # px -> mm deaktiviert
    y_trans_mm = None
    y_trans_mm_out = float("nan")

    #------------------------------------------------------------------
    # correlation QC
    # corr_peak = float(corr[pos]) if corr.size > 0 else 0.0
    #
    # if corr.size >= 3:
    #     corr_masked = corr.copy()
    #     r = 2
    #     a = max(0, pos - r)
    #     b = min(corr_masked.shape[0], pos + r + 1)
    #     corr_masked[a:b] = -np.inf
    #     second_peak = float(np.max(corr_masked)) if np.isfinite(np.max(corr_masked)) else float("-inf")
    #     corr_peak_ratio = float(corr_peak / second_peak) if second_peak > 1e-12 else float("inf")
    # else:
    #     second_peak = float("-inf")
    #     corr_peak_ratio = float("inf")
    #
    # corr_delta = float(pos_int - float(pos))
    #
    # corr_width = 0.0
    # if corr.size > 0 and np.isfinite(corr_peak) and corr_peak > 0:
    #     half = 0.5 * corr_peak
    #     li = pos
    #     while li > 0 and corr[li] > half:
    #         li -= 1
    #     ri = pos
    #     while ri < corr.shape[0] - 1 and corr[ri] > half:
    #         ri += 1
    #     corr_width = float(ri - li)
    #---------------------------------------------------------------------------


    #   2.2) Rotationsbereich festlegen
    # 2) Rotation via Graycode + Phase
    if params.o_m_list_mid is None: # ----------------
        raise ValueError("params.o_m_list_mid is required for rotation")
    o_m = float(params.o_m_list_mid[int(rod_index)])

    idx_min = int(round(y_trans + o_m - 3.0 * params.s_m))
    idx_max = int(round(y_trans + o_m + 3.0 * params.s_m))
    # Definiert einen Bereich entlang der y-Achse, in dem die Gray-Code-Bits erwartet werden.
    idx_min = int(np.clip(idx_min, 0, img_gray.shape[0] - 1)) #-----------------------------------------------------????------
    idx_max = int(np.clip(idx_max, 0, img_gray.shape[0] - 1))

    def robust_threshold(line: np.ndarray, a_: int, b_: int, w_: int = 6) -> float:#-------------------------------------
        """
        Es wird ein robuster Helligkeitsschwellenwert aus zwei Randbereichen bestimmt
            war mit TODO markiert, dass es out of bounds werden kann, wenn translation falsch
        :param line: line_mean
        :param a_: idx_min
        :param b_: idx_max
        :param w_: w=6
        :return: thr --> trennt später hell von dunkel
        """
        n_ = line.shape[0]
        a0, a1 = max(0, a_ - w_),   min(n_, a_ + w_ + 1)
        b0, b1 = max(0, b_ - w_),   min(n_, b_ + w_ + 1)
        va = float(np.median(line[a0:a1]))  # val_min ------------------nut etwas angepasst: float, median
        vb = float(np.median(line[b0:b1]))  # val_max
        return 0.5 * (va + vb)  # entspricht Leonis threshold: threshhold = (val_min + val_max) / 2

    # if return_cv_logging:
    #     t_gray0 = time.perf_counter_ns()

    thr = robust_threshold(line_mean, idx_min, idx_max, w_=6)



    def sample_bit(line: np.ndarray, idx: int, w_: int = 2) -> float:
        """
        Hilfsfunktion
        """
        n_ = line.shape[0]
        i0, i1 = max(0, idx - w_), min(n_, idx + w_ + 1)
        return float(np.mean(line[i0:i1]))

    gray_code = 0  # der digitalwert von den bits, die sie aus der Stange auswertet
    # bits: List[int] = []
    # idx_bits: List[int] = []
    # bit_samples: List[float] = []
    # bit_margins: List[float] = []

    # 64-bit encoder....0-360°
    for i in range(1, params.n_ph + 1):  # Leoni: # Schleife über auslesepunkte des Rottionsmarkers
        idx = int(round(y_trans + o_m + (i - 3) * params.s_m))  # 1:1
        idx = int(np.clip(idx, 0, img_gray.shape[0] - 1)) #-------------------------------------------
        v = sample_bit(line_mean, idx, w_=2)  # Leoni: value = line[idx_punkt]
        b = 1 if (v < thr) else 0
        gray_code = (gray_code << 1) | b  # graycode neues bit hinzufügen

        # bits.append(b)
        # idx_bits.append(idx)
        # bit_samples.append(float(v))
        # bit_margins.append(float(abs(v - thr)))

    # if return_cv_logging:
    #     t_gray1 = time.perf_counter_ns()

    # bit_margin_min = float(np.min(bit_margins)) if len(bit_margins) else 0.0
    # bit_margin_mean = float(np.mean(bit_margins)) if len(bit_margins) else 0.0

    # phase patch extraction
    # if return_cv_logging:
    #     t_phase0 = time.perf_counter_ns()

    y0 = int(round(y_trans + o_m + params.n_ph * params.s_m - 3.0 * params.s_m))

    # das clipping ist anders!!! --------------------------------------------------------------------------------------------------
    y_a = int(np.clip(y0 - params.d_y_phase,        0, img_gray.shape[0] - 1))      # y0 - d_y_phasenmessung
    y_b = int(np.clip(y0 + params.d_y_phase,        0, img_gray.shape[0]))          # y0 + d_y_phasenmessung
    x_a = int(np.clip(x_line - params.d_x_phase,    0, img_gray.shape[1] - 1))  # x_line - d_x_phasenmessung, gerundet
    x_b = int(np.clip(x_line + params.d_x_phase,    0, img_gray.shape[1]))      # x_line + d_x_phasenmessung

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

    # if return_cv_logging:
    #     t_phase1 = time.perf_counter_ns()

    # fusion
    # if return_cv_logging:
    #     t_fuse0 = time.perf_counter_ns()

    (angle_combined, phase_corrected, angle_gray_cut, angle_gray), fuse_dbg = combine_angle_gray_phase_v4(
        gray_code, rod_index, float(phase_shift_meas), params=params, return_cv_logging=True,
    )
    if rod_index==1:
        angle_gray_cut_corr = 360.0 - angle_gray_cut
        angle_gray_corr = 360.0 - angle_gray

        print("\n[PHASE DEBUG]")
        print(f"rod_index              = {rod_index}")
        print(f"gray_code              = {gray_code}")
        print(f"gray_code_cut          = {fuse_dbg['gray_code_cut']}")
        print(f"angle_gray             = {angle_gray}")
        print(f"angle_gray_cut         = {angle_gray_cut}")
        print(f"angle_gray_corr        = {angle_gray_corr}")
        print(f"angle_gray_cut_corr    = {angle_gray_cut_corr}")
        print(f"phase_shift_meas       = {phase_shift_meas}")
        print(f"phase_shift            = {fuse_dbg['phase_shift']}")
        print(f"phase_wrapped          = {fuse_dbg['phase_wrapped']}")
        print(f"phase_scaled           = {fuse_dbg['phase_scaled']}")
        print(f"correction_term        = {fuse_dbg['correction_term']}")
        print(f"did_sector_shift       = {fuse_dbg['did_sector_shift']}")
        print(f"angle_combined_raw     = {angle_combined}")

        phase_only_component = angle_combined - angle_gray_cut_corr
        print(f"angle_combined - (360-angle_gray_cut) = {phase_only_component}")

        if angle_zero_calib is not None:
            a0 = angle_zero_calib.get(int(rod_index))
            angle_comb_calib_test = a0.apply_calib(float(angle_combined))
            angle_gray_only_calib_test = a0.apply_calib(float(angle_gray_corr))

            print(f"angle_comb_calib_test  = {angle_comb_calib_test}")
            print(f"angle_gray_only_calib  = {angle_gray_only_calib_test}")
            print(f"Diff zw beidem  = {angle_comb_calib_test - angle_gray_only_calib_test}")

    # Umdrehung der Winkelrichtung
    angle_gray_corr = 360.0 - angle_gray
    angle_gray_cut_corr = 360.0 - angle_gray_cut

    # print(f"angle_gray_corr ESTIMATE Fkt= {angle_gray_corr}")
    # print(f"angle_gray_cut ESTIMATE Fkt= {angle_gray_cut}")

    outputs = (
        float(pos_int),
        float(angle_combined),
        # float(angle_gray_corr),
        # float(angle_gray_cut_corr),
        float(phase_corrected),
        float(y_trans),  # NEU: pixel-Wert!!
        # float(y_trans_mm_out), VORHER
    )

    # if return_cv_logging:
        # t_fuse1 = time.perf_counter_ns()

# NAMENSKONVENTIONEN!!!!!


    # if not return_cv_logging:
    #     return outputs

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
        # "y_trans_mm": float(y_trans_mm) if y_trans_mm is not None else None,
        # "clamp_mm": bool(clamp_mm),
        # "o_c": float(params.o_c),
        # "used_y_trans_hint": bool(used_y_trans_hint),
        # "y_trans_hint": float(y_trans_hint),

        # "corr_peak": float(corr_peak),
        # "corr_second_peak": float(second_peak) if np.isfinite(second_peak) else None,
        # "corr_peak_ratio": float(corr_peak_ratio) if np.isfinite(corr_peak_ratio) else None,
        # "corr_delta": float(corr_delta),
        # "corr_width": float(corr_width),
        # "corr_len": int(corr.shape[0]),

        # "o_m": float(o_m),
        # "idx_min": int(idx_min),
        # "idx_max": int(idx_max),
        # # "idx_bits": idx_bits,

        # "thr": float(thr),
        # "gray_code": int(gray_code),
        # "bits": bits,
        # "bit_samples": bit_samples,
        # "bit_margins": bit_margins,
        # "bit_margin_min": float(bit_margin_min),
        # "bit_margin_mean": float(bit_margin_mean),

        "y_a": int(y_a),
        "y_b": int(y_b),
        "x_a": int(x_a),
        "x_b": int(x_b),

        "dft": {k: _to_py(v) for k, v in dft_dbg.items()},
        "fusion": {k: _to_py(v) for k, v in fuse_dbg.items()},

        # FEINER Winkel
        "gray_code": int(gray_code),
        "angle_gray": float(angle_gray),
        # GROBER Winkel
        "gray_code_cut": float(fuse_dbg["gray_code_cut"]),
        "angle_gray_cut": float(fuse_dbg["angle_gray_cut"]),

        # phase_scaled PRE correction
        "phase_scaled": float(fuse_dbg["phase_scaled"]),

            # "angle_combined_deg": float(angle_combined_calib),
            # "angle_gray_corr_deg": float(angle_gray_corr_calib),
            # "angle_gray_cut_corr_deg": float(angle_gray_cut_corr_calib),
            # "phase_corrected_deg": float(phase_corrected),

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
        # "timing_ns": {
        #     "roi_line_mean": _dt(t_roi0, t_roi1),
        #     "translation_corr": _dt(t_corr0, t_corr1),
        #     "gray_threshold_bits": _dt(t_gray0, t_gray1),
        #     "phase_patch_dft": _dt(t_phase0, t_phase1),
        #     "fusion": _dt(t_fuse0, t_fuse1),
        #     "total_estimate_fn": _dt(t0, t1),
        # },
    }

    return outputs, cv_logging  # (cv_logging = dbg später!)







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
    # y_trans_hint: float = 0.0,
    # y_mm_calib: Optional[YMmCalibrationPerRod] = None,
    angle_zero_calib: Optional[AngleZeroPerRod] = None,
): ## -> Tuple[float, float, float, float, float, float]:
    """
    Ruft estimate_translation_and_rotation(return_cv_logging=True) auf und loggt eine CSV-Zeile.
    Unwrapping passiert hier, weil:
      - hier pro Rod ein persistenter Recorder existiert
      - outputs bereits Nullwinkel-korrigiert sind

    Werte werden hier einfach nur durchgereicht!
    """
    outputs, dbg = estimate_translation_and_rotation(
        img_gray,
        x_line=x_line,
        line_width=line_width,
        ref_marker=ref_marker,
        rod_index=rod_index,
        params=params,
        # y_trans_hint=y_trans_hint,
        # y_mm_calib=y_mm_calib,
        angle_zero_calib=angle_zero_calib,
        clamp_mm=True,
        return_cv_logging=True,
    )


# KONTROLLIEREN AB HIER!!!


    # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
    pos_int_px, angle_combined, phase_corrected, y_trans_px = outputs  # TODO: hab ich auf 4 gelürzt

    # --- CALIB (per rods)
    if angle_zero_calib is not None:
        a0 = angle_zero_calib.get(int(rod_index))
        angle_comb_calib = a0.apply_calib(float(angle_combined))  ## hier werden die Kalibrierungen von angle_combined abgezogen!
        if rod_index == 1: print(f"[ANGLE_COMB_CALIB]: {angle_comb_calib}")
    else:
        angle_comb_calib = float(angle_combined)
        # angle_gray_corr_calib = a0.apply_calib(float(angle_gray_corr))
        # angle_gray_cut_corr_calib = a0.apply_calib(float(angle_gray_cut_corr))

    # --- UNWRAP (per rod recorder) ---
    angle_comb_unwrapped = recorder.unwrap_angle("combined_raw", float(angle_combined))
    angle_comb_calib_unwrapped = recorder.unwrap_angle("combined_calib", float(angle_comb_calib))

    if rod_index == 1:
        print(f"[ANGLE_COMB_UNWRAPPED]: {angle_comb_unwrapped}")
        print(f"[ANGLE_COMB_CALIB_UNWRAPPED]: {angle_comb_calib_unwrapped}")


        # angle_gray_corr_unwrapped = recorder.unwrap_angle("gray_corr", float(angle_gray_corr))
        # angle_gray_cut_corr_unwrapped = recorder.unwrap_angle("gray_cut_corr", float(angle_gray_cut_corr))

        # timing = dbg.get("timing_ns", {})
        # dft = dbg.get("dft", {})
        # fusion = dbg.get("fusion", {})

    row = {
        "run_id": run_id,
        "frame_idx": int(frame_idx),
        "timestamp_ns": int(timestamp_ns) if timestamp_ns is not None else None,
        "rod_index": int(rod_index),

        "y_trans_px": float(dbg["y_trans"]),
        # "y_trans_mm": float(dbg["y_trans_mm"]) if dbg.get("y_trans_mm") is not None else float("nan"),

        # input, gray_code also as uncorrected angle
        #   fine:
        "gray_code": float(dbg["gray_code"]),
        "angle_gray": float(dbg["angle_gray"]),
        #   coarse:
        "gray_code_cut": float(dbg["gray_code_cut"]),
        "angle_gray_cut": float(dbg["angle_gray_cut"]),

        # phase_scaled PRE correction:
        "phase_scaled": float(dbg["phase_scaled"]),

        # angle_combined (FIINAL) PRE correction:
        #   a_comb = phase_sc + (360 - angle_gray_cut)
        #   correction with correction term
        #   a_comb und phase_sc AFTER correction
        "phase_corrected": float(phase_corrected),
        "angle_combined": float(angle_combined),  # calc. with coarse angle! (angle_gray_cut)
        # unwrapping and calibration applied
        "angle_comb_unwrapped": float(angle_comb_unwrapped),
        "angle_comb_calib": float(angle_comb_calib),
        "angle_comb_calib_unwrapped": float(angle_comb_calib_unwrapped),




            # "t_roi_line_mean_ns": int(timing.get("roi_line_mean", 0)),
            # "t_translation_corr_ns": int(timing.get("translation_corr", 0)),
            # "t_gray_threshold_bits_ns": int(timing.get("gray_threshold_bits", 0)),
            # "t_phase_patch_dft_ns": int(timing.get("phase_patch_dft", 0)),
            # "t_fusion_ns": int(timing.get("fusion", 0)),
            # "t_total_estimate_fn_ns": int(timing.get("total_estimate_fn", 0)),
            #
            # "corr_peak": dbg.get("corr_peak", None),
            # "corr_peak_ratio": dbg.get("corr_peak_ratio", None),
            # "corr_width": dbg.get("corr_width", None),
            # "bit_margin_min": dbg.get("bit_margin_min", None),
            # "dft_amp": dft.get("dft_amp", None),
            # "did_sector_shift": fusion.get("did_sector_shift", None),
    }

    # recorder.log(row)
    # return outputs

    try:
        recorder.log(row)
        # return outputs
        return outputs, row
    except Exception as e:
        print(f"[ERROR] estimate_and_log rod={rod_index} frame={frame_idx}: {e}")
        raise