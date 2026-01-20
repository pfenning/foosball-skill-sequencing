import legacy_blocks.setup as setup
from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector import ObjectDetector
from external.legacy_leoni_schwerdtfeger.CV_statedetection import messwerte_stangen, stangen_namen_arr

detector = ObjectDetector(None, setup.object_detection, "cuda:0")



import mapping as mapping






def run_cv(img,
           timestamp_img,
           config):
    """
    Bildverarbeitung vom img
    :param img:
    :param timestamp_img:
    :return:
    """
    # global stangen_namen_arr, \
    #     messwerte_stangen, \
    #     messwerte_stangen, \
    #     count_img_messpunkte, \
    #     count_show_angle, \
    #     show_angle, \
    #     n_detected_rods, \
    #     ball_pos, \
    #     marker_pos

    stangen_namen_arr = config.table.stangen_namen_arr


    # ==== Ergebnisse YOLO ====
    if setup.yolo_on:
        observation = detector.get_observation(img)
        results = observation['detection_result']
        boxes = results[0].boxes.xywh.cpu().numpy()
        cls = results[0].boxes.cls.cpu().numpy()
        conf = results[0].boxes.conf.cpu().numpy()

        # Ball
        ball_idx = np.where(cls == 1)[0]
        ball_pos = None
        if len(ball_idx) > 0:
            print(f"mehrere bälle {len(ball_idx)}")
            best_ball_idx = ball_idx[np.argmax(conf[ball_idx])]
            ball_pos = boxes[best_ball_idx]
            if setup.show_all_balls:
                img_draw = img.copy()
                for idx in ball_idx:
                    x_c, y_c, w, h = boxes[idx]  # YOLO-Format
                    x_min = int(x_c - w / 2)
                    y_min = int(y_c - h / 2)
                    x_max = int(x_c + w / 2)
                    y_max = int(y_c + h / 2)
                    cv2.rectangle(img_draw, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                cv2.imshow("Bälle", cv2.resize(img_draw, (0, 0), fx=0.5, fy=0.5))
                cv2.waitKey(0)

        # Stangen
        marker_idx = np.where(cls == 0)[0]
        marker_pos = None  # zugriff: [stangen, xywh]
        if len(marker_idx) > 0:
            sorted_marker_idx = marker_idx[
                np.argsort(conf[marker_idx])[::-1]]  # sortiert nach aufsteigender reihenfolge und kehrt dann um
            idx_best_conf = sorted_marker_idx[:setup.n_detected_rods]
            marker_pos = boxes[idx_best_conf]
            # nach x sortieren
            marker_pos = marker_pos[np.argsort(marker_pos[:, 0])]

    # ==== Klassische Bildverarbeitung ====
    # TODO Funktionen um einzelne parameter neu zu bestimmen (nicht dokumentiert)
    # o_m, s_m = get_bitbreite_graycode(img)
    # T_s = get_T_s(img)
    # x_lines = pick_lines_cv2(img, 5)  # n anzahl zu wählender linien # x position der stangen auswählen
    # points = pick_points(img, 4)
    # H = get_H(img)

    img_plot_messpunkte_gray = np.array([[]])
    if setup.show_messpunkte_img_on:
        setup.img_plot_messpunkte_gray = img.copy()
        if setup.yolo_on:
            x_c, y_c, w, h = ball_pos  # YOLO-Format
            x_min = int(x_c - w / 2)
            y_min = int(y_c - h / 2)
            x_max = int(x_c + w / 2)
            y_max = int(y_c + h / 2)

            cv2.rectangle(img_plot_messpunkte_gray, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    for idx_stange, name_stange in enumerate(setup.stangen_namen_arr):
        if setup.yolo_on and (len(marker_pos) == 5):
            pos_t_pixel = marker_pos[
                idx_stange, 1]  # in Pixel
        else:
            pos_t_pixel = 0
        # pos_t_pixel = round(- (pos_t[idx_stange].item() / 0.7659 * 1000) + 540) # TODO
        angle_mess, angle_gray, angle_gray_cut, phase_1, translation_corr, translation_corr_interpoliert = CV_stange(
            img, pos_t_pixel,
            setup.x_lines[idx_stange], idx_stange,
            img_plot_messpunkte_gray)
        if setup.plot_on:
            setup.messwerte_stangen[name_stange]["angle_mess"].append(angle_mess)
            setup.messwerte_stangen[name_stange]["angle_gray"].append(angle_gray)
            setup.messwerte_stangen[name_stange]["angle_gray_cut"].append(angle_gray_cut)
            setup.messwerte_stangen[name_stange]["trans_mess"].append(
                pos_t_pixel)
            setup.messwerte_stangen[name_stange]["translation_corr_interpoliert"].append(translation_corr_interpoliert)
            setup.messwerte_stangen[name_stange]["time"].append(timestamp_img)
    if setup.show_messpunkte_img_on:
        if setup.count_img_messpunkte == 10:  # nur jedes 10 bild wird angezeigt
            show_img(img_plot_messpunkte_gray, 'messpunkte graycode')
            if setup.save_img_messpunkte:
                setup.img_messpunkte_list.append(img_plot_messpunkte_gray)
            cv2.waitKey(1)
            setup.count_img_messpunkte = 0
            setup.count_show_angle += 1
    setup.count_img_messpunkte += 1



def CV_stange(
        img,
        pos_t,
        x_line,
        idx_stange,
        img_plot_messpunkte_gray):
    # Line entlang stangenmitte
    line = img[:,
           x_line - setup.line_width // 2: x_line + setup.line_width // 2]
    line_mean = np.mean(line, axis=1)  # horizontal mitteln

    # Rotation und translation bestimmen
    angle_gray_cut, angle_gray, phase, angle_mess, translation_corr, translation_corr_interpoliert = cv_rot_trans(
        line_mean, pos_t, img, x_line, idx_stange, img_plot_messpunkte_gray)

    angle_gray_corrected = 360 - angle_gray
    angle_gray_cut_corrected = 360 - angle_gray_cut
    phase_corrected = phase
    angle_mess_corrected = np.mod(angle_mess - 307, 360)
    # TODO für jede stage Offsetkorrektur
    return angle_mess_corrected, angle_gray_corrected, angle_gray_cut_corrected, phase_corrected, translation_corr, translation_corr_interpoliert


def cv_rot_trans(
        line,
        y_trans,
        img,
        x_line,
        idx_stange,
        img_plot_messpunkte_gray):
    # Translationsbestimmung über Kreuzkorrelation
    if corr_on:
        global ref_marker
        translation_corr, translation_corr_interpoliert = find_barcode(line, ref_marker)
        if use_corr_on:
            if corr_interpolation_on:
                y_trans = translation_corr_interpoliert + o_c
            else:
                y_trans = translation_corr + o_c
    else:
        translation_corr = 0
        translation_corr_interpoliert = 0

    # Rotationsbestimmung über Graycode
    o_m = o_m_list_mid[idx_stange]
    s_m = s_m_all
    gray_code = 0
    # Auslesepunkt weißer und schwarzer streifen
    idx_min = int(round(y_trans + o_m - 3 * s_m))
    idx_max = int(round(y_trans + o_m + 3 * s_m))

    val_min = line[idx_min]
    val_max = line[idx_max]  # TODO kann out of bounds werden, wenn translation falsch

    threshhold = (val_min + val_max) / 2
    if show_messpunkte_img_on:
        cv2.circle(img_plot_messpunkte_gray, (x_line, int(round(y_trans))), 2, (255, 255, 255), 3)
        cv2.circle(img_plot_messpunkte_gray, (x_line, idx_min), 2, (0, 255, 255), 3)
        cv2.circle(img_plot_messpunkte_gray, (x_line, idx_max), 2, (0, 0, 0), 3)
        cv2.line(img_plot_messpunkte_gray, (x_line, 0), (x_line, img_plot_messpunkte_gray.shape[0]), (0, 0, 255), 1)
    # Schleife über auslesepunkte des Rottionsmarkers
    for i in range(1, n_ph + 1):
        idx_punkt = int(round(y_trans + o_m + (i - 3) * s_m))
        value = line[idx_punkt]
        if value >= threshhold:
            # graycode neues bit hinzufügen
            gray_code = (gray_code << 1) | 0
            if show_messpunkte_img_on:
                cv2.circle(img_plot_messpunkte_gray, (x_line, idx_punkt), 2, (255, 255, 255), 2)
        else:
            # graycode neues bit hinzufügen
            gray_code = (gray_code << 1) | 1
            if show_messpunkte_img_on:
                cv2.circle(img_plot_messpunkte_gray, (x_line, idx_punkt), 2, (0, 0, 0), 2)
    # Fenster für Phasenverschiebung über DFT
    line_hor_1 = img[int(round(y_trans + o_m + n_ph * s_m - 3 * s_m)) - d_y_phasenmessung:int(
        round(y_trans + o_m + n_ph * s_m - 3 * s_m) + d_y_phasenmessung),
                 x_line - d_x_phasenmessung:x_line + d_x_phasenmessung]

    if show_barcode_on:
        scale = 10
        cv2.imshow('phasenmessung', cv2.resize(line_hor_1, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))

    line_hor_mean_1 = np.mean(line_hor_1, axis=0)
    phase_main_frequenz_1 = phase_of_main_frequenz(line_hor_mean_1, 1 / T_s_1)

    # Ergebnis von graycode und Phasenverschiebung kombinieren
    angle_final, phase_scaled = combine_angle_gray_phase_v4(gray_code, phase_main_frequenz_1)

    # 3 bit graycode
    gray_code_cut = gray_code >> 2

    return decode_grycode(gray_code_cut) / (2 ** (n_ph - 2)) * 360, decode_grycode(gray_code) / (2 ** (
        n_ph)) * 360, phase_main_frequenz_1, angle_final, translation_corr, translation_corr_interpoliert  # , angle_vernier_2

"""
    AB JETZT WICHTIGE HILFSFUNKTIONEN
"""


# Position Translationsmarker entlang line finden über Kreuzkorrelation
def find_barcode(line, barcode_pattern):
    # Z-Score Normierung
    line_norm = (line - np.mean(line)) / np.std(line)
    pattern_norm = (barcode_pattern - np.mean(barcode_pattern)) / np.std(barcode_pattern)

    # Kreuzkorrelation berechnen
    corr = np.correlate(line_norm, pattern_norm, mode='valid')

    # Höchsten Korrelationswert finden
    pos = np.argmax(corr)
    max_corr = corr[pos]

    # Interpolation
    # Parabel
    if 0 < pos < len(corr) - 1:
        y_left = corr[pos - 1]
        y_mid = corr[pos]
        y_right = corr[pos + 1]

        # Parabelinterpolation
        nenner = 2 * (y_left - 2 * y_mid + y_right)
        if nenner != 0:
            delta = (y_left - y_right) / nenner
        else:
            delta = 0.0  # Falls Peak flach ist
        pos_int = pos + delta
    else:
        pos_int = pos  # Kein Interpolieren möglich am Rand

    if plot_corr_on:
        # Plots
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

        # Pixelreihe
        ax1.plot(line_norm, label='Pixelreihe')
        ax1.set_title('Normierte Pixelreihe')
        ax1.legend()
        ax1.grid(True)

        # Kreuzkorrelation
        ax2.plot(corr, label='Korrelation')
        ax2.set_title('Kreuzkorrelation')

        # Höchsten Korrelationswert markieren
        ax2.axvline(pos, color='red', linestyle='--', label=f'Max bei {pos}')
        ax2.plot(pos, max_corr, 'ro')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

    return pos, pos_int

"""
    UNGENUTZT
"""
# Phasenverschiebung über DFT bestimmen
# wenn Pixelbreite w von Muster (breite ein weißer und ein schwarzer streifen) bekannt -> f = 1/w
# wenn k aus FFT -> f = k/N
# N ist breite des auschnitttes in pixel
def phase_of_main_frequenz(line, f):
    line_ac = line - line.mean() # Gleichanteil entfernen
    window = triang(len(line_ac)) # Fensterfunktion
    line_window = line_ac * window
    n = np.arange(len(line_ac))
    dft_f = np.dot(line_window, np.exp(-2j * np.pi * f * n)) # DFT
    phase_f = np.angle(dft_f) # Phase aus DFT
    shift_f = (- phase_f) / (2 * np.pi * f)
    return systematic_shift_correction_cos(shift_f, f)

def systematic_shift_correction_cos(shift, f):
    shift_mod = np.mod(shift, 1/f) # auf gewünschten bereich wrappen
    corrected = shift_mod + 0.3 * math.cos(2 * np.pi * f * shift_mod * f + 1) # Korrektur des Systematischen fehlers der DFT
    return corrected

# Graycode in Binärzahl umrechnen (von Wikipedia)
def decode_grycode(gray_code):
    res  = gray_code
    mask = gray_code  # Die Bitmaske ist der Gray-Code res mit einer Rechtsverschiebung der Bits

    while (mask):           # Solange nicht alle gesetzten Bits nach rechts verschoben sind und der Wert ungleich 0 ist ...
        mask >>= 1          # Rechtsverschiebung um 1 Bit
        res  ^= mask        # Exklusives Oder mit der Bitmaske
    return res

# Kombiniert Ergebnis von Graycode mit Ergebnis der Phasenverschiebung (DFT)
def combine_angle_gray_phase_v4(gray_code, phase):
    gray_code_cut = gray_code >> 2 # 3 bit Graycode
    angle_gray_cut = decode_grycode(gray_code_cut) / (2 ** n_b) * 360 # Skalierung
    angle_gray = decode_grycode(gray_code) / (2 ** n_ph) * 360 # Skalierung

    phase_shift = phase + 3.7197203970856743 # korrektur verschiebung der Phase
    phase_wraped = wrap_to(phase_shift, -8, 8) # wrap auf gewünschten wertebereich
    phase_scaled = phase_wraped / 8 * 45 / 2  # skalierung phase

    # Korrektur falls winkel 45 grad zu groß ist
    correction_term = phase_scaled + (360 - angle_gray_cut) - (360 - angle_gray)
    angle_combined = phase_scaled + (360 - angle_gray_cut)
    phase_corrected = phase_scaled
    if (correction_term > 5):
        angle_combined -= 45
        phase_corrected -= 45

    if (angle_combined - (360 - angle_gray) > 5):
        angle_combined -= 45
        phase_corrected -= 45

    return angle_combined, phase_corrected

#TODO nicht rekursiv?
def wrap_to(val, min, max):
    range = max - min
    if val > max:
        return wrap_to(val - range, min, max)
    elif val < min:
        return wrap_to(val + range, min, max)
    else:
        return val








"""Block 3: State Estimation (rotation + translation per rod)

Design goal
-----------
Your thesis should not be forced to fully refactor the legacy CV. Therefore
this file implements a *thin adapter*:
- It imports the legacy module (CV_statedetection.py) from a configured legacy
  directory.
- It sets only the required globals (if you provide overrides).
- It reuses the legacy per-rod function `CV_stange(...)` for the actual math.

This lets you document a clean architecture (Block 1-4) while still using the
proven legacy implementation for the core estimation.

Datatypes
---------
- Input image: numpy.ndarray (OpenCV image, usually grayscale)
- Output: dict[str, RodMeasurement]

Requirements
------------
- The legacy directory must contain CV_statedetection.py (and its dependencies,
  e.g. cv_functions.py).

Minimal configuration you typically need
---------------------------------------
- stangen_namen_arr: list[str]
- x_lines: list[int] aligned with stangen_namen_arr

Optional overrides (legacy globals)
----------------------------------
- corr_on, use_corr_on, corr_interpolation_on
- ref_marker, o_c
- line_width, o_m_list_mid, s_m_all, n_ph, n_b, T_s_1, d_x_phasenmessung, d_y_phasenmessung
"""
#
# from __future__ import annotations
#
# import importlib
# import sys
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Dict, Optional
#
# import numpy as np
#
#
# @dataclass(frozen=True)
# class RodMeasurement:
#     rod_name: str
#     timestamp: float
#     angle_mess_deg: float
#     angle_gray_deg: float
#     angle_gray_cut_deg: float
#     phase: float
#     translation_corr: float
#     translation_corr_interpolated: float
#
#
# class LegacyStateEstimator:
#     """Adapter around the legacy CV implementation (CV_statedetection).
#
#     Notes
#     -----
#     - The legacy module is stateful (globals). This adapter keeps that contained.
#     - You can set overrides via `configure(...)` *once* before running.
#     """
#
#     def __init__(
#         self,
#         legacy_dir: str | Path,
#         module_name: str = "CV_statedetection",
#     ) -> None:
#         self.legacy_dir = Path(legacy_dir)
#         self.module_name = module_name
#         self._mod = None
#
#     def load(self) -> None:
#         if not self.legacy_dir.exists():
#             raise FileNotFoundError(f"Legacy directory not found: {self.legacy_dir}")
#
#         # Ensure the legacy dir is importable
#         legacy_str = str(self.legacy_dir.resolve())
#         if legacy_str not in sys.path:
#             sys.path.insert(0, legacy_str)
#
#         self._mod = importlib.import_module(self.module_name)
#
#     @property
#     def mod(self):
#         if self._mod is None:
#             raise RuntimeError("Legacy module not loaded. Call load() first.")
#         return self._mod
#
#     def configure(self, overrides: Dict[str, Any]) -> None:
#         """Set selected globals inside the legacy module."""
#         m = self.mod
#         for k, v in overrides.items():
#             setattr(m, k, v)
#
#     def estimate_frame(self, img: np.ndarray, timestamp: float) -> Dict[str, RodMeasurement]:
#         """Estimate measurements for all rods using legacy CV_stange."""
#         m = self.mod
#
#         # Required globals
#         stangen_namen_arr = getattr(m, "stangen_namen_arr", None)
#         x_lines = getattr(m, "x_lines", None)
#         n_detected_rods = getattr(m, "n_detected_rods", None)
#
#         if stangen_namen_arr is None or x_lines is None:
#             raise RuntimeError(
#                 "Legacy globals stangen_namen_arr and x_lines must be defined. "
#                 "Provide them via configure(...)."
#             )
#
#         # Normalize / basic validation
#         names = list(stangen_namen_arr)
#         xs = list(x_lines)
#         if len(names) != len(xs):
#             raise ValueError(f"len(stangen_namen_arr)={len(names)} must equal len(x_lines)={len(xs)}")
#         if n_detected_rods is not None and len(names) != int(n_detected_rods):
#             # Not fatal, but worth being explicit
#             pass
#
#         # Ensure grayscale for the legacy functions if needed
#         if img.ndim == 3 and img.shape[2] in (3, 4):
#             # Avoid OpenCV dependency here; legacy uses cv2 but conversion can be done by user in mapping.
#             # Fallback: average.
#             img_use = (img[..., :3].mean(axis=2)).astype(img.dtype)
#         else:
#             img_use = img
#
#         # Legacy expects an image to draw debug points into; keep empty unless user enables.
#         img_plot = np.array([[]])
#         results: Dict[str, RodMeasurement] = {}
#
#         for idx, rod_name in enumerate(names):
#             pos_t_pixel = 0  # legacy: if YOLO disabled
#
#             angle_mess, angle_gray, angle_gray_cut, phase, t_corr, t_corr_i = m.CV_stange(
#                 img_use, pos_t_pixel, int(xs[idx]), idx, img_plot
#             )
#
#             results[str(rod_name)] = RodMeasurement(
#                 rod_name=str(rod_name),
#                 timestamp=float(timestamp),
#                 angle_mess_deg=float(angle_mess),
#                 angle_gray_deg=float(angle_gray),
#                 angle_gray_cut_deg=float(angle_gray_cut),
#                 phase=float(phase),
#                 translation_corr=float(t_corr),
#                 translation_corr_interpolated=float(t_corr_i),
#             )
#
#         return results