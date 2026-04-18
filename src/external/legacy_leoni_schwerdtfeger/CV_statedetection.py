import threading
import pypylon.pylon as py
import numpy as np
import matplotlib.pyplot as plt
import traceback
import time
import random
import os
import cv2
import cProfile
import torch
from datetime import datetime
import csv
# from scipy.signal import triang
import math

# meine funktionen
from cv_functions import *
# from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import ObjectDetector


# ==== Einstellungen CV ====

use_cam_on = False  # nimmt neue bilder über die kamera auf, wenn false: verwendet gespeicherte bilder

# Translations Mess Methode wählen (Kreuzkorrelation oder Yolo)
use_corr_on = True  # wenn true muss auch corr_on true gesetzt werden, entsprechend für yolo
# Translations Messmethoden aktivieren
yolo_on = False
if yolo_on:
    from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector import \
        ObjectDetector
corr_on = True
corr_interpolation_on = True

# interpolationsmethode für Bildtransformation (Mapping)
# False: Nächste-Nachbar-Interpolation
# True: Lineare Interpolation
linear_interpolation_on = True

object_detection = {
    'model': 'yolov11',
    'checkpoint': 'utilities/system_interfaces/foosball/detection_models/Yolo11n_V3.pt',
    'object_classes': [0, 1],  # classes to look for  0: Marker, 1: Ball
    'objects': {
        '0': {
            'name': 'marker',
            # 'height': 0.075
        },
        '1': {
            'name': 'ball',
            # 'height': 0.01725,
        }
    },
    'save_results': False,
    'save_path': 'utilities/system_interfaces/foosball/capture/'
}

observable_rods = {
    "Keeper_B": 1,
    "Defense_B": 2,
    "Offense_W": 3,
    "Mid_B": 5,
    "Mid_W": 5,
    "Offense_B": 3,
    "Defense_W": 2,
    "Keeper_W": 1
}

# Anzahl Stangen mit Markern die im bild zu sehen sind
n_detected_rods = 5

if yolo_on:
    detector = ObjectDetector(None, object_detection, "cuda:0")

# ==== Einstellungen Output ====

# Plot einschalten
plot_on = True # Rotations und translation über zeit
plot_corr_on = False # plot der korrelation, für jedes bild und jede stange im bild

# ergebnisse in csv datei speichern
save_messergebnisse = True  # wenn True muss auch plot_on true sein

# nur für Yolo:
show_ball_pos = False # BB von einem ball anzeigen
show_all_balls = False # BB von allen Bällen anzeigen

# Bilder speichern
img_list_on = True # liste aller Bilder
if img_list_on:
    img_list = []
save_img = False # True # wenn true muss auch img_list_on true sein
save_img_messpunkte = False # speichert zusätzlich jedes bild mit auslesepunkten des rotationsmarkers
if save_img_messpunkte:
    img_messpunkte_list = []
save_img_in_loop = False # Bilder direkt im grabbing-Loop speichern (nicht in liste zwischenspeichern)
img_counter = 0

# Live Video mit Markierung der Auslesepunlte des Gray-Codes
show_messpunkte_img_on = False #True  # kostet ca 0.5 ms #TODO

# Zeigt Auschnitt des Barcodes, der zur bestimmung der Phase verwendet wird
show_barcode_on = False

# Bilddarstellung - show_img(img, name = " ")
scale = 0.75 #0.5  # Größe
gamma = 1  # 0.3 # Hellikeit < 1 heller, > 1 dunkler

# ==== Einstellungen Kamera ====
cam_px_width = 1432 # Auflösung Kamera
cam_px_height = 900 # Auflösung Kamera

# ==== Debug Parameter ====

debug_on = False # True
t_diff_list = []
img_timestamp_list = []
sleep_time_list = []

# ==== Parameter CV Tischkicker ====

stangen_namen_arr = ["Keeper_W",
                     # "Defense_W",
                     "Offense_B",
                     # "Mid_W",
                     "Mid_B",
                     # "Offense_W",
                     "Defense_B",
                     "Keeper_B",
                     ]

# Messwerte für CSV
messwerte_namen_arr = [#"angle_true",
                       "angle_mess",
                       #"angle_vernier",
                       "angle_gray",
                       "angle_gray_cut",
                       #"phase_1",
                       #"phase_2",
                       "trans_mess",
                       #"translation_corr",
                       "translation_corr_interpoliert",
                       "time"]

messwerte_stangen = {name: {messwerte: [] for messwerte in messwerte_namen_arr} for name in
                     stangen_namen_arr} # Array in dem für jede stange jeweils ein Array für alle messwerte liegt

# Marker referenz für Kreuzkorrelation (Referenzsignal)
ref_marker = np.array(
    [17.875, 18.25, 22.375, 33.375, 53.75, 76.5, 84.75, 87.5, 80.375, 55., 21.875, 18., 22., 29.875, 49., 74.5, 85.625,
     88.375, 88.5, 89.25, 89.625, 89.75, 89.5, 89.625, 89.625, 89.125, 89., 88.875, 88.5, 88.375, 88.875, 89., 88.875,
     86.875, 73.25, 38.875, 20.875, 21.25, 26.625, 39.875, 66.25, 82., 87.625, 87.75, 77.25, 39.125, 18.25, 21.875,
     25.875, 33.375, 61.625, 83.125, 89.375, 87.875, 82.25, 51.625, 14.875, 17.125, 18.625, 19.875, 19.25, 18.375,
     18.875, 22.75, 31.5, 51.5, 78.625, 85.5, 89.5, 89.25, 89.875, 90.25, 89.75, 88., 82., 57., 28.5, 27., 38.375])

# X-Position der einzelnen Stangen (Mittelline der Stange) Reihenfolge wie stangen_namen_arr
x_lines = [137,469,801,1133,1299] # [132, 466, 800, 1128, 1296]

line_width = 10 # breite über die gemittelt wird (zur bestimmung der pixelreihe entlang stangenmitte)

# Parameter Graycode
# y offset zwischen mittelpunkt translations- und Rotationsmarker
o_m_list_mid = [230, 105 + 43.75, 94 + 43.75, 78 + 43.75, 106 + 43.75]

# Halbe Höhe Translations Marker (Offset Korrelationsmessug)
o_c = 40

n_b = 3  # number of graycode bits
n_ph = 5  # Bit das für phasenbestimmung verwendet wird

# höhe bits des Graycodes im bild [px]
s_m_all = 13

d_y_phasenmessung = 3  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in y richtung
d_x_phasenmessung = 20  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in x richtung

T_s_1 = 16  # Signalperiode des musters des 5. bits des graxcode in px (benötigt für bestimmung der Phasenverschiebung)

# ==== Parameter Kamera Kalibrierung ====
# bestimmt wie in https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html

# intrinsische Matrix
mtx = np.array(
    [[1195.287996083488, 0.0, 714.1160675128059], [0.0, 1195.3607722975166, 465.0606195428611], [0.0, 0.0, 1.0]],
    dtype=np.float64)
# Parameter Distortion
dist = np.array(
    [[-0.24721346511426412, 0.14014957771500655, -0.0002843665058669291, -0.0001597320820197571, -0.05951195266838708]],
    dtype=np.float64)

# angepasste Matrix
h, w = cam_px_height, cam_px_width
camera_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))

# Precomputed Map zur Zeitoptimierung
map1, map2 = cv2.initUndistortRectifyMap(mtx,
                                         dist,
                                         None,
                                         camera_mtx,
                                         (w, h),
                                         cv2.CV_32FC1)  # cv2.CV_32FC1 -> map 1 & 2 -> x, y Koordinaten in float 32 -> für kombination mit Homographie

# Homographie
H = np.array([
    [
      1.0103852289008366,
      0.0161868116458774,
      -13.812522390606574
    ],
    [
      -0.0045825379981012755,
      1.0181429659739276,
      -0.477196752828265
    ],
    [
      -5.334735737021273e-06,
      2.1828727271772883e-05,
      1.0
    ]
  ], dtype=np.float64)
#H = np.array([[1.02245593e+00, 1.88124298e-02, -1.56993272e+01],
#              [1.85308898e-03, 1.02371112e+00, -4.03306145e+00],
#              [2.25162696e-06, 2.43380579e-05, 1.00000000e+00]], dtype=np.float64)

xx, yy = np.meshgrid(np.arange(w), np.arange(h))
dst_coords = np.stack([xx, yy, np.ones_like(xx)], axis=-1)  # in homogenen Koordinaten

H_inv = np.linalg.inv(H)
src_coords_calibrated = dst_coords @ H_inv.T
src_coords_calibrated[..., 0] /= src_coords_calibrated[..., 2]
src_coords_calibrated[..., 1] /= src_coords_calibrated[..., 2]

map1_combined = cv2.remap(map1, src_coords_calibrated[..., 0].astype(np.float32),
                          src_coords_calibrated[..., 1].astype(np.float32), cv2.INTER_LINEAR)
map2_combined = cv2.remap(map2, src_coords_calibrated[..., 0].astype(np.float32),
                          src_coords_calibrated[..., 1].astype(np.float32), cv2.INTER_LINEAR)

if linear_interpolation_on:
    map_combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.float32)
else:
    map_combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.int16)

# ==== Konfiguration Kamera ====

fps = 250
# save_dir = r""# r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\test_cv\2026-02-02_09-46-28\img" # r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-02_09-46-28\cv_auswertung\img" #r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\img" # TODO
# save_dir_messpunkte = r""# r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\test_cv\2026-02-02_09-46-28\img\messpunkte" # r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-02_09-46-28\cv_auswertung\img_messpunkte" # r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\img_messpunkte" # TODO
save_dir = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_007\pngs\2026-02-12_17-44-31\raw_frames_png"
save_dir_messpunkte =  r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_007\pngs\2026-02-12_17-44-31\raw_frames_png"


frame = 0
t_last = time.perf_counter()


def init_camera(cam):
    cam.Open()

    # to get consistant results it is always good to start from "power-on" state
    cam.UserSetSelector.Value = "Default"
    cam.UserSetLoad.Execute()

    cam.ExposureTime.Value = 3500  # Belichtungszeit in Mikrosekunden TODO

    cam.AcquisitionFrameRateEnable.Value = True
    cam.AcquisitionFrameRate.Value = fps
    cam.PixelFormat.Value = 'Mono8' # bildformat für übertragung an pc 'BayerRG8' # 'RGB8' # 'Mono8'

    # RIO Kamera setzten
    cam.Width.Value = 1432
    cam.Height.Value = 900
    cam.OffsetX.Value = 24
    cam.OffsetY.Value = 96

# Klasse, die auf Ergebnisse der Kamera reagiert
class ImageHandler(py.ImageEventHandler):
    def __init__(self):
        super().__init__() # ruft Konstruktor der Pylon-Basisklasse auf
        self.img = None # erzeugt Variable zum Speichern von BIldern
        self.lock = threading.Lock() # Sperre, um gleichzeitige Zugriffe von verschiedenen Threads zu verhindern
        self.new_image = False # wird true gesetzt sobald neues bild verfügbar ist # Flag, das anzeigt, ob neues ungelesenes Bild bereitsteht
        self.exposure_start = 0 #Speichert Zeitstempel des letzten verarbeiteten Bildes

    def OnImageGrabbed(self, camera, grabResult):
        """ we get called on every image
            !! this code is run in a pylon thread context
            always wrap your code in the try .. except to capture
            errors inside the grabbing as this can't be properly reported from
            the background thread to the foreground python code
        """
        # Methode wird automatisch aufgerufen, sobald Kamera ein Bild rertig belichtet hat
        try:
            if grabResult.GrabSucceeded(): #Prüft ob Bild fehlerfrei von Kamera übertragen
                with self.lock: #Sperrt Zugriff für andere Threads während die Daten kopiert werden
                    exposure_start_now = grabResult.TimeStamp # hardware-Zeitstempeö der aktuellen Belichtung
                    if exposure_start_now != self.exposure_start: #prüft, ob es sich wirklich um ein neues Bild handelt
                        # check image contents
                        self.img = grabResult.Array #kopiert Pixel-DAten des Bildes in die Variable self.img
                        self.new_image = True # markiert, dass Pixeldaten zur Verarbeitung bereit liegen
                        self.exposure_start = exposure_start_now #aktualisiert Zeitsempel für den nächsten Vergleich
                        self.timestamp = grabResult.TimeStamp #speichert Zeitstempel für die spätere Auswertung im Hauptthread
        except Exception as e:
            traceback.print_exc() #Fehlermeldung, falls was schiefgelaufen ist

def BackGroundLoopSample():
    # Hauptschleife für die Bidlaufnahme und -verarbeitung
    global frame, save_dir, t_last, t_diff_list, img_timestamp_list, sleep_time_list, img_counter #deklariert globale Variablen, die innerhalb der Funktion genutzt oder verändert werden
    if img_list_on:
        global img_list #macht die Liste für die Bildspeicherung global und verfügbar, falls aktiviert
    handler = ImageHandler() #erzeugt Instanz des oben definierten Handlers
    # register with the pylon loop
    cam.RegisterImageEventHandler(handler, py.RegistrationMode_ReplaceAll, py.Cleanup_None) #registriert den HAndler bei der Kamera, damit "OnImageGrabbed" aufgerufen wird

    # cam.StartGrabbingMax( 100, py.GrabStrategy_LatestImages, py.GrabLoop_ProvidedByInstantCamera) # fetch n images with background loop
    cam.StartGrabbing(py.GrabStrategy_LatestImages, py.GrabLoop_ProvidedByInstantCamera) # startet grabbing bis abbruch # startet kontinuierlichen Aufnahmeprozess der Kamera im Hintergrund
    threading.Thread(target=stop_grabbing, args=(cam,), daemon=True).start() # thread um Messung über enter zu beenden #starten separaten Thread, der auf die Enter-Taste wartet, um die Messung zu stoppen

    try: #startet Hauptblock für die Verarbeitungsschleifen
        while cam.IsGrabbing(): # läuft so lange, wie die Kamera im AUfnahmemodus ist
            start_time = time.perf_counter() # hält den exakten Startzeitpunkt dieses Schleifenduchlaufs fest
            with handler.lock: #sperrt Zugriff, um sicher auf die Daten des Hintergrund-Threads zuzugreifen (handler. = ImageHandler(), l.284
                if handler.new_image: #prüft, ob Handler nSEIT DEM LETZTEN DURCHLAUF ein neues Bild empfangen hat
                    # Debug Timestamps
                    if debug_on:
                        t_now = time.perf_counter() #nimmt die aktuelle Zeit für Debugging-Zwecke auf
                        t_diff = t_now - t_last # Zykluszeit zwischen dem letzten und dem aktuellen Bild
                        t_last = t_now #aktuelle Zeit für nächsten Durchlauf
                        t_diff_list.append(t_diff) #fügt ZyklusZEIT zur Liste für spätere Analyse hinzu

                    # ==== Grab image ====
                    img_mono_raw = handler.img #holt rohen Pixeldaten aus dem HAndler ab

                    timestamp_img = handler.timestamp #kopiert den Hardware-ZEitstempel des aktuellen Bildes
                    if debug_on:
                        img_timestamp_list.append(timestamp_img) # speichert hardware-zeitstempel in globaler Liste

                    # ==== Mapping ====
                    # H neu bestimmen: TODO
                    # img_mono = cv2.remap(img_mono_raw, map1, map2, cv2.INTER_LINEAR)
                    # get_H(img_mono)

                    # Kombinierte Transformation Kamera-Kalibrierung + Homographie
                    if linear_interpolation_on:
                        img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
                        # emtzerrt das Bild mit linearer INterpolation
                    else:
                        img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)
                        # entzerrt das Bild mit der SCHNELLEREN Nearest-Neighbor Methode
                    # IMG_MONO WIRD WIRKLICH NUR BENUTZT, WENN ES NICHT DIREKT GESPEICHERT WIRD!! Wird dann in run_cv() benutzt

                    # Bild direkt speichern WÄHREND der schleife
                    if save_img_in_loop:
                        img_rgb = cv2.cvtColor(img_mono_raw, cv2.COLOR_BAYER_RG2RGB)
                        # wandelt das Bayer-Rohbild in ein Farbbild um
                        if linear_interpolation_on:
                            img_rgb = cv2.remap(img_rgb, map1_combined, map2_combined, cv2.INTER_LINEAR)
                        else:
                            img_rgb = cv2.remap(img_rgb, map1_combined, map2_combined, cv2.INTER_NEAREST)

                        pfad = r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger"
                        name_img_sve = f"img_{img_counter}.png"
                        cv2.imwrite(os.path.join(pfad, name_img_sve), img_rgb) #schreibt das Bild auf Festplatte
                        img_counter += 1 # counter wird benutzt, damit nicht "auffällt", wenn frames gedropped wurden. Sonst hätte man ja auch frame-index nutzen können
                        # DIESE BILDER WERDEN NICHT GLEICHZEITIG AUCH BILD-VERARBEITET!!! (nur remapped)

                    # ==== CV für ein Bild ====
                    run_cv(img_mono, timestamp_img) # eigentliche Bildverarbeitungs-Logik (YOLO, Graycode)

                    if img_list_on:
                        img_list.append(img_mono_raw) # hier werden die ROHBILDER dann in Liste gespeichert!! Nicht das bereits gemappte Bild!!

                    handler.new_image = False # setzt das Flag zurück, damit auf das nächste Bild gewartet wird

                    # berechnet wie lange die bisherige Verarbeitung gedauert hat
                    # TODO ist das überhaupt nötig?? Reicht handler.new_image?
                    dif_time = time.perf_counter() - start_time
                    if dif_time < 1 / fps: # prüft ob noch Zeit bis zur Ziel-Framerate übrig ist
                        sleep_time = 1 / fps - dif_time # berechnet die genauer Dauer, die gewartet werden muss
                        # time.sleep(dif_time)
                        # time.sleep(sleep_time)
                        perf_sleep(sleep_time) # pausiert das Programm präzise, um die gewünschte FPS einzuhalten
                        sleep_time_list.append(sleep_time) # protokolliert die Wartezeit
                    else:
                        sleep_time_list.append(0) # protokolliert Null, falls Verarbeitung bereits zu lange dauert
    finally:
        cam.StopGrabbing()
        cam.DeregisterImageEventHandler(handler)

    return 0

def CV_stange(img, pos_t, x_line, idx_stange, img_plot_messpunkte_gray):
    # Line entlang stangenmitte
    line = img[:,
           x_line - line_width // 2: x_line + line_width // 2]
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

# [bosnakFastReliableAlternative2020]
# o_m = 0 # offset distance between the origin of the marker sequence M and the origin of the angular pattern (cameraposition dependen -> calibration needed)
# n_b = 5 # number of decoded bits
# s_m = 0 # spacing between bit spaces in pixel (cameraposition dependen -> calibration needed)
# nach definition der Line einer Stange -> subset of line data Bm ⊂ Lm is extracted from Lm(j) for j = pm + Om, . . . , pm + Om + Nb · Sm
# find min & max of grayscale from sampeled data in Bm, Tmin = min {30, Bm} and Tmax = max {100, Bm}
# adaptive binarization using the threshold (Tmin + Tmax)/2
# result sampled from Bm in the center of each bit space at i = 3Sm/2, 5Sm/2, . . . , (Nb + 0.5)Sm and the sample’s grayscale value (B(i)) is binarized to obtain the binary code value Cm
# absolute angular position αlpha_m is then obtained using the look-up table for the Gray code decoder (decoding table is provided in Table 2).
def cv_rot_trans(line, y_trans, img, x_line, idx_stange, img_plot_messpunkte_gray):
    # Translationsbestimmung über Kreuzkorrelation
    if corr_on:
        global ref_marker
        translation_corr, translation_corr_interpoliert = find_barcode(line, ref_marker)  # wird in Bildkoordinate eingebettet
        if use_corr_on:
            if corr_interpolation_on:
                # Transl. im rectifiede image!!, Einheit: [Pixel]
                y_trans = translation_corr_interpoliert + o_c  # o_c ist konst. Pixel-Offset, Bezug auf Marker-Mitte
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

# Erstellt plots der Ergebnisse
def plot_angle(name_stange):
    global stangen_namen_arr, messwerte_stangen, messwerte_stangen
    angle_mess = np.array(messwerte_stangen[name_stange]["angle_mess"])
    angle_gray = np.array(messwerte_stangen[name_stange]["angle_gray"])
    angle_gray_cut = np.array(messwerte_stangen[name_stange]["angle_gray_cut"])
    trans_mess = np.array(messwerte_stangen[name_stange]["trans_mess"])
    translation_corr_interpoliert = np.array(messwerte_stangen[name_stange]["translation_corr_interpoliert"])

    fig, (ax3, ax1) = plt.subplots(2, 1)

    ax1.plot(angle_gray, label="angle_gray")
    ax1.plot(angle_gray_cut, label="angle_gray_cut")
    ax1.plot(angle_mess, label="angle_final")
    ax1.legend()
    ax1.grid(True)

    if yolo_on:
        ax3.plot(trans_mess, label="Translation Yolo")
    if corr_on:
        #ax3.plot(translation_corr, label="Translation Korrelation")
        ax3.plot(translation_corr_interpoliert, label="Translation Korrelation")
    # ax3.plot(1, label="test")
    ax3.legend()
    ax3.grid(True)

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

count_img_messpunkte = 0
count_show_angle = 0
show_angle = 0

# Bildverarbeitung von img
def run_cv(img, timestamp_img, img_bgr=None):
    global stangen_namen_arr, messwerte_stangen, count_img_messpunkte, count_show_angle, show_angle, n_detected_rods

    # ==== Ergebnisse YOLO ====
    if yolo_on:
        if img_bgr is None:
            # Fallback: falls nur Gray da ist -> zu 3-kanalig aufblasen
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        observation = detector.get_observation(img_bgr)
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
            if show_all_balls:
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
            idx_best_conf = sorted_marker_idx[:n_detected_rods]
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
    if show_messpunkte_img_on:
        img_plot_messpunkte_gray = img.copy()
        if yolo_on:
            x_c, y_c, w, h = ball_pos  # YOLO-Format
            x_min = int(x_c - w / 2)
            y_min = int(y_c - h / 2)
            x_max = int(x_c + w / 2)
            y_max = int(y_c + h / 2)

            cv2.rectangle(img_plot_messpunkte_gray, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    for idx_stange, name_stange in enumerate(stangen_namen_arr):
        if yolo_on and (len(marker_pos) == 5):
            pos_t_pixel = marker_pos[
                idx_stange, 1]  # in Pixel
        else:
            pos_t_pixel = 0
        # pos_t_pixel = round(- (pos_t[idx_stange].item() / 0.7659 * 1000) + 540) # TODO
        angle_mess, angle_gray, angle_gray_cut, phase_1, translation_corr, translation_corr_interpoliert = CV_stange(
            img, pos_t_pixel,
            x_lines[idx_stange], idx_stange,
            img_plot_messpunkte_gray)
        if plot_on:
            messwerte_stangen[name_stange]["angle_mess"].append(angle_mess)
            messwerte_stangen[name_stange]["angle_gray"].append(angle_gray)
            messwerte_stangen[name_stange]["angle_gray_cut"].append(angle_gray_cut)
            messwerte_stangen[name_stange]["trans_mess"].append(
                pos_t_pixel)
            messwerte_stangen[name_stange]["translation_corr_interpoliert"].append(translation_corr_interpoliert)
            messwerte_stangen[name_stange]["time"].append(timestamp_img)
    if show_messpunkte_img_on:
        if count_img_messpunkte == 10:  # nur jedes 10 bild wird angezeigt
            show_img(img_plot_messpunkte_gray, 'messpunkte graycode')
            if save_img_messpunkte:
                img_messpunkte_list.append(img_plot_messpunkte_gray)
            cv2.waitKey(1)
            count_img_messpunkte = 0
            count_show_angle += 1
    count_img_messpunkte += 1

# Funktion um H neu zu bestimmen
def get_H(img_mono):
    global cam_px_height, cam_px_width
    # Punkte als numpy-array float32
    points = pick_points(img_mono, 4)
    pts = np.array(points, dtype=np.float32)

    # Punkte sortieren
    sorted_y = pts[np.argsort(pts[:, 1])]
    top_pts = sorted_y[:2]
    bottom_pts = sorted_y[2:]
    pt_1, pt_2 = top_pts[np.argsort(top_pts[:, 0])]
    pt_3, pt_4 = bottom_pts[np.argsort(bottom_pts[:, 0])]

    pts = np.array([pt_1, pt_2, pt_3, pt_4], dtype=np.float32)

    # Breite
    width_unten = np.linalg.norm(pts[3] - pts[2])
    width_oben = np.linalg.norm(pts[1] - pts[0])
    maxWidth = int(max(width_unten, width_oben))

    # Höhe
    height_rechts = np.linalg.norm(pts[1] - pts[3])
    height_links = np.linalg.norm(pts[0] - pts[2])
    maxHeight = int(max(height_rechts, height_links))

    x0, y0 = pts[0]
    x1, y1 = pts[1]
    x2, y2 = pts[2]

    x = int(min(x0, x2))
    y = int(min(y0, y1))

    # Zielpunkte, auf die abgebildet werden soll
    dst = np.array(
        [[x + 0, y + 0], [x + maxWidth - 1, y + 0], [x + 0, y + maxHeight - 1], [x + maxWidth - 1, y + maxHeight - 1]],
        dtype=np.float32)

    H = cv2.getPerspectiveTransform(pts, dst)

    img_mono = cv2.warpPerspective(img_mono, H, (cam_px_width, cam_px_height))
    show_img(img_mono, "Mono_corrected")

    return H

# n punkte in img wähle
# def pick_points(img, n):
#     pos = []
#     scale = 0.75 # 0.5
#
#     # Callback-Funktion für Mausklicks
#     def onclick(event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN:
#             pos.append((x, y))
#             # punkte einzeichnen
#             cv2.circle(display_img, (x, y), radius=2, color=(0, 255, 0), thickness=2)
#             cv2.imshow("get_bitbreite_graycode", display_img)
#
#     display_img = cv2.resize(img.copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
#     cv2.imshow("get_bitbreite_graycode", bright)
#     cv2.setMouseCallback("get_bitbreite_graycode", onclick)
#
#     # Warten, bis n Linien ausgewählt wurden
#     while len(pos) < n:
#         cv2.waitKey(1)  # kleine Pause, um Events zu verarbeiten
#
#     cv2.destroyAllWindows()
#
#     return pos

def pick_points(img, n):
    """
    Zeigt das Bild auf 50% Größe und erlaubt dem Benutzer, n Punkte auszuwählen.
    Gibt eine Liste von (x, y)-Koordinaten im Originalbild zurück.
    """
    scale = 0.75 # 0.5
    h, w = img.shape[:2]
    img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
    points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n:
            orig_x = int(x / scale)
            orig_y = int(y / scale)
            points.append((orig_x, orig_y))
            cv2.circle(img_bright, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Pick points", img_bright)

    gamma = 0.3  # <1 = heller, >1 = dunkler
    look_up = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    img_bright = cv2.LUT(img_small, look_up)
    # 2
    cv2.imshow("Pick points", img_bright)
    cv2.setMouseCallback("Pick points", mouse_callback)

    while len(points) < n:
        cv2.waitKey(1)

    cv2.destroyAllWindows()
    return points

def show_img(img, name=" "):
    global scale, gamma
    h, w = img.shape[:2]
    img_scaled = cv2.resize(img, (int(w * scale), int(h * scale)))
    look_up = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    img_bright = cv2.LUT(img_scaled, look_up)
    cv2.imshow(name, img_bright)

# Position Translationsmarker entlang line finden über Kreuzkorrelation
def find_barcode(line, barcode_pattern):
    # Z-Score Normierung
    line_norm = (line - np.mean(line)) / np.std(line)
    pattern_norm = (barcode_pattern - np.mean(barcode_pattern)) / np.std(barcode_pattern)

    # Kreuzkorrelation berechnen
    corr = np.correlate(line_norm, pattern_norm, mode='valid')

    # Höchsten Korrelationswert finden
    pos = np.argmax(corr)  # int pixel-index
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
        pos_int = pos + delta  # subpixel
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

# Messergebnisse in csv datei speichern
def speichere_stangen_messwerte(stange_name, messwerte_stangen, messwerte_namen_arr):
    zeit_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dateiname = rf"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\test_cv\messwerte_{stange_name}_{zeit_str}.csv" #rf"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\messwerte_{stange_name}_{zeit_str}.csv" # TODO speicherort csv datei
    werte_dict = messwerte_stangen[stange_name]
    zeilen_anzahl = max(len(liste) for liste in werte_dict.values())

    with open(dateiname, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(messwerte_namen_arr) # Spaltennamen

        for i in range(zeilen_anzahl):
            row = []
            for messwert in messwerte_namen_arr:
                if i < len(werte_dict[messwert]):
                    row.append(werte_dict[messwert][i])
                else:
                    row.append("")
            writer.writerow(row)

# funktion zum beenden der Messung
def stop_grabbing(cam):
    input("Enter zum beenden")
    cam.StopGrabbing()

# statt live bilder der kamer werden hier gespeicherte bilder verwendet
def read_img(path):
    for datei in os.listdir(path):
        if datei.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):

            bildpfad = os.path.join(path, datei)

            img_bgr = cv2.imread(bildpfad)  # (H,W,3) BGR
            if img_bgr is None:
                print(f"Konnte Bild nicht lesen: {bildpfad}")
                continue

            if yolo_on:
                # img_mono_raw = cv2.imread(bildpfad)
                if linear_interpolation_on:
                    img_mono = cv2.remap(img_bgr, map_combined, None, cv2.INTER_LINEAR)
                else:
                    img_mono = cv2.remap(img_bgr, map_combined, None, cv2.INTER_NEAREST)
            else:
                img_mono_raw = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)   # (H,W)
                if linear_interpolation_on:
                    img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
                else:
                    img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)

            if yolo_on:
                run_cv(img_mono, 0, img_bgr=img_bgr)
            else:
                run_cv(img_mono, 0)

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

#TODO nicht rekursiv?
def wrap_to(val, min, max):
    range = max - min
    if val > max:
        return wrap_to(val - range, min, max)
    elif val < min:
        return wrap_to(val + range, min, max)
    else:
        return val

# von Janosch
def perf_sleep(seconds):
    clk = time.perf_counter()
    if seconds > 5e-3: # um aufrufe von perf_counter zu reduzieren: 1e-3
        time.sleep(seconds - 5e-3)
    while (time.perf_counter() - clk) < seconds:
        continue

# ==== Main-Programm ====
# TODO main-funktion
def main():
    if use_cam_on:
        # Liveaufnahmen
        # cProfile.run("BackGroundLoopSample()") # um Laufzeiten der funktionen zu messen
        BackGroundLoopSample() # ruft grabbing-loop auf
        cam.StopGrabbing()
    else:
        # bilder aus ordner laden
        read_img(save_dir ) #r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\img\img_20251215_164146") # TODO ordner in dem bilder gespeichert sind
        # read_img(r"\\data\\scratch_nobackup\\Postfächer\\Studierende\\pfenning\\foosball-skill-sequencing\\data\\raw\\runs\\2026-02-02_09-31-48\\raw_frames_png")

    # bilder und messergebnisse speichern
    if save_img:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_sub_dir = os.path.join(save_dir, f"img_{timestamp}")
        os.makedirs(save_sub_dir, exist_ok=True)
        for i, img_i in enumerate(img_list):
            filename = os.path.join(save_sub_dir, f"frame_{i:04d}.png")
            cv2.imwrite(filename, img_i)
    if save_img_messpunkte:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_sub_dir = os.path.join(save_dir_messpunkte, f"img_messpunkte_{timestamp}")
        os.makedirs(save_sub_dir, exist_ok=True)
        for k, img_k in enumerate(img_messpunkte_list):
            filename = os.path.join(save_sub_dir, f"frame_{k:04d}.png")
            cv2.imwrite(filename, img_k)

    cam.Close()

    # Ergebnisse plotten
    if plot_on:
        for idx_stange, name_stange in enumerate(stangen_namen_arr):
            plot_angle(name_stange)
        plt.show()

    if save_messergebnisse and plot_on:
        speichere_stangen_messwerte("Keeper_W", messwerte_stangen, messwerte_namen_arr) # TODO für die angegebene stangen werden daten in csv datei gespeichert
    # "Keeper_B":1,
    #             "Defense_B":2,
    #             "Offense_W":3,
    #             "Mid_B":5,
    #             "Mid_W":5,
    #             "Offense_B":3,
    #             "Defense_W":2,
    #             "Keeper_W":1
    if debug_on:
        print("Zeit zwischen zwei Bildern in schleife gemessen [s]:") # zeit zwischen zwei durchläufen in grabbing loop gemessen
        print(t_diff_list)
        t_diff_list.pop(0)
        print(f"Maximaler Zyklus: {max(t_diff_list)} s")
        print(f"Minimaler Zyklus: {min(t_diff_list)} s")
        print(f"Durchschnittlicher Zyklus: {np.mean(t_diff_list)} s")
        diffs = [img_timestamp_list[i + 1] - img_timestamp_list[i] for i in range(len(img_timestamp_list) - 1)]
        print("zeit zwischen startzeitpunkten exposure time [ns]")  # zeit zwischen begin exporsuretime zwischen zwei aufeinanderfolgendenen bildern (von kamera)
        print(diffs)
        print("Sleep Time [s]") # zeit die gewartet wurde
        sleep_time_list.pop(0)
        print(sleep_time_list)


if __name__ == "__main__":
    # Kamera verbinden
    cam = py.InstantCamera(py.TlFactory.GetInstance().CreateFirstDevice())
    cam.Open()
    init_camera(cam)
    raise SystemExit(main())