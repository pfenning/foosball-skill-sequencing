import threading
import pypylon.pylon as py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import traceback
import time
import random
import os
import cv2
import cProfile
# import torch
from datetime import datetime
import csv
# from scipy.signal import triang
import math
from pathlib import Path

# meine funktionen
from cv_functions import *




# ----------------------------
#   DIRECTORIES
# ----------------------------
save_dir = r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\img"  # TODO
save_dir_messpunkte = r"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\img_messpunkte"  # TODO

# === RANGE Rod-Calibration ===
rod_1 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration\2026-02-02_09-51-26\raw_frames_png"
rod_23 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration\2026-02-02_09-54-32\raw_frames_png"
rod_45 =r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration\2026-02-02_09-55-01\raw_frames_png"

rotation_test = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calibration\2026-02-02_09-31-48\raw_frames_png"

skill1_run1 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_16-56-59\raw_frames_png"
skill1_run2 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_17-01-08\raw_frames_png"
skill1_run3 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_17-20-20\raw_frames_png"
skill1_run4 = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_19-14-21\raw_frames_png"

tic_tac = r"D:\foosball-skill-sequencing\data\derived\2026-02-12_17-54-24\raw_frames_png"
ball_det_test = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calib_detection_test\2026-02-12_17-01-08\raw_frames_png"

cv_test_ostern = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\cv_test_ostern\raw_frames_png"

# durchballern = r

img_name = "2026-02-12_12-18-54_min_ballTopLeft"

ball_pos = r"C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\data\\calibration_base\\"+img_name+"\\raw_frames_png"

rot_test = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_007\pngs\2026-02-12_19-32-32\raw_frames_png"
# ------------------------
read_img_path = rot_test
# test_ball_path = r"C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\data\\raw\\2026-02-12_19-14-21"
# test_ball_path = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\calib_detection_test\2026-02-12_17-01-08"
test_ball_path = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_007\pngs\2026-02-12_19-32-32"


# ----------------------------
#   FLAGS
# ----------------------------


# TODO: ACHTUNG: ich hab in object_detector_maker einen lokalen Pfad angegeben zum Speichern der results
use_cam_on = False # True  # nimmt neue bilder über die kamera auf, wenn false: verwendet gespeicherte bilder


yolo_on = False  # False
plot_with_yolo = False
if yolo_on:
    # show_ball_pos = True  # BB von allen Bällen anzeigen
    show_all_balls = True  # TODO: True


    print("trying to import ObjectDetector")
    # from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import ObjectDetector
    from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import ObjectDetector
    print("imported ObjectDetector")

    #   TODO: die Unterordner und Dateien fehlen in meinem Git-Zugang
    # TODO: ACHTUNG, das ist die config, die von Object-Detector benutzt wird!!
    object_detection = {
        'model': 'yolov11',
        'checkpoint': 'utilities/system_interfaces/foosball/detection_models/Yolo11n_V3.pt',  # TODO: Yolov5s ??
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
        'save_path': 'data/raw/test_ballerkennung/yollov11'  # Pfad zur repo-root
    }
    detector = ObjectDetector(None, object_detection, "cuda:0")

# Translations Mess Methode wählen (Kreuzkorrelation oder Yolo)
use_corr_on = True  # wenn true muss auch corr_on true gesetzt werden, entsprechend für yolo
# Translations Messmethoden aktivieren
if use_corr_on: corr_on = True
corr_interpolation_on = True

# interpolationsmethode für Bildtransformation (Mapping)
# False: Nächste-Nachbar-Interpolation
# True: Lineare Interpolation
linear_interpolation_on = True


# === Plotting ===
plot_on = True  # Rotations und translation über zeit
plot_corr_on = False  # plot der korrelation, für jedes bild und jede stange im bild

# ergebnisse in csv datei speichern
save_messergebnisse = True  # wenn True muss auch plot_on true sein

# === Speicherung ===
save_img = True  # wenn true muss auch img_list_on true sein  # TODO: und muss dann nich auch use_cam_on true sein?
if save_img:
    img_list_on = True  # liste aller Bilder
else: img_list_on = False

save_img_messpunkte = False  # speichert zusätzlich jedes bild mit auslesepunkten des rotationsmarkers
save_img_in_loop = False  # Bilder direkt im grabbing-Loop speichern (nicht in liste zwischenspeichern)
# img_counter = 0

# === Fenster öffnen während run/Auswertung danach ===
# Live Video mit Markierung der Auslesepunlte des Gray-Codes
show_messpunkte_img_on = False #True  # kostet ca 0.5 ms
# Zeigt Auschnitt des Barcodes, der zur bestimmung der Phase verwendet wird
show_barcode_on = False




# ----------------------------
#   Configs (Dicts)
# ----------------------------
# Parameter für Tischkicker
stangen_namen_arr = ["Keeper_W",
                     # "Defense_W",
                     "Offense_B",
                     # "Mid_W",
                     "Mid_B",
                     # "Offense_W",
                     "Defense_B",
                     "Keeper_B",
                     ]
# WIRD NICHT BENUTZT, von mir?!?
# observable_rods = {
#     "Keeper_B": 1,
#     "Defense_B": 2,
#     "Offense_W": 3,
#     "Mid_B": 5,
#     "Mid_W": 5,
#     "Offense_B": 3,
#     "Defense_W": 2,
#     "Keeper_W": 1
# }
# Messwerte für CSV
messwerte_namen_arr = [  # "angle_true",
    "angle_mess",
    # "angle_vernier",
    "angle_gray",
    "angle_gray_cut",
    # "phase_1",
    # "phase_2",
    "trans_mess",
    # "translation_corr",
    "translation_corr_interpoliert",
    "time"]



# ----------------------------
#   Globale Variablen
# ----------------------------

# ==== Camera-Stream ====
fps = 250
exposure_value = 3500
cam_roi = [1432, 900, 24, 96]
ts_cam_list, delta_cam_list, ts_host_receive_list, host_end_ts_list, sleep_time_list, host_loop_duration = [], [], [], [], [], []
last_ts_cam = None  # ts vom letzten verarbeiteten image
delta_host = None  # ts from camera

cam_px_width = 1432  # Auflösung Kamera
cam_px_height = 900  # Auflösung Kamera

# frame = 0
# t_last = time.perf_counter()


# === CV ===
# Marker referenz für Kreuzkorrelation (Referenzsignal)
ref_marker = np.array(
    [17.875, 18.25, 22.375, 33.375, 53.75, 76.5, 84.75, 87.5, 80.375, 55., 21.875, 18., 22., 29.875, 49., 74.5, 85.625,
     88.375, 88.5, 89.25, 89.625, 89.75, 89.5, 89.625, 89.625, 89.125, 89., 88.875, 88.5, 88.375, 88.875, 89., 88.875,
     86.875, 73.25, 38.875, 20.875, 21.25, 26.625, 39.875, 66.25, 82., 87.625, 87.75, 77.25, 39.125, 18.25, 21.875,
     25.875, 33.375, 61.625, 83.125, 89.375, 87.875, 82.25, 51.625, 14.875, 17.125, 18.625, 19.875, 19.25, 18.375,
     18.875, 22.75, 31.5, 51.5, 78.625, 85.5, 89.5, 89.25, 89.875, 90.25, 89.75, 88., 82., 57., 28.5, 27., 38.375])

x_lines = [137, 469, 801, 1133, 1299]  # [132, 466, 800, 1128, 1296]  # # X-Position der einzelnen Stangen (Mittelline der Stange) Reihenfolge wie stangen_namen_arr
line_width = 10  # breite über die gemittelt wird (zur bestimmung der pixelreihe entlang stangenmitte)
n_detected_rods = 5  # Anzahl Stangen mit Markern die im bild zu sehen sind

# Parameter Graycode
o_m_list_mid = [230.0, 148.75, 140.75, 121.75, 151.75]  # y offset zwischen mittelpunkt translations- und Rotationsmarker
o_c = 40  # Halbe Höhe Translations Marker (Offset Korrelationsmessug)
n_b = 3  # number of graycode bits
n_ph = 5  # Bit das für phasenbestimmung verwendet wird
s_m_all = 13  # höhe bits des Graycodes im bild [px]
d_y_phasenmessung = 3  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in y richtung
d_x_phasenmessung = 20  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in x richtung
T_s_1 = 16  # Signalperiode des musters des 5. bits des graxcode in px (benötigt für bestimmung der Phasenverschiebung)

# === KALIBRIERUNG ===
# TODO: der Link muss zu den Metadaten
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
# Homographie
H_ = np.array([[9.81229410e-01, 5.62657710e-03, -2.72841422e+00],
              [-5.95571347e-03, 1.00104667e+00, 4.07303666e-01],
              [-1.49578889e-05, 4.19580693e-06, 1.00000000e+00]], dtype=np.float64)  # H = np.array([[1.02245593e+00, 1.88124298e-02, -1.56993272e+01],[1.85308898e-03, 1.02371112e+00, -4.03306145e+00],[2.25162696e-06, 2.43380579e-05, 1.00000000e+00]], dtype=np.float64)
H = np.array([[1.0103852289008366,0.0161868116458774,-13.812522390606574],
    [-0.0045825379981012755,1.0181429659739276,-0.477196752828265],
    [-5.334735737021273e-06,2.1828727271772883e-05,1.0]], dtype=np.float64)

# === EXTRA WINDOW TO SHOW RECOGNITION ===
""" Also ob extra Fenster geöffnet wird und in welcher Größe usw. """
# Bilddarstellung - show_img(img, name = " ")
scale = 0.5  # Größe
gamma = 1  # 0.3 # Hellikeit < 1 heller, > 1 dunkler # TODO: was macht das?


# ----------------------------
#   Leere Arrays zum Befüllen mit Ergebnissen (oder Counter-Variablen)
# ----------------------------
frame_log_rows = []

if img_list_on:
    img_list = []
if save_img_messpunkte:
    img_messpunkte_list = []

messwerte_stangen = {name: {messwerte: [] for messwerte in messwerte_namen_arr} for name in
                     stangen_namen_arr}  # Array in dem für jede stange jeweils ein Array für alle messwerte liegt

count_img_messpunkte = 0
count_show_angle = 0
show_angle = 0

det_rows = []          # long-format rows (1 row per detection)
frame_rows = []        # optional: 1 row per frame (summary)

# ----------------------------
#   Debugging
# ----------------------------
"""Vektoren, die aufgefüllt werden"""
debug_on = True
t_diff_list = []
img_timestamp_list = []
sleep_time_list = []




# ===============================================================
# ===============================================================
# ===============================================================

"""
==== Pre-Calculation of Kamera Kalibrierung ====
"""
# angepasste Matrix
camera_mtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 0, (w, h))

# Precomputed Map zur Zeitoptimierung
map1, map2 = cv2.initUndistortRectifyMap(mtx, dist, None, camera_mtx, (w, h),
                                         cv2.CV_32FC1)  # cv2.CV_32FC1 -> map 1 & 2 -> x, y Koordinaten in float 32 -> für kombination mit Homographie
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


"""
=== Connecting Camera ===
"""
cam = py.InstantCamera(py.TlFactory.GetInstance().CreateFirstDevice()) # ---- basler_device.py
cam.Open()
# to get consistant results it is always good to start from "power-on" state
cam.UserSetSelector.Value = "Default"
cam.UserSetLoad.Execute()

cam.ExposureTime.Value = exposure_value  # Belichtungszeit in Mikrosekunden TODO

cam.AcquisitionFrameRateEnable.Value = True
cam.AcquisitionFrameRate.Value = fps
cam.PixelFormat.Value = 'Mono8'  # bildformat für übertragung an pc 'BayerRG8' # 'RGB8' # 'Mono8'

# RIO Kamera setzten
cam.Width.Value = cam_roi[0] # 1432
cam.Height.Value = cam_roi[1]  # 900
cam.OffsetX.Value = cam_roi[2]  # 24
cam.OffsetY.Value = cam_roi[3]  # 96


# # Klasse, die auf Ergebnisse der Kamera reagiert
# class ImageHandler(py.ImageEventHandler):
#     def __init__(self):
#         super().__init__()  # ruft Konstruktor der Pylon-Basisklasse auf
#         self.img = None  # erzeugt Variable zum Speichern von BIldern
#         self.lock = threading.Lock()  # Sperre, um gleichzeitige Zugriffe von verschiedenen Threads zu verhindern
#         self.new_image = False  # wird true gesetzt sobald neues bild verfügbar ist # Flag, das anzeigt, ob neues ungelesenes Bild bereitsteht
#         self.exposure_start = 0  # Speichert Zeitstempel des letzten verarbeiteten Bildes

    # WIRD NICHTMAL BENUTZT
    # def OnImageGrabbed(self, camera, grabResult):
    #     """ we get called on every image
    #         !! this code is run in a pylon thread context
    #         always wrap your code in the try .. except to capture
    #         errors inside the grabbing as this can't be properly reported from
    #         the background thread to the foreground python code
    #     """
    #     # Methode wird automatisch aufgerufen, sobald Kamera ein Bild rertig belichtet hat
    #     try:
    #         if grabResult.GrabSucceeded():  # Prüft ob Bild fehlerfrei von Kamera übertragen
    #             with self.lock:  # Sperrt Zugriff für andere Threads während die Daten kopiert werden
    #                 exposure_start_now = grabResult.TimeStamp  # hardware-Zeitstempeö der aktuellen Belichtung
    #                 if exposure_start_now != self.exposure_start:  # prüft, ob es sich wirklich um ein neues Bild handelt
    #                     # check image contents
    #                     self.img = grabResult.Array  # kopiert Pixel-DAten des Bildes in die Variable self.img
    #                     self.new_image = True  # markiert, dass Pixeldaten zur Verarbeitung bereit liegen
    #                     self.exposure_start = exposure_start_now  # aktualisiert Zeitsempel für den nächsten Vergleich
    #                     self.timestamp = grabResult.TimeStamp  # speichert Zeitstempel für die spätere Auswertung im Hauptthread
    #     except Exception as e:
    #         traceback.print_exc()  # Fehlermeldung, falls was schiefgelaufen ist

def stop_grabbing_on_enter(cam):
    input("Press ENTER to stop grabbing...\n")
    cam.StopGrabbing()


def BackGroundLoopSample():
    # Hauptschleife für die Bidlaufnahme und -verarbeitung
    # global frame, save_dir, t_last, t_diff_list, img_timestamp_list, sleep_time_list, img_counter  # deklariert globale Variablen, die innerhalb der Funktion genutzt oder verändert werden

    global cam, fps, last_ts_cam, delta_host
    global img_list, img_list_on
    global ts_cam_list, delta_cam_list, ts_host_receive_list, host_end_ts_list, sleep_time_list, host_loop_duration #

    period = 1.0 / float(fps)

    # Optional: Kamera-FPS setzen
    try:
        cam.AcquisitionFrameRateEnable.SetValue(True)
        cam.AcquisitionFrameRate.SetValue(float(fps))
    except Exception:
        pass

    '''
    1) leere Buffer in Warteschlange
    2) Kamera nimmt Bild auf, wird in leeren Buffer gespeichert
    3) Camera-Grab-Engine-Thread wird benachrichtigt, dass gefüllter Buffer verfügbar; 
        Buffer wird von Thread abgerufen & in "Ausgabewarteschlange" gestellt
    4) RetrieveResult() beendet Warten auf Grab-Ergebnis & ruft gefüllte Buffer ab
    5) Image wird gehalten, verarbeitet & leerer Buffer wieder in Warteschlange gegeben
    '''
    cam.StartGrabbing(py.GrabStrategy_OneByOne, py.GrabLoop_ProvidedByUser)
    # GrabStrategies by Pylon:
        # GrabStrategy_OneByOne = _pylon.GrabStrategy_OneByOne
        # GrabStrategy_LatestImageOnly = _pylon.GrabStrategy_LatestImageOnly
        # GrabStrategy_LatestImages = _pylon.GrabStrategy_LatestImages
        # GrabStrategy_UpcomingImage = _pylon.GrabStrategy_UpcomingImage

    # ENTER-Thread
    threading.Thread(
        target=stop_grabbing_on_enter,
        args=(cam,),
        daemon=True
    ).start()

    next_deadline = None

    try:  # startet Hauptblock für die Verarbeitungsschleifen
        print(f"Hauptblock startet jetzt")
        while cam.IsGrabbing():  # -> basler_device::iter_frames


            # blockiert bis nächster Frame verfügbar
            grabResult = cam.RetrieveResult(5000, py.TimeoutHandling_ThrowException)
                # TRUE if the call successfully retrieved a grab result, false otherwise.
                # If successful, one image is removed from the output queue of a camera and is returned in the grabResult parameter.
                # If not successful, an empty grab result is returned in the grabResult parameter.

            if not grabResult.IsValid():
                if not cam.IsGrabbing():
                    break
                continue
            try:
                if not grabResult.GrabSucceeded():
                    continue

                # host ts: wann frame hier ankommt
                ts_host_receive = time.perf_counter()  # SEKUNDEN, float

                # host-loop-periode (zwischen Empfängen)
                if ts_host_receive_list:
                    delta_host = ts_host_receive - ts_host_receive_list[-1]
                else:
                    delta_host = 0.0

                ts_host_receive_list.append(ts_host_receive)
                host_loop_duration.append(delta_host)  # falls du es speichern willst

                # cam timestamp: wann frame in cam erzeugt wird, hardware-timestamp
                ts_cam = grabResult.TimeStamp                   # NANOsekunden, int

                # Bilddaten holen, copy damit nicht Buffer referenziert wird
                img = np.array(grabResult.Array, copy=True)

                img_list.append(img)

                if last_ts_cam is None:
                    dt = 0
                else:
                    dt = ts_cam - last_ts_cam
                # Zeit zw frames (Cam)
                delta_cam_list.append(dt)

                # Update für frame-ts (cam)
                last_ts_cam = ts_cam

                # ==== CV für ein Bild ====
                # run_cv(img, ts_cam)  # eigentliche Bildverarbeitungs-Logik (YOLO, Graycode)

                # Ende der Loop
                host_end = time.perf_counter() # SEKUNDEN, float
                host_end_ts_list.append(host_end - ts_host_receive)
            finally:
                grabResult.Release()

                    # # Sleep nach Verarbeitung:
                    # #       auf fps takten, framewise!
                    # if len(ts_host_receive_list) == 1:
                    #     # erste Deadline bzgl erstem Empfang
                    #     next_deadline = ts_host_receive_list[0] + period  # SEKUNDEN, float
                    #     # an Fkt binden
                    #     BackGroundLoopSample._next_deadline = next_deadline
                    # else:
                    #     next_deadline = BackGroundLoopSample._next_deadline
                    #
                    # now = time.perf_counter()                           # SEKUNDEN, float
                    # remaining = next_deadline - now                     # SEKUNDEN, float
                    # if remaining > 0:
                    #     perf_sleep(remaining)
                    #     # time.sleep(remaining)
                    #     sleep_time_list.append(remaining)
                    # else:
                    #     sleep_time_list.append(0.0)
                    #
                    # BackGroundLoopSample._next_deadline = next_deadline + period
    finally:
        cam.StopGrabbing()
    return 0

# von Janosch
def perf_sleep(seconds):
    clk = time.perf_counter()
    if seconds > 5e-3:  # um aufrufe von perf_counter zu reduzieren: 1e-3
        time.sleep(seconds - 5e-3)
    while (time.perf_counter() - clk) < seconds:
        continue



# ---------------------------
#   FRAME-CALIBRATION
# ---------------------------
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

    # Zielpunkte, auf die abgebildet werden soll, ACHTUNG: ROI-Rechteckt!! Kein bildrechteck
    dst = np.array(
        [[x + 0, y + 0], [x + maxWidth - 1, y + 0], [x + 0, y + maxHeight - 1], [x + maxWidth - 1, y + maxHeight - 1]],
        dtype=np.float32)

    H = cv2.getPerspectiveTransform(pts, dst)

    # nur für die Anzeige; das mono-image wird nicht zurückgegeben
    img_mono = cv2.warpPerspective(img_mono, H, (cam_px_width, cam_px_height))
    show_img(img_mono, "Mono_corrected")

    return H, pts

# # n punkte in img wähle
# def pick_points(img, n):
#     pos = []
#     scale = 0.5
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
    scale = 0.5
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





# ---------------------------
#   COMPUTER VISION
# ---------------------------

# ==== Help functions ====
"""
START: Barcode auslesen und Positionen der Marker normiert zurückgeben
"""
# Position Translationsmarker entlang line finden über Kreuzkorrelation
def find_barcode(line, barcode_pattern):
    # ACHTUNG: werden hier als Integer zurückgegeben??
    # Z-Score Normierung
    line_norm = (line - np.mean(line)) / np.std(line)
    pattern_norm = (barcode_pattern - np.mean(barcode_pattern)) / np.std(barcode_pattern)
    # Kreuzkorrelation berechnen
    corr = np.correlate(line_norm, pattern_norm, mode='valid')
    # Höchsten Korrelationswert finden
    pos = np.argmax(corr)
    max_corr = corr[pos]
    # Interpolation via parabola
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

    # TODO=====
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
    # TODO=====

    return pos, pos_int

# Graycode in Binärzahl umrechnen (von Wikipedia)
def decode_grycode(gray_code):
    res = gray_code
    mask = gray_code  # Die Bitmaske ist der Gray-Code res mit einer Rechtsverschiebung der Bits

    while (mask):  # Solange nicht alle gesetzten Bits nach rechts verschoben sind und der Wert ungleich 0 ist ...
        mask >>= 1  # Rechtsverschiebung um 1 Bit
        res ^= mask  # Exklusives Oder mit der Bitmaske
    return res

# !!! Leoni: "nicht rekursiv?"
def wrap_to(val, min, max):
    range = max - min
    if val > max:
        return wrap_to(val - range, min, max)
    elif val < min:
        return wrap_to(val + range, min, max)
    else:
        return val





# ====  DFT-Phase   ====

def systematic_shift_correction_cos(shift, f):
    shift_mod = np.mod(shift, 1 / f)  # auf gewünschten bereich wrappen
    # corrected = shift_mod + 0.3 * math.cos(2 * np.pi * f * shift_mod * f + 1)  # Korrektur des Systematischen fehlers der DFT
    corrected = shift_mod + 0.3 * math.cos(2 * np.pi * f * shift_mod + 1)  # Korrektur des Systematischen fehlers der DFT
    return corrected



# Phasenverschiebung über DFT bestimmen
# wenn Pixelbreite w von Muster (breite ein weißer und ein schwarzer streifen) bekannt -> f = 1/w
# wenn k aus FFT -> f = k/N
# N ist breite des auschnitttes in pixel
def phase_of_main_frequenz(line, f):
    line_ac = line - line.mean()  # Gleichanteil entfernen

    window = triang(len(line_ac))  # Fensterfunktion

    line_window = line_ac * window
    n = np.arange(len(line_ac))

    dft_f = np.dot(line_window, np.exp(-2j * np.pi * f * n))  # DFT
    phase_f = np.angle(dft_f)  # Phase aus DFT
    shift_f = (- phase_f) / (2 * np.pi * f)
    return systematic_shift_correction_cos(shift_f, f)



# ==== Graycode + phase fusion ====

# Kombiniert Ergebnis von Graycode mit Ergebnis der Phasenverschiebung (DFT)
def combine_angle_gray_phase_v4(gray_code, phase):
    """
    Graycode liefert die eindeutige absolute Lage, Phase liefert die hochauflösende lokale Info
    :param gray_code:
    :param phase:
    :return:
    """
    # definiert, in welchem 45° winkel sich marker befindet
    gray_code_cut = gray_code >> 2  # 3 bit Graycode
    angle_gray_cut = decode_grycode(gray_code_cut) / (2 ** n_b) * 360  # Skalierung  # absolute Winkelposition aus dem reduzierten Graycode! (höheres Bit abgeschnitten)
    angle_gray = decode_grycode(gray_code) / (2 ** n_ph) * 360  # Skalierung  # absolute Winkelposition aus dem vollst. Graycode!

    phase_shift = phase + 3.7197203970856743  # korrektur verschiebung der Phase
    phase_wraped = wrap_to(phase_shift, -8, 8)  # wrap auf gewünschten wertebereich
    # offsetkorrektur, wrapping auf zulässigen Bereich (zB +- 8 pixel), skalierung auf folgenden Winkel
    phase_scaled = phase_wraped / 8 * 45 / 2  # skalierung phase  # feine Unterteilung INNERHALB des Sektors

    # Korrektur falls winkel 45 grad zu groß ist
    correction_term = phase_scaled + (360 - angle_gray_cut) - (360 - angle_gray)
    angle_combined = phase_scaled + (360 - angle_gray_cut) # endgültiger, kontinuierlicher Winkel (Graycode + Phase)

    phase_corrected = phase_scaled
    if (correction_term > 5):
        angle_combined -= 45
        phase_corrected -= 45

    if (angle_combined - (360 - angle_gray) > 5):
        angle_combined -= 45
        phase_corrected -= 45

    return angle_combined, phase_corrected  # phase_corrected ist dann später wieder phase_scaled in cv_rot_trans
    # phase_corrected wird nie benutzt?!!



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
        # pos, pos_int (gibt kein corr aus)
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

    # TODO========
    if show_messpunkte_img_on:
        cv2.circle(img_plot_messpunkte_gray, (x_line, int(round(y_trans))), 2, (255, 255, 255), 3)
        cv2.circle(img_plot_messpunkte_gray, (x_line, idx_min), 2, (0, 255, 255), 3)
        cv2.circle(img_plot_messpunkte_gray, (x_line, idx_max), 2, (0, 0, 0), 3)
        cv2.line(img_plot_messpunkte_gray, (x_line, 0), (x_line, img_plot_messpunkte_gray.shape[0]), (0, 0, 255), 1)
    # TODO=====

    # Schleife über auslesepunkte des Rottionsmarkers
    for i in range(1, n_ph + 1):
        idx_punkt = int(round(y_trans + o_m + (i - 3) * s_m))
        value = line[idx_punkt]
        if value >= threshhold:
            # graycode neues bit hinzufügen
            gray_code = (gray_code << 1) | 0
            # TODO=====
            if show_messpunkte_img_on:
                cv2.circle(img_plot_messpunkte_gray, (x_line, idx_punkt), 2, (255, 255, 255), 2)
            # TODO=====
        else:
            # graycode neues bit hinzufügen
            gray_code = (gray_code << 1) | 1
            # TODO=====
            if show_messpunkte_img_on:
                cv2.circle(img_plot_messpunkte_gray, (x_line, idx_punkt), 2, (0, 0, 0), 2)
            # TODO=====

    # Fenster für Phasenverschiebung über DFT
    # Erinnerung:
    #   d_y_phasenmessung = 3
    #   d_x_phasenmessung = 20
    line_hor_1 = img[int(round(y_trans + o_m + n_ph * s_m - 3 * s_m)) - d_y_phasenmessung:int(
        round(y_trans + o_m + n_ph * s_m - 3 * s_m) + d_y_phasenmessung),
                 x_line - d_x_phasenmessung:x_line + d_x_phasenmessung]

    # TODO=======
    if show_barcode_on:
        scale = 10
        cv2.imshow('phasenmessung', cv2.resize(line_hor_1, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))
    # TODO========

    line_hor_mean_1 = np.mean(line_hor_1, axis=0)
    phase_main_frequenz_1 = phase_of_main_frequenz(line_hor_mean_1, 1 / T_s_1)

    # Ergebnis von graycode und Phasenverschiebung kombinieren
    # angle_final, phase_scaled = combine_angle_gray_phase_v4(gray_code, phase_main_frequenz_1)
    angle_final, _ = combine_angle_gray_phase_v4(gray_code, phase_main_frequenz_1)

    # 3 bit graycode
    gray_code_cut = gray_code >> 2

    return (decode_grycode(gray_code_cut) / (2 ** (n_ph - 2)) * 360,
            decode_grycode(gray_code) / (2 ** (n_ph)) * 360,
            phase_main_frequenz_1, # (never used)
            angle_final,
            translation_corr, # (never used)
            translation_corr_interpoliert)  # , angle_vernier_2



def CV_stange(img, pos_t, x_line, idx_stange, img_plot_messpunkte_gray):
    # Line entlang stangenmitte
    line = img[:,
           x_line - line_width // 2: x_line + line_width // 2]
    line_mean = np.mean(line, axis=1)  # horizontal mitteln

    # Rotation und translation bestimmen
    angle_gray_cut, angle_gray, phase, angle_mess, translation_corr, translation_corr_interpoliert = cv_rot_trans(line_mean, pos_t, img, x_line, idx_stange, img_plot_messpunkte_gray)

    angle_gray_corrected = 360 - angle_gray
    angle_gray_cut_corrected = 360 - angle_gray_cut
    phase_corrected = phase
    angle_mess_corrected = np.mod(angle_mess - 307, 360)
    # TODO für jede stage Offsetkorrektur
    return (angle_mess_corrected,
            angle_gray_corrected,
            angle_gray_cut_corrected,
            phase_corrected, #
            translation_corr, #
            translation_corr_interpoliert)





















# =======   MAIN CV-run     ========

# # TODO
# # IN run_cv.py WIEDERZUFINDEN!! TODO: Oder wo?!
# # Bildverarbeitung von img
# def run_cv(img, timestamp_img):
#     global stangen_namen_arr, messwerte_stangen, messwerte_stangen, count_img_messpunkte, count_show_angle, show_angle, n_detected_rods
#
#     # ==== Ergebnisse YOLO ====
#     if yolo_on:
#         # --- Frame index: sauber hochzählen (global) ---
#         global_frame_idx = getattr(run_cv, "_frame_idx", 0)
#
#         observation = detector.get_observation(img)
#         print(f"Observation: {observation}")
#         results = observation['detection_result']
#         r0 = results[0]
#         boxes = results[0].boxes.xywh.cpu().numpy()
#         cls = results[0].boxes.cls.cpu().numpy()
#         conf = results[0].boxes.conf.cpu().numpy()
#
#         # Mapping class_id -> name (liegt in r0.names)
#         names = r0.names  # {0:'Marker', 1:'Ball'}
#
#         # --- Long-format rows: eine Zeile pro Detektion ---
#         for det_i in range(len(cls)):
#             x_c, y_c, w, h = boxes[det_i].tolist()
#             class_id = int(cls[det_i])
#             det_rows.append({
#                 "frame_idx": global_frame_idx,
#                 "ts": float(timestamp_img),
#                 "class_id": class_id,
#                 "class_name": names.get(class_id, str(class_id)),
#                 "det_idx": det_i,
#                 "x_c": x_c, "y_c": y_c, "w": w, "h": h,
#                 "conf": float(conf[det_i]),
#             })
#
#         # --- Optional: Frame summary (Ball best / #markers) ---
#         ball_idx = np.where(cls == 1)[0]
#         marker_idx = np.where(cls == 0)[0]
#
#         best_ball = None
#         if len(ball_idx) > 0:
#             bi = ball_idx[np.argmax(conf[ball_idx])]
#             best_ball = boxes[bi]
#
#         frame_rows.append({
#             "frame_idx": global_frame_idx,
#             "ts": float(timestamp_img),
#             "n_ball": int(len(ball_idx)),
#             "n_marker": int(len(marker_idx)),
#             "ball_x_c": (float(best_ball[0]) if best_ball is not None else ""),
#             "ball_y_c": (float(best_ball[1]) if best_ball is not None else ""),
#             "ball_conf": (float(conf[bi]) if best_ball is not None else ""),
#         })
#
#         run_cv._frame_idx = global_frame_idx + 1
#
#         # Ball
#         ball_idx = np.where(cls == 1)[0]
#         print(f"ball_idx: {ball_idx}")
#         ball_pos = None
#         if len(ball_idx) > 0:
#             print(f"mehrere bälle {len(ball_idx)}")
#             best_ball_idx = ball_idx[np.argmax(conf[ball_idx])]
#             ball_pos = boxes[best_ball_idx]
#             if show_all_balls:
#                 img_draw = img.copy()
#                 for idx in ball_idx:
#                     x_c, y_c, w, h = boxes[idx]  # YOLO-Format
#                     x_min = int(x_c - w / 2)
#                     y_min = int(y_c - h / 2)
#                     x_max = int(x_c + w / 2)
#                     y_max = int(y_c + h / 2)
#                     cv2.rectangle(img_draw, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
#                 cv2.imshow("Baelle", cv2.resize(img_draw, (0, 0), fx=0.5, fy=0.5))  # TODO: war eig einkommentiert
#                 # cv2.waitKey(0)  # TODO: war vorher einkommentiert!!
#
#         # Stangen
#         # ==== nächster Abschnitt war kurz auskommentiert??
#         marker_idx = np.where(cls == 0)[0]
#         marker_pos = None  # zugriff: [stangen, xywh]
#         if len(marker_idx) > 0:
#             sorted_marker_idx = marker_idx[
#                 np.argsort(conf[marker_idx])[::-1]]  # sortiert nach aufsteigender reihenfolge und kehrt dann um
#             idx_best_conf = sorted_marker_idx[:n_detected_rods]
#             marker_pos = boxes[idx_best_conf]
#             # nach x sortieren
#             marker_pos = marker_pos[np.argsort(marker_pos[:, 0])]
#         # ====
#
#     # ==== Klassische Bildverarbeitung ====
#     # TODO Funktionen um einzelne parameter neu zu bestimmen (nicht dokumentiert)
#     # o_m, s_m = get_bitbreite_graycode(img)
#     # T_s = get_T_s(img)
#     # x_lines = pick_lines_cv2(img, 5)  # n anzahl zu wählender linien # x position der stangen auswählen
#     # points = pick_points(img, 4)
#     # H = get_H(img)
#
#     img_plot_messpunkte_gray = np.array([[]])
#     # TODO=====
#     if show_messpunkte_img_on:
#         img_plot_messpunkte_gray = img.copy()
#         if yolo_on and ball_pos is not None:
#             x_c, y_c, w, h = ball_pos  # YOLO-Format
#             x_min = int(x_c - w / 2)
#             y_min = int(y_c - h / 2)
#             x_max = int(x_c + w / 2)
#             y_max = int(y_c + h / 2)
#
#             cv2.rectangle(img_plot_messpunkte_gray, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
#     # TODO=====
#
#     have_markers = (marker_pos is not None) and (len(marker_pos) == n_detected_rods)
#     for idx_stange, name_stange in enumerate(stangen_namen_arr):
#         if yolo_on and have_markers:
#             pos_t_pixel = float(marker_pos[idx_stange, 1])
#         else:
#             pos_t_pixel = 0.0
#
#     # VON LEONI:
#     # for idx_stange, name_stange in enumerate(stangen_namen_arr):
#     #     if yolo_on and (len(marker_pos) == 5):
#     #         pos_t_pixel = marker_pos[idx_stange, 1]  # in Pixel
#     #     else:
#     #         pos_t_pixel = 0
#         # pos_t_pixel = round(- (pos_t[idx_stange].item() / 0.7659 * 1000) + 540) # TODO
#
#         # phase_1, translation_corr not used
#         # angle_mess, angle_gray, angle_gray_cut, phase_1, translation_corr, translation_corr_interpoliert = CV_stange(img, pos_t_pixel,x_lines[idx_stange], idx_stange,img_plot_messpunkte_gray)
#         angle_mess, angle_gray, angle_gray_cut, _, _, translation_corr_interpoliert = CV_stange(img, pos_t_pixel,x_lines[idx_stange], idx_stange,img_plot_messpunkte_gray)
#         if plot_on:
#             messwerte_stangen[name_stange]["angle_mess"].append(angle_mess)  # angle_mess_corrected
#             messwerte_stangen[name_stange]["angle_gray"].append(angle_gray)  # angle_gray_corrected
#             messwerte_stangen[name_stange]["angle_gray_cut"].append(angle_gray_cut)  # angle_gray_cut_corrected
#             messwerte_stangen[name_stange]["trans_mess"].append(
#                 pos_t_pixel)
#             messwerte_stangen[name_stange]["translation_corr_interpoliert"].append(translation_corr_interpoliert)
#             messwerte_stangen[name_stange]["time"].append(timestamp_img)
#
#     # TODO=====
#     if show_messpunkte_img_on:
#         if count_img_messpunkte == 10:  # nur jedes 10 bild wird angezeigt
#             show_img(img_plot_messpunkte_gray, 'messpunkte graycode')
#             if save_img_messpunkte:
#                 img_messpunkte_list.append(img_plot_messpunkte_gray)
#             cv2.waitKey(1)
#             count_img_messpunkte = 0
#             count_show_angle += 1
#     count_img_messpunkte += 1
#     # TODO=====
def run_cv(img, timestamp_img):
    """
    Pro-Frame Verarbeitung:
      - YOLO: Ball + Marker auslesen (inkl. best-ball Auswahl)
      - Rod-CV: Winkel/Translation pro Stange bestimmen
      - Logging:
          (1) bestehendes Gerüst: messwerte_stangen[name][...].append(...)
          (2) zusätzlich: frame_log_rows.append(row)  -> eine Zeile pro Frame mit ALLEM (wide)
    Voraussetzungen (global):
      - yolo_on, detector, show_all_balls, n_detected_rods, stangen_namen_arr, x_lines
      - messwerte_stangen, plot_on
      - frame_log_rows (list)
      - CV_stange(...)
    """

    global stangen_namen_arr, messwerte_stangen, count_img_messpunkte, count_show_angle, show_angle, n_detected_rods
    global frame_log_rows

    # ----------------------------
    # Frame index / row init
    # ----------------------------
    frame_idx = getattr(run_cv, "_frame_idx", 0)
    row = {
        "frame_idx": int(frame_idx),
        "ts": float(timestamp_img),
    }

    # ----------------------------
    # YOLO: Ball + Marker
    # ----------------------------
    ball_pos = None
    best_ball_conf = None
    marker_pos = None  # expected shape (n_detected_rods, 4) in xywh

    if yolo_on:
        observation = detector.get_observation(img)
        results = observation["detection_result"]
        r0 = results[0]

        boxes = r0.boxes.xywh.cpu().numpy()          # (N,4) float
        cls = r0.boxes.cls.cpu().numpy().astype(int) # (N,) int
        conf = r0.boxes.conf.cpu().numpy()           # (N,) float
        names = r0.names                              # {0:'Marker', 1:'Ball'}

        # indices
        ball_idx = np.where(cls == 1)[0]
        marker_idx = np.where(cls == 0)[0]

        row["n_ball"] = int(len(ball_idx))
        row["n_marker"] = int(len(marker_idx))

        # best ball
        best_ball_idx = None
        if len(ball_idx) > 0:
            best_ball_idx = int(ball_idx[np.argmax(conf[ball_idx])])
            ball_pos = boxes[best_ball_idx]
            best_ball_conf = float(conf[best_ball_idx])

        # put ball into row (stable columns)
        if ball_pos is not None:
            x_c, y_c, w, h = [float(v) for v in ball_pos.tolist()]
            row.update({
                "ball_x_c": x_c, "ball_y_c": y_c, "ball_w": w, "ball_h": h,
                "ball_conf": best_ball_conf,
                "ball_class_name": names.get(1, "Ball"),
            })
        else:
            row.update({
                "ball_x_c": "", "ball_y_c": "", "ball_w": "", "ball_h": "",
                "ball_conf": "", "ball_class_name": names.get(1, "Ball"),
            })

        # marker selection for rod translation seed
        if len(marker_idx) > 0:
            sorted_marker_idx = marker_idx[np.argsort(conf[marker_idx])[::-1]]  # high->low conf
            idx_best_conf = sorted_marker_idx[:n_detected_rods]
            marker_pos = boxes[idx_best_conf]
            # sort by x center so it matches rod order
            marker_pos = marker_pos[np.argsort(marker_pos[:, 0])]

        # optional visualization of all detected balls (non-blocking)
        if show_all_balls and len(ball_idx) > 0:
            img_draw = img.copy()
            for idx in ball_idx:
                x_c, y_c, w, h = boxes[idx]
                x_min = int(x_c - w / 2)
                y_min = int(y_c - h / 2)
                x_max = int(x_c + w / 2)
                y_max = int(y_c + h / 2)
                cv2.rectangle(img_draw, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            cv2.imshow("Baelle", cv2.resize(img_draw, (0, 0), fx=0.5, fy=0.5))
            cv2.waitKey(1)

    else:
        # stable columns even if yolo is off
        row.update({
            "n_ball": 0, "n_marker": 0,
            "ball_x_c": "", "ball_y_c": "", "ball_w": "", "ball_h": "",
            "ball_conf": "", "ball_class_name": "Ball",
        })

    # ----------------------------
    # Classic CV per rod
    # ----------------------------
    img_plot_messpunkte_gray = np.array([[]])
    if show_messpunkte_img_on:
        img_plot_messpunkte_gray = img.copy()
        if yolo_on and ball_pos is not None:
            x_c, y_c, w, h = ball_pos
            x_min = int(x_c - w / 2)
            y_min = int(y_c - h / 2)
            x_max = int(x_c + w / 2)
            y_max = int(y_c + h / 2)
            cv2.rectangle(img_plot_messpunkte_gray, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

    have_markers = (marker_pos is not None) and (len(marker_pos) == n_detected_rods)

    for idx_stange, name_stange in enumerate(stangen_namen_arr):
        # translation seed from YOLO marker center y if available
        if yolo_on and have_markers:
            pos_t_pixel = float(marker_pos[idx_stange, 1])
        else:
            pos_t_pixel = 0.0

        angle_mess, angle_gray, angle_gray_cut, _, _, translation_corr_interpoliert = CV_stange(
            img, pos_t_pixel, x_lines[idx_stange], idx_stange, img_plot_messpunkte_gray
        )

        # existing per-rod logging
        if plot_on:
            messwerte_stangen[name_stange]["angle_mess"].append(angle_mess)
            messwerte_stangen[name_stange]["angle_gray"].append(angle_gray)
            messwerte_stangen[name_stange]["angle_gray_cut"].append(angle_gray_cut)
            messwerte_stangen[name_stange]["trans_mess"].append(pos_t_pixel)
            messwerte_stangen[name_stange]["translation_corr_interpoliert"].append(translation_corr_interpoliert)
            messwerte_stangen[name_stange]["time"].append(timestamp_img)

        # frame-wide logging (one row per frame)
        prefix = name_stange
        row[f"{prefix}_angle_mess"] = float(angle_mess)
        row[f"{prefix}_angle_gray"] = float(angle_gray)
        row[f"{prefix}_angle_gray_cut"] = float(angle_gray_cut)
        row[f"{prefix}_trans_mess"] = float(pos_t_pixel)
        row[f"{prefix}_translation_corr_interpoliert"] = float(translation_corr_interpoliert)

    # ----------------------------
    # Visualization of messpunkte (keep your existing throttle)
    # ----------------------------
    if show_messpunkte_img_on:
        if count_img_messpunkte == 10:
            show_img(img_plot_messpunkte_gray, "messpunkte graycode")
            if save_img_messpunkte:
                img_messpunkte_list.append(img_plot_messpunkte_gray)
            cv2.waitKey(1)
            count_img_messpunkte = 0
            count_show_angle += 1
    count_img_messpunkte += 1

    # ----------------------------
    # Finalize per-frame row
    # ----------------------------
    frame_log_rows.append(row)
    run_cv._frame_idx = frame_idx + 1










# ---------------------------
#   READING IMAGES/FRAMES
# ---------------------------
# TODO
# statt live bilder der kamer werden hier gespeicherte bilder verwendet
# def read_img(path):
#     for datei in os.listdir(path):
#         if datei.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
#             bildpfad = os.path.join(path, datei)
#             img_mono_raw = cv2.imread(bildpfad)
#             img_mono_raw = cv2.cvtColor(img_mono_raw, cv2.COLOR_BGR2GRAY)
#             if linear_interpolation_on:
#                 img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
#             else:
#                 img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)
#             run_cv(img_mono, 0)

def read_img(path):
    files = sorted(
        [p for p in Path(path).iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".bmp",".tiff"}],
        key=lambda p: p.name
    )
    for frame_idx, p in enumerate(files):
        img_mono_raw = cv2.imread(str(p))
        img_mono_raw = cv2.cvtColor(img_mono_raw, cv2.COLOR_BGR2GRAY)  # TODO: verstehen, wie die Bilder vorliegen!!
        if linear_interpolation_on:
            img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
        else:
            img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)
        # img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR if linear_interpolation_on else cv2.INTER_NEAREST)

        # Optional: in run_cv als metadata durchreichen (z.B. über global)
        run_cv._current_path = str(p)

        run_cv(img_mono, timestamp_img=frame_idx)  # oder echter ts, falls vorhanden


# TODO
def show_img(img, name=" "):
    global scale, gamma
    h, w = img.shape[:2]
    img_scaled = cv2.resize(img, (int(w * scale), int(h * scale)))
    look_up = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    img_bright = cv2.LUT(img_scaled, look_up)
    cv2.imshow(name, img_bright)


# ---------------------------
#   SAVING MEASUREMENTS
# ---------------------------

# TODO
# Messergebnisse in csv datei speichern
def speichere_stangen_messwerte(stange_name, messwerte_stangen, messwerte_namen_arr):
    zeit_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    dateiname = rf"C:\Users\pfenning\PycharmProjects\legacy_Schwerdtfeger\Expertentrajektorien\messwerte_{stange_name}_{zeit_str}.csv"  # TODO speicherort csv datei
    werte_dict = messwerte_stangen[stange_name]
    zeilen_anzahl = max(len(liste) for liste in werte_dict.values())

    with open(dateiname, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(messwerte_namen_arr)  # Spaltennamen

        for i in range(zeilen_anzahl):
            row = []
            for messwert in messwerte_namen_arr:
                if i < len(werte_dict[messwert]):
                    row.append(werte_dict[messwert][i])
                else:
                    row.append("")
            writer.writerow(row)




# ---------------------------
#   PLOTTING
# ---------------------------

# TODO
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

    if yolo_on and plot_with_yolo:
        ax3.plot(trans_mess, label="Translation Yolo")
    if corr_on:
        # ax3.plot(translation_corr, label="Translation Korrelation")
        ax3.plot(translation_corr_interpoliert, label="Translation Korrelation")
    # ax3.plot(1, label="test")
    ax3.legend()
    ax3.grid(True)





# ---------------------------
#   MAIN-PROGRAM
# ---------------------------


# ---------------------------
#   MAIN-PROGRAM
# ---------------------------

# 1) Run acquisition / offline evaluation
if use_cam_on:
    BackGroundLoopSample()
else:
    read_img(read_img_path)

# 2) Output directory (where CSVs go)
out_dir = Path(test_ball_path)  # e.g. ...\data\raw\2026-02-12_17-01-08
out_dir.mkdir(parents=True, exist_ok=True)

# 3) Write "ALL-IN-ONE per frame" CSV (the new target artifact)
if yolo_on: frame_log_path = out_dir / "ball_detection.csv"
else: frame_log_path = Path(read_img_path) / "cv_legacy.csv"
if frame_log_rows:
    with frame_log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(frame_log_rows)
print("Wrote:", frame_log_path)

# 4) Optional: keep your other CSVs, if you still collect them
#    (Only if you actually still fill det_rows / frame_rows in run_cv)
if "det_rows" in globals():
    det_path = out_dir / "detections.csv"
    if det_rows:
        with det_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
            writer.writeheader()
            writer.writerows(det_rows)
        print("Wrote:", det_path)

if "frame_rows" in globals():
    frames_path = out_dir / "frames.csv"
    if frame_rows:
        with frames_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(frame_rows[0].keys()))
            writer.writeheader()
            writer.writerows(frame_rows)
        print("Wrote:", frames_path)

# 5) Optional: save images (only makes sense if img_list is actually filled)
if save_img and ("img_list" in globals()) and img_list:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_sub_dir = Path(save_dir) / f"img_{timestamp}"
    save_sub_dir.mkdir(parents=True, exist_ok=True)
    for i, img_i in enumerate(img_list):
        cv2.imwrite(str(save_sub_dir / f"frame_{i:04d}.png"), img_i)

if save_img_messpunkte and ("img_messpunkte_list" in globals()) and img_messpunkte_list:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_sub_dir = Path(save_dir_messpunkte) / f"img_messpunkte_{timestamp}"
    save_sub_dir.mkdir(parents=True, exist_ok=True)
    for k, img_k in enumerate(img_messpunkte_list):
        cv2.imwrite(str(save_sub_dir / f"frame_{k:04d}.png"), img_k)

# 6) Close camera only if it was used
if use_cam_on and ("cam" in globals()) and (cam is not None):
    cam.Close()

# 7) Plotting
if plot_on:
    # existing plots (per rod)
    for name_stange in stangen_namen_arr:
        plot_angle(name_stange)

    # optional: ball plots from the new "frame_log.csv"
    # (requires: import pandas as pd)
    if yolo_on:
        df = pd.read_csv(frame_log_path)

        dfb = df[(df["ball_x_c"].notna()) & (df["ball_x_c"] != "")].copy()
        dfb["ball_x_c"] = dfb["ball_x_c"].astype(float)
        dfb["ball_y_c"] = dfb["ball_y_c"].astype(float)

        plt.figure()
        plt.plot(dfb["ball_x_c"], dfb["ball_y_c"])
        plt.gca().invert_yaxis()  # WICHTIG: Bildkoordinaten haben Ursprung oben links
        plt.xlabel("x [px]")
        plt.ylabel("y [px]")
        plt.title("Ball trajectory (image coordinates)")
        plt.axis("equal")  # gleiche Skalierung in x und y
        plt.grid(True)

        # # keep only frames with ball_x_c filled
        # dfb = df[(df["ball_x_c"].notna()) & (df["ball_x_c"] != "")].copy()
        # if not dfb.empty:
        #     dfb["ball_x_c"] = dfb["ball_x_c"].astype(float)
        #     dfb["ball_y_c"] = dfb["ball_y_c"].astype(float)
        #     dfb["ball_conf"] = dfb["ball_conf"].astype(float)
        #
        #     plt.figure()
        #     plt.plot(dfb["frame_idx"], dfb["ball_x_c"], label="ball_x_c")
        #     plt.plot(dfb["frame_idx"], dfb["ball_y_c"], label="ball_y_c")
        #     plt.legend()
        #     plt.grid(True)
        #
        #     plt.figure()
        #     plt.plot(dfb["frame_idx"], dfb["ball_conf"], label="ball_conf")
        #     plt.legend()
        #     plt.grid(True)

    plt.show()

# 8) Save rod measurements (existing function)
if save_messergebnisse and plot_on:
    speichere_stangen_messwerte("Keeper_W", messwerte_stangen, messwerte_namen_arr)

# 9) Debug output (optional)
if debug_on and use_cam_on:
    print(
        f"Timestamps:\n"
        f"  Zeit zw frames (Cam): {delta_cam_list}\n"
        f"  loop-end-ts: {host_end_ts_list}\n"
        f"  Loop-Dauer: {host_loop_duration}\n"
    )
    print("MaxNumBuffer:", cam.MaxNumBuffer.GetValue())

#
# # TODO main-funktion
# if use_cam_on:
#     # Liveaufnahmen
#     # cProfile.run("BackGroundLoopSample()") # um Laufzeiten der funktionen zu messen
#     BackGroundLoopSample()  # ruft grabbing-loop auf
#     # cam.StopGrabbing()
# else:
#     # bilder aus ordner laden
#     read_img(read_img_path)  # ordner in dem bilder gespeichert sind
#
# # ----- CSV schreiben (nachdem det_rows gefüllt wurden) -----
# out_dir = Path(test_ball_path)  # test_ball_path kann str sein
# out_dir.mkdir(parents=True, exist_ok=True)
#
# det_path = out_dir / "detections.csv"  # das ist eine DATEI, kein Ordner!
#
# if det_rows:
#     with det_path.open("w", newline="", encoding="utf-8") as f:
#         writer = csv.DictWriter(f, fieldnames=list(det_rows[0].keys()))
#         writer.writeheader()
#         writer.writerows(det_rows)
#
# print("Wrote:", det_path)
#
#
#
# # bilder und messergebnisse speichern
# if save_img:
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     save_sub_dir = os.path.join(save_dir, f"img_{timestamp}")
#     os.makedirs(save_sub_dir, exist_ok=True)
#     for i, img_i in enumerate(img_list):
#         filename = os.path.join(save_sub_dir, f"frame_{i:04d}.png")
#         cv2.imwrite(filename, img_i)
# if save_img_messpunkte:
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     save_sub_dir = os.path.join(save_dir_messpunkte, f"img_messpunkte_{timestamp}")
#     os.makedirs(save_sub_dir, exist_ok=True)
#     for k, img_k in enumerate(img_messpunkte_list):
#         filename = os.path.join(save_sub_dir, f"frame_{k:04d}.png")
#         cv2.imwrite(filename, img_k)
#
# cam.Close()
#
# # TODO=====
# # Ergebnisse plotten
# if plot_on:
#     for idx_stange, name_stange in enumerate(stangen_namen_arr):
#         plot_angle(name_stange)  # TODO: FUnktionsaufruf von oben!!
#
#     if show_all_balls:
#         df = pd.read_csv("data/raw/test_ballerkennung/frames.csv")
#         # Ball vorhanden filtern
#         dfb = df[df["ball_x_c"].notna() & (df["ball_x_c"] != "")].copy()
#         dfb["ball_x_c"] = dfb["ball_x_c"].astype(float)
#         dfb["ball_y_c"] = dfb["ball_y_c"].astype(float)
#         dfb["ball_conf"] = dfb["ball_conf"].astype(float)
#
#         plt.figure()
#         plt.plot(dfb["frame_idx"], dfb["ball_x_c"], label="ball_x_c")
#         plt.plot(dfb["frame_idx"], dfb["ball_y_c"], label="ball_y_c")
#         plt.legend()
#         plt.grid(True)
#
#         plt.figure()
#         plt.plot(dfb["frame_idx"], dfb["ball_conf"], label="ball_conf")
#         plt.legend()
#         plt.grid(True)
#
#     plt.show()
#
# if save_messergebnisse and plot_on:
#     speichere_stangen_messwerte("Keeper_W", messwerte_stangen,
#                                 messwerte_namen_arr)  # TODO für die angegebene stangen werden daten in csv datei gespeichert
#
# if debug_on:
#     # print(
#     #     "Zeit zwischen zwei Bildern in schleife gemessen [s]:")  # zeit zwischen zwei durchläufen in grabbing loop gemessen
#     # print(t_diff_list)
#     # t_diff_list.pop(0)
#     # print(f"Maximaler Zyklus: {max(t_diff_list)} s")
#     # print(f"Minimaler Zyklus: {min(t_diff_list)} s")
#     # print(f"Durchschnittlicher Zyklus: {np.mean(t_diff_list)} s")
#     # diffs = [img_timestamp_list[i + 1] - img_timestamp_list[i] for i in range(len(img_timestamp_list) - 1)]
#     # print(
#     #     "zeit zwischen startzeitpunkten exposure time [ns]")  # zeit zwischen begin exporsuretime zwischen zwei aufeinanderfolgendenen bildern (von kamera)
#     # print(diffs)
#     # print("Sleep Time [s]")  # zeit die gewartet wurde
#     # sleep_time_list.pop(0)
#     # print(sleep_time_list)
#
#
#     print(f"Timestamps: \n "
#           f"Zeit zw frames (Cam): {delta_cam_list} \n "
#           f"loop-end-ts: {host_end_ts_list} \n "
#           # f"sleep-time: {sleep_time_list} \n"
#           f"Loop-Dauer: {host_loop_duration}")
#     #loop-start-ts: {ts_host_receive_list} \n
#     print("MaxNumBuffer: ", cam.MaxNumBuffer.GetValue())