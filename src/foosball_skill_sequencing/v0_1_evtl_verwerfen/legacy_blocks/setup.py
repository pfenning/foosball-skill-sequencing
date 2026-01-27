# import pypylon.pylon as py # VON LEONI, WAR DRIN!!
import numpy as np
import time
import cv2

# import torch # HAB ICH AUSKOMMENTIERT, WAR EIG DRIN!!
# from scipy.signal import triang

# verbesserter Import, nicht mehr Original (Original oben auskommentiert)
# try:
#     import pypylon.pylon as py
#     PYLON_AVAILABLE = True
# except ImportError:
#     py = None
#     PYLON_AVAILABLE = False
# try:
#     from scipy.signal import tukey, triang
# except ImportError:
#     # SciPy-Standardpfad über windows
#     from scipy.signal.windows import tukey, triang

# meine funktionen
# from __cv_functions import *
#from utilities.system_interfaces.state_estimation.object_detector_maker import ObjectDetector



##############----- Flags -----#####################################
use_cam_on = true # Bilder über Kamera
use_corr_on = true # korrelation für translation
if use_corr_on: corr_on = True
yolo_on = False
corr_interpolation_on = True
linear_interpolation_on = True

# Plot einschalten
plot_on = True # Rotations und translation über zeit
plot_corr_on = False # plot der korrelation, für jedes bild und jede stange im bild

# ergebnisse in csv datei speichern
save_messergebnisse = True  # wenn True muss auch plot_on true sein

# nur für Yolo:
show_ball_pos = False # BB von einem ball anzeigen
show_all_balls = False # BB von allen Bällen anzeigen


# Bilder speichern

save_img = True # wenn true muss auch img_list_on true sein
if save_img:
    img_list_on = True
    img_list = []# liste aller Bilder

save_img_messpunkte = False
if save_img_messpunkte:
    img_messpunkte_list = []
save_img_in_loop = False
img_counter = 0

show_messpunkte_img_on = True  # kostet ca 0.5 ms #TODO
show_barcode_on = False



##########----- schleifen-beginner -----############################
count_img_messpunkte = 0
count_show_angle = 0
show_angle = 0














# #########----- kreuzkorrelation -----###############################
"""CONFIGS/cv/rods_and_markers.yaml"""
# # Marker referenz für Kreuzkorrelation (Referenzsignal)
# ref_marker = np.array(
#     [17.875, 18.25, 22.375, 33.375, 53.75, 76.5, 84.75, 87.5, 80.375, 55., 21.875, 18., 22., 29.875, 49., 74.5, 85.625,
#      88.375, 88.5, 89.25, 89.625, 89.75, 89.5, 89.625, 89.625, 89.125, 89., 88.875, 88.5, 88.375, 88.875, 89., 88.875,
#      86.875, 73.25, 38.875, 20.875, 21.25, 26.625, 39.875, 66.25, 82., 87.625, 87.75, 77.25, 39.125, 18.25, 21.875,
#      25.875, 33.375, 61.625, 83.125, 89.375, 87.875, 82.25, 51.625, 14.875, 17.125, 18.625, 19.875, 19.25, 18.375,
#      18.875, 22.75, 31.5, 51.5, 78.625, 85.5, 89.5, 89.25, 89.875, 90.25, 89.75, 88., 82., 57., 28.5, 27., 38.375])
# line_width = 10 # breite über die gemittelt wird (zur bestimmung der pixelreihe entlang stangenmitte)

"""artifacts/"""
# # X-Position der einzelnen Stangen (Mittelline der Stange) Reihenfolge wie stangen_namen_arr
# x_lines = [ 138,  466,  798, 1130, 1296] # [132, 466, 800, 1128, 1296]


# ############----- gray-code -----##############################
"""configs/cv/graycode.yaml"""
# Parameter Graycode
# y offset zwischen mittelpunkt translations- und Rotationsmarker
# o_m_list_mid = [230, 105 + 43.75, 94 + 43.75, 78 + 43.75, 106 + 43.75] # Halbe Höhe Translations Marker (Offset Korrelationsmessug)
# o_c = 40
# n_b = 3  # number of graycode bits
# n_ph = 5  # Bit das für phasenbestimmung verwendet wird
# s_m_all = 13 # höhe bits des Graycodes im bild [px]
# d_y_phasenmessung = 3  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in y richtung
# d_x_phasenmessung = 20  # Fenster Phasenbestimmung über DFT: hälfte des betrachteten bereichs in x richtung
# T_s_1 = 16  # Signalperiode des musters des 5. bits des graxcode in px (benötigt für bestimmung der Phasenverschiebung)





#######################################################################
############## MAPPING ################################################
#######################################################################

############----- camera-einstellungen -----############################
"""configs/camera/basler_default.yaml"""
# cam_px_width = 1432 # Auflösung Kamera
# cam_px_height = 900 # Auflösung Kamera
# fps = 250
# frame = 0 # ???????????????????????????????
# t_last = time.perf_counter() # ??????????????


###########----- parameter kamera-kalibrierung -----#####################
# bestimmt wie in https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html

"""CONFIGS/calibration/homography_manual.yaml"""
# intrinsische Matrix
# mtx = np.array(
#     [[1195.287996083488, 0.0, 714.1160675128059], [0.0, 1195.3607722975166, 465.0606195428611], [0.0, 0.0, 1.0]],
#     dtype=np.float64)
# Parameter Distortion
# dist = np.array(
#     [[-0.24721346511426412, 0.14014957771500655, -0.0002843665058669291, -0.0001597320820197571, -0.05951195266838708]],
#     dtype=np.float64)

"""artifacts/calibrations/calib_<run_id>/arrays"""
# angepasste Matrix
h, w = cam_px_height, cam_px_width # in configs/camera/basler_default.yaml
# camera_mtx, roi = cv2.getOptimalNewCameraMatrix( # wird in calibrator.py ausgeführt
#     mtx,
#     dist,
#     (w, h),
#     0,# cv2.CV_32FC1 -> map 1 & 2 -> x, y Koordinaten in float 32 -> für kombination mit Homographiecv2
#     (w, h))

"""calibrator.py"""
# # Precomputed Map zur Zeitoptimierung
# map1, map2 = cv2.initUndistortRectifyMap(
#     cameraMatrix=mtx,
#     distCoeffs=dist,
#     R=None,
#     newCameraMatrix=camera_mtx,
#     size=(w,h),
#     cv2.CV_32FC1
# ) # cv2.CV_32FC1 -> map 1 & 2 -> x, y Koordinaten in float 32 -> für kombination mit Homographie
# xx, yy = np.meshgrid(np.arange(w), np.arange(h))
# dst_coords = np.stack([xx, yy, np.ones_like(xx)], axis=-1)  # in homogenen Koordinaten

"""artifacts/calibtraions/calib_<run_id>/arrays/"""
# # Homographie
# H = np.array([[ 9.81229410e-01,  5.62657710e-03, -2.72841422e+00],
#               [-5.95571347e-03,  1.00104667e+00,  4.07303666e-01],
#               [-1.49578889e-05,  4.19580693e-06,  1.00000000e+00]], dtype=np.float64)
# #H = np.array([[1.02245593e+00, 1.88124298e-02, -1.56993272e+01],
# #              [1.85308898e-03, 1.02371112e+00, -4.03306145e+00],
# #              [2.25162696e-06, 2.43380579e-05, 1.00000000e+00]], dtype=np.float64)

# H_inv = np.linalg.inv(H)
# src_coords_calibrated = dst_coords @ H_inv.T
# src_coords_calibrated[..., 0] /= src_coords_calibrated[..., 2]
# src_coords_calibrated[..., 1] /= src_coords_calibrated[..., 2]
# map1_combined = cv2.remap(map1, src_coords_calibrated[..., 0].astype(np.float32),
#                           src_coords_calibrated[..., 1].astype(np.float32), cv2.INTER_LINEAR)
# map2_combined = cv2.remap(map2, src_coords_calibrated[..., 0].astype(np.float32),
#                           src_coords_calibrated[..., 1].astype(np.float32), cv2.INTER_LINEAR)
# if linear_interpolation_on:
#     map_combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.float32)
# else:
#     map_combined = np.stack([map1_combined, map2_combined], axis=-1).astype(np.int16)



###########----- KAMERA VERBINDEN -----############################
# if use_cam_on and not PYLON_AVAILABLE:
#     raise RuntimeError("Pylon nicht verfügbar – lokaler Testmodus line 246")
cam = py.InstantCamera(py.TlFactory.GetInstance().CreateFirstDevice())
cam.Open()
cam.UserSetSelector.Value = "Default"
cam.UserSetLoad.Execute()

"""basler_device.py"""
# cam.ExposureTime.Value = 3500  # Belichtungszeit in Mikrosekunden TODO
# cam.AcquisitionFrameRateEnable.Value = True
# cam.AcquisitionFrameRate.Value = fps
# cam.PixelFormat.Value = 'Mono8' # bildformat für übertragung an pc 'BayerRG8' # 'RGB8' # 'Mono8'

"""configs/camera/basler_default.yaml"""
# # RIO Kamera setzten
# cam.Width.Value = 1432
# cam.Height.Value = 900
# cam.OffsetX.Value = 24
# cam.OffsetY.Value = 96
# width/height müssen ein Vielfaches von 2/4/8 sein
# offsets müssen step-size erfüllen

#########----- pop-up kamera-bild? -----#############################
# Bilddarstellung - show_img(img, name = " ")
scale = 0.5  # Größe
gamma = 1  # 0.3 # Hellikeit < 1 heller, > 1 dunkler




########################################################################
################## STATE ESTIMATION? ####################################
#########################################################################

##########-----setup detection -----##################################
if yolo_on:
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

##############----- observations -----###################################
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
n_detected_rods = 5 # Anzahl Stangen mit Markern die im bild zu sehen sind

stangen_namen_arr = ["Keeper_W",
                     # "Defense_W",
                     "Offense_B",
                     # "Mid_W",
                     "Mid_B",
                     # "Offense_W",
                     "Defense_B",
                     "Keeper_B",
                     ]


########################################################################
################## OUTPUt ##############################################
########################################################################

# ###########----- debug-parameter -----##############################
# debug_on = True
# t_diff_list = []
# img_timestamp_list = []
# sleep_time_list = []


############----- output angaben -----##############################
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
messwerte_stangen = {name: {messwerte: [] for messwerte in messwerte_namen_arr} for name in stangen_namen_arr} # Array in dem für jede stange jeweils ein Array für alle messwerte liegt

### kamera output
# save_dir = r"C:\Users\schwerdtfeger\Desktop\Expertentrajektorien\img" # TODO
# save_dir_messpunkte = r"C:\Users\schwerdtfeger\Desktop\Expertentrajektorien\img_messpunkte" # TODO

