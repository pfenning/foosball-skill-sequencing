import threading
import numpy as np
import matplotlib.pyplot as plt
import traceback
import time
import random
import os
import cv2
import cProfile
# import torch # HAB ICH AUSKOMMENTIERT, WAR EIG DRIN!!
from datetime import datetime
import csv
import math
try:
    import pypylon.pylon as py
    PYLON_AVAILABLE = True
except ImportError:
    py = None
    PYLON_AVAILABLE = False
try:
    from scipy.signal import tukey, triang
except ImportError:
    # SciPy-Standard-Pfad über windows
    from scipy.signal.windows import tukey, triang



        # ### HIER KOMMT ALLES ZUSAMMEN:
        # # konfig laden
        # # io + functions verbinden
        # # logging
        # # run-command
        # """
        # load_config(), validate_config(), Orchestrierung und Run-Metadaten schreiben.
        # -> importiert io_hardware und functions
        # """
        #
        # # load_json(path) -> dict
        # # load_configs(camera_path, transforms_path, calibration_path) -> dict
        # # validate_config(cfg) -> None (wirft verständliche Exceptions)
        #
        # # translation.method: "correlation" oder "yolo"
        # # translation.interpolation: "none" | "linear"
        # # capture.source: "camera" | "folder"
        # # output.images.mode: "none" | "buffer" | "stream"
        #
        # # Enthält nur:
        # #     Programmstart / Einstiegspunkt
        # #     Einlesen/Erzeugen von “Settings/Flags”
        # #     Erzeugen von Objekten (z. B. Kamera)
        # #     Aufruf der Pipeline-Funktionen
        # #     Anzeigen/Speichern/Logging
        #
        # import foosball_skill_sequencing.calibration.__CV_statedetection
        # import foosball_skill_sequencing.calibration.__cv_functions
        #
        # """
        # Flags und Parameter hier ändern!
        #     als <params> an Funktionen übergeben
        # """


"""
Aus __CV_statedetection.py
"""
def main():
    if use_cam_on:
        # Liveaufnahmen
        # cProfile.run("BackGroundLoopSample()") # um Laufzeiten der funktionen zu messen
        BackGroundLoopSample()  # ruft grabbing-loop auf
        cam.StopGrabbing()
    else:
        # bilder aus ordner laden
        read_img(
            r"C:\Users\schwerdtfeger\Desktop\Expertentrajektorien\img\img_20251215_164146")  # TODO ordner in dem bilder gespeichert sind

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
        speichere_stangen_messwerte("Keeper_W", messwerte_stangen,
                                    messwerte_namen_arr)  # TODO für die angegebene stangen werden daten in csv datei gespeichert
    # "Keeper_B":1,
    #             "Defense_B":2,
    #             "Offense_W":3,
    #             "Mid_B":5,
    #             "Mid_W":5,
    #             "Offense_B":3,
    #             "Defense_W":2,
    #             "Keeper_W":1
    if debug_on:
        print(
            "Zeit zwischen zwei Bildern in schleife gemessen [s]:")  # zeit zwischen zwei durchläufen in grabbing loop gemessen
        print(t_diff_list)
        diffs = [img_timestamp_list[i + 1] - img_timestamp_list[i] for i in range(len(img_timestamp_list) - 1)]
        print(
            "zeit zwischen startzeitpunkten exposure time [ns]")  # zeit zwischen begin exporsuretime zwischen zwei aufeinanderfolgendenen bildern (von kamera)
        print(diffs)
        print("Sleep Time [s]")  # zeit die gewartet wurde
        print(sleep_time_list)




'''
Variablen:
    use_cam_on
    safe_img
    save_dir
    img_list
    save_img_messpunkte
    img_messpunkte_list
Functions:
    BackGroundLoopSample()
    read_img()
'''
