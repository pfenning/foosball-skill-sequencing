


"""

    Hier muss die Funktion/Rechnung für die Umrechnung von px in Weltkoordinaten entstehen.

    Wird von Ball und Rod gleich aufgerufen, aber INPUT ist anders/individuell!

    Input:
        px-Koordinaten (x + y)
        !! Gucken, was man alles braucht !! (min, max, usw)
    Output:
        mm-Koordinaten (x, y)

"""


"""
Funktion 1: get_ball_min_max
    - Die passenden min und max Werte für die Rechnung einlesen aus /artifacts/ und ball-calibration
    - Anordnung der Werte innerhalb der arrays aus "case_order.npy" (gibt die Zeilen), Spalten: [x, y]
    - Vorbereitung: (Mittelung der Werte, damit mögliches Rauschen etwas ausgeglichen wird)
        px:
            x_min_px = (x_px_top_left + x_px_bottom_left) / 2
            x_max_px = (x_px_top_right + x_px_bottom_right) / 2
            y_min_px =  (y_px_top_left + y_px_top_right) / 2
            y_max_px = (y_px_bottom_left + y_px_bottom_right) / 2
        mm:
            x_min_mm = (x_mm_top_left + x_mm_bottom_left) / 2
            x_max_mm = (x_mm_top_right + x_mm_bottom_right) / 2
            y_min_mm =  (y_mm_top_left + y_mm_top_right) / 2
            y_max_mm = (y_mm_bottom_left + y_mm_bottom_right) / 2
    - Berechnung:
        o_x = (x_max_px + x_min_px) / 2 
        o_y = (y_max_px + y_min_px) / 2
        k_x = (x_max_mm - x_min_mm) / (x_max_px - x_min_px)
        k_y = (y_max_mm - y_min_mm) / (y_max_px - y_min_px)
    return:
        o_x
        o_y
        k_x
        k_y
"""

"""
Funktion 2: get_rod_min_max
    - Die passenden min und max Werte für die Rechnung einlesen aus /artifacts/ und calib-rods..
    - Annahme ist, dass die x-Position unverändert bleibt, KANN ABER AUCH UMGERECHNET WERDEN!
    - das ist Stangen-UNABHÄNGIG und kann dann pro Stange aufgerufen werden.
    
    
    o_x = []
    o_y = []
    k_x = []
    k_y = []
    für jeden index in den arrays jeweils berechnen und appenden:
    - Berechnung:
        o_x = (x_max_px + x_min_px) / 2 
        o_y = (y_max_px + y_min_px) / 2
        k_x = (x_max_mm - x_min_mm) / (x_max_px - x_min_px)
        k_y = (y_max_mm - y_min_mm) / (y_max_px - y_min_px)
    return: (sind Vektoren)
        o_x
        o_y
        k_x
        k_y
"""

# !!!! ACHTUNG
    # berechne zB die y-Position der Stangen einmal mit der Ball- und dann mit der Stangen-Skalierung. MUSS ANNÄHERND GLEICH SEIN, SONST IRGENDWO FEHLER!
    # hier TEST schreiben mit fikitver Position auf dem Feld
    # Ergebnis printen!

"""
Funktion 3: x_lines_mm
    - die x_lines_px sind aus Kalibrierung FIX, dh. es muss keine Skalierung berechnet werden. (werden also aus der homography-calib aus den /artifacts/ ausgelesen!) 
    - mm
    return:
        x_lines_mm
"""