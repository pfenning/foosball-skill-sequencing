




def main():

    """

    !!!!
        So schreiben, dass das PRO RUN durchgeführt wird --> das kann dann in batch-process für alle Ordner aufgerufen werden
    !!!!

    Alles schon in richtige Ordnerstruktur!!

    0. raw-chunks pre-processen -> aufsplitten und in buffer füllen?
    1. images als raw-numpy-arrays EINZELN übergeben in die folgenden Funktionen --> Iteration über frames
    2. video erstellen? (Menschen-lesbar)
        kann man flexible fps annehmen? kann aus frames.csv ausgelesen werden
    4. skills untrimmed:
        4.1. legacy-cv durchführen für transl + rot
        4.2. ball-detection mit YOLO
        4.3. FILTER anwenden
        4.4. metadaten FÜR ALLES korrekt ablegen
        4.5. state-space-vector daraus ableiten!
            # ACHTUNG: ball+rod-Detection noch OHNE Filter, aber state-space dann GEFILTERT! (sonst überbestimmt)
    5. calibration-basis korrekt ablegen (richtige Ordnerstruktur)

    :return:
    """


    return 0

"""

run_acquisition.py nutzen mit --process-existing, aber Balldetektion hinzufügen! Und OHNE PLOTS
- run_cv_legacy -> run_cv_legacy
- ball_detection (einbauen)
ABER halt nur spezifische Werte davon auch in csv speichern!!
Final muss dann auch noch der Speicherort der erstellten CSV angepasst werden.!

- run_id  --> in Titel von state_space_vector

<run-id>_state_space_EXTENDED_UNFILTERED
    - frames.csv
        - frame_idx
        - chunk_id,
        - index_in_chunk,
            - (ts_cam_ns),  ??? wahrscheinlich reicht delta_cam
        - delta_cam_ns,
    Run-CV-legacy:
        - bar_3
            - x_line_mm  <-- mit world-scaling bestimmen
            - y_trans_px	
            - y_trans_mm  <-- mit ROD-scaling bestimmen
            - angle_combined_unwrapped_deg
        - bar_5
            - x_line_mm  <-- mit world-scaling bestimmen
            - y_trans_px	
            - y_trans_mm  <-- mit ROD-scaling bestimmen
            - angle_combined_unwrapped_deg
        - bar_2
            - x_line_mm  <-- mit world-scaling bestimmen
            - y_trans_px	
            - y_trans_mm  <-- mit ROD-world-scaling bestimmen
            - angle_combined_unwrapped_deg
        - bar_1
            - x_line_mm  <-- mit world-scaling bestimmen
            - y_trans_px	
            - y_trans_mm  <-- mit ROD-world-scaling bestimmen
            - angle_combined_unwrapped_deg
    Run-YOLO-detection:
        - ball (lediglich best-ball aus yolo-detection)	
            - ball_x_px	
            - ball_x_mm	 <-- mit world-scaling bestimmen
            - ball_y_px
            - ball_y_mm <-- mit world-scaling bestimmen
    
Aus YOLO und auch aus legacy-cv entstehen sooo viele Nebenprodukte, die ich gar nicht brauche für mein Problem. 

Was man nur für den Filter braucht:
    - frames.csv:
        - frame_idx
        - delta_cam_ns * 10^(-9)        (dT in sec)
    Run-CV-legacy:
        - bar_3
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_5
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_2
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_1	
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
    Run-YOLO-detection:
        - ball (lediglich best-ball aus yolo-detection)	
            - ball_x_mm
            - ball_y_mm

Hier dann beide Filter drauf anwende, Metadaten müssen dazugelegt werden!!

    (muss schon gefiltert sein)
    (Ableitungen mit dem delta_cam_ns Vektor)
Finaler State-space vector:     (erstmal ohne Relativität zum Ball)
    s_t = [Q  X]
        Q = [q_i  q_i_dot]  (x_i = const)
            ..mit q_i = [y_i  theta__i]
        X = [x_ball  x_ball_dot  y_ball  y_ball_dot]

    Also final:
        
"""