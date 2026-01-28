- functions bleiben testbar
- scripts bleiben "Werkzeugkasten"


Block 1 (mapping.py)
    Input:      Rohbild Mono8 (Kamera)
    Output:     geometrisch korrigiertes Bild
    Artefakte:  mtx, dist, H, map_combined

Block 2 (acquisition.py)
    Input:      Hardware oder Dataset-Ordner
    Output:     Stream Frame(img, timestamp)
    Abbruch:    Enter (Live)

Block 3 (state_estimation.py)
    Input:              gemapptes Bild
    Output:             pro Stange {translation, angle} + optionale Debug-Visualisierung
    Kernalgorithmen:    Korrelation + Graycode + DFT-Phase

Block 4 (output_logging.py)
    Input:      Messwerte pro Frame
    Output:     CSV + Plots + optional gespeicherte Bildsequenzen

Und danach in main.py: „Systemintegration / Pipeline-Orchestrierung“.