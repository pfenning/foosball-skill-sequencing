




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