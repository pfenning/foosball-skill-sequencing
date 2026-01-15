import yaml
from project_pfenning._scripts.rdm_manager import RDMManager
from src.legacy.detection import KickerVision


# Pylon Importe hier...

def main():
    # 1. Config laden
    with open("config/settings.yaml", "r") as f:
        config = yaml.safe_load(f)

    # 2. Komponenten initialisieren
    rdm = RDMManager()
    vision = KickerVision(config)

    # 3. Kamera-Setup (Legacy Code aus CV_statedetection)
    # cam = pypylon.pylon.InstantCamera(...)

    print("Starte Aufnahme. Drücke Strg+C zum Beenden.")

    try:
        while True:
            # frame = cam.GrabOne(...)

            # Bild verarbeiten
            # coords = vision.process_frame(frame)

            # Beispiel-Daten für RDM
            dummy_data = {"pos_x": [1, 2, 3], "angle": [10, 11, 12]}
            meta = {"mode": "acquisition", "experimenter": "Master_Student"}

            # Speichern (Schritt 1 & Forschungsdatenmanagement)
            rdm.save_trial(dummy_data, meta)

    except KeyboardInterrupt:
        print("Aufnahme gestoppt.")


if __name__ == "__main__":
    main()