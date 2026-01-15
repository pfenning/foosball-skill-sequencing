TRENNUNG VON CODE UND DATEN ABOSLUT WICHTIG!!!
    Deswegen sollte zB. </03_processing/> auf </data/raw/> zugreifen und in </data/processed/> schreiben/ablegen

/master_thesis_kicker
│
├── data/                       # Zentrales Forschungsdatenmanagement
│   ├── raw/                    # Unveränderte Rohdaten (Bilder/Trajektorien)
│   ├── processed/              # Bereinigte/Sequenzierte Daten
│   └── metadata/               # JSON/YAML Sidecar-Files zu jedem Experiment
│
├── models/                     # DMP-Parameter, ML-Checkpoints (Abschnitt 2 & 3)
│
├── src/                        # Der eigentliche Quellcode
│   ├── core/                   # Gemeinsame Basis-Funktionen
│   │   └── rdm_manager.py      # Zentrales Logging von Metadaten
│   ├── legacy_cv/              # Unberührte CV-Anteile (Refactoring der cv_functions.py)
│   │   ├── detection.py        # Logik aus CV_statedetection.py
│   │   └── calibration.py      # H-Matrix & Kamera-Parameter (mtx, dist)
│   ├── acquisition/            # 1) Trajektorienaufnahme (Pylon-Wrapper)
│   ├── modeling/               # 2) Modellierung (DMPs)
│   ├── ml_sequencing/          # 3) Trajektoriensequenzierung
│   ├── simulation/             # 4) Simulation (Safety & Training)
│   └── hardware/               # 5) Motor-Ansteuerung (Echtzeit-Kommunikation)
│
├── config/                     # Konfigurationsdateien (H-Matrix, Kamera-FPS etc.)
├── main_acquisition.py         # Einstiegspunkt für Punkt 1
└── main_control.py             # Einstiegspunkt für Punkt 5