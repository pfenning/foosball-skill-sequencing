# Foosball-Skill-Sequencing


Einstieg in den Code:

1. ``configs/paths_local.yaml`` :
   1. ``dataset_root`` anpassen 
   2. ``network_root`` anpassen... TODO: muss ich das wirklich? wofür? 

















===========================================================

Ausführungscode zugehörig zu dem Datensatz "foosball-skill-sequencing". 
Beinhaltet:
1. Kalibrierung des Aufnahmesystems
2. Aufnahmeprotokoll der Daten
3. Verarbeitung der Daten





## How-To Kamera-Setup

* welche Kamera? Welches Objektiv?
* welche Einstellungen gewählt?





## Anforderung an Ausführung
* braucht unbedingt eine SSD als direkt Speicherort, damit die 250 fps garantiert werden können!!




## How-To Kalibrierungen (calibration_runs)

Was der Code macht:
1. undistorted Bild berechnen (``base_und``)
2. Aufforderung, die Points auszuwählen
   3. nutzt ``base_und``
   4. berechnet ``H``
3. saving images as overlay of points onto undistorted image
4. 


Reihenfolge für pick-points:
1. Top-Left = (0,0)
2. (w-1,0) = Top-Right
3. (0,h-1) = Bottom-Left 
4. (w-1,h-1) = Bottom-Right









## How-To Aufnahmesession (acquisiton_run)

* Voraussetzung:
  * paths_local an eigenes Projekt anpassen

1. paths aufsetzen (an // oder \\ denken..ersetzen!!)
2. unbedingt mit ```--record --new-skill --new-session``` anfangen!!!
3. für die runs danach KEIN ``--new-session`` mehr benutzen










## How-To Aufbereitung der aufgenommenen Daten (posthoc-processing)

* erster Aufbereitungsschritt ALLER aufgenommenen Skills -- Detektion der Rot+Transl+Ball
* manuelles Aussortieren der invaliden skills
  * Skill vollständig abgebildet in Video?
  * individuelles Skill-Ziel erreicht?
* manuelles Trimmen der valid skills

* Important note: es werden ROHdaten aufgenommen. Um die fps zu erreichen, werden die frames NICHT kalibriert beim Aufzeichnen, bzw abspeichern!




## How-To Verarbeitung der Daten für finalen Datensatz










## How-To Anwendung in Simulation








## How-To Anwendung an realem Tisch






















Aufgabe beschreiben, was genau ist die Rolle vom Repo/dem Code in der Aufgabe?
# Ordnerstruktur
# Ausführungsanweisungen (wie man neue Session startet)
     * Pfade erstetzen zB


## NICHT MEHR AKTUELL:

PROJECT_ROOT/
├─ pyproject.toml
├─ README.md
├─ LICENSE
├─ CITATION.cff
├─ .gitignore
│
├─ configs/
│  ├─ camera/
│  │  ├─ basler_default.yaml
│  │  └─ roi_1432x900.yaml
│  ├─ calibration/
│  │  ├─ intrinsics_template.yaml
│  │  └─ board_definition.yaml
│  ├─ cv/
│  │  ├─ rods_and_markers.yaml
│  │  ├─ graycode.yaml
│  │  └─ detection_yolo.yaml
│  ├─ acquisition/
│  │  ├─ run_template.yaml
│  │  └─ storage_policy.yaml
│  └─ paths_local.example.yaml
│
├─ data/
│  ├─ raw/                                      # unverändert, nur append-only
│  │    └─ <project>/<date>/<run_id>/
│  │        ├─ raw_frames/
│  │        │  ├─ frame_000001.png              # optional; oder chunked video/container
│  │        │  └─ ...
│  │        ├─ raw_stream/
│  │        │  ├─ camera_packets.bin             # optional (wenn du device-level sichern willst)
│  │        │  └─ ...
│  │        ├─ manifests/
│  │        │  ├─ checksums.sha256
│  │        │  └─ file_inventory.csv
│  │        └─ metadata/
│  │           ├─ run_metadata.json
│  │           ├─ config_snapshot.yaml          # exakt verwendete Config (frozen)
│  │            └─ environment.json             # python, pip freeze, git hash, hostname, os
│  ├─ interim/                                  # temporär / Zwischenergebnisse (optional)
│  ├─ processed/                                # bereinigte/kalibrierte Signale
│  └─ derived/                                  # Features, Trajektorien, Dataset-Splits, etc.
│       └─ <project>/<date>/<run_id>/
│           ├─ tables/
│           │  ├─ frames.parquet                # frame-level metadata (ts, exposure, dropped?)
│           │  ├─ rods.parquet                  # pro frame x rod: angle, translation, qc metrics
│           │  ├─ ball.parquet                  # ball detections
│           │  └─ events.parquet                # segmentation, actions, labels (später)
│           └─ metadata/
│              └─ schema_version.json
│
├─ artifacts/
│  ├─ calibrations/                             # H, map1/map2, mtx/dist, ROI, Checks
│  │    ├─ intrinsics_mtx.npy
│  │    ├─ dist.npy
│  │    ├─ homography_H.npy
│  │    ├─ undistort_map1.npy
│  │    ├─ undistort_map2.npy
│  │    └─ combined_map.npy
│  ├─ models/                                   # z.B. YOLO weights (oder nur pointer)
│  ├─ figures/                                  # Plots aus Runs
│  ├─ reports/                                  # automatisch generierte Run-Reports
│  └─ logs/                                     # Laufzeit-Logs, Profiling, Debug
│       ├─ pipeline.jsonl
│       └─ profiling.pstats
│  ├─ qc/
│       ├─ calibration_report.md
│       ├─ cv_qc_summary.json
│       ├─ pipeline.jsonl
│       └─ figures/
│  └─ previews/
│       ├─ annotated_video.mp4        # optional
│       ├─ pipeline.jsonl
│       └─ sample_frames/
│
├─ scripts/
│  ├─ run_camera_stream.py
│  ├─ run_calibration.py
│  ├─ run_cv_live.py
│  ├─ run_cv_offline.py
│  ├─ run_acquisition.py
│  └─ export_fdm_package.py
│
├─ docs/
│  ├─ data_management_plan.md
│  ├─ metadata_schema.md
│  └─ interface_specs.md
│
├─ notebooks/                    # optional, nie „Source of Truth“
│
└─ src/
   └─ foosball_skill_sequencing/
        ├─ __init__.py
        ├─ common/
        │  ├─ config_models.py           # Pydantic/Dataclasses für Config-Schemas
        │  ├─ io.py                      # einheitliche Reader/Writer (img, csv, parquet)
        │  ├─ timebase.py                # timestamps, sync, monotonic vs. device time
        │  ├─ logging.py                 # strukturierte Logs (jsonl)
        │  ├─ typing.py                  # gemeinsame Types (Frame, Observation, etc.)
        │  └─ provenance.py              # Run-ID, git hash, env capture
        ├─ camera/
        │  ├─ __init__.py
        │  ├─ basler_device.py           # Device-Adapter (pypylon)
        │  ├─ frame_grabber.py           # Loop + Backpressure + Drop-Policy
        │  ├─ triggers.py                # software/hardware trigger abstraction
        │  └─ simulation.py              # Mock-Kamera (für Tests/offline dev)
        ├─ calibration/
        │  ├─ __init__.py
        │  ├─ intrinsics.py              # mtx/dist Schätzung + QC
        │  ├─ homography.py              # H schätzen (z.B. 4 Punkte) + QC
        │  ├─ rectification.py           # map1/map2 + combined maps
        │  ├─ roi_and_axes.py            # x_lines / line_width / coordinate frames
        │  └─ artifacts.py               # Save/Load der Kalibrierartefakte
        ├─ computer_vision/
        │  ├─ __init__.py
        │  ├─ preprocessing.py           # gamma/scale/undistort/warp (pipeline)
        │  ├─ rods/
        │  │  ├─ translation.py          # cross-corr (ref_marker) / alternative methods
        │  │  ├─ rotation_graycode.py    # graycode + phase (DFT)
        │  │  └─ model.py                # RodObservation Schema + validity checks
        │  ├─ ball/
        │  │  ├─ yolo_detector.py        # optional; kapselt weights, classes, thresholds
        │  │  └─ model.py                # BallObservation
        │  ├─ cv_engine.py               # „run_cv“ als zustandsloser Service
        │  └─ qc.py                      # CV-Qualitätsmetriken (SNR, corr-peak, etc.)
        ├─ acquisition/
        │  ├─ __init__.py
        │  ├─ pipeline.py                # Orchestrierung: camera -> preprocess -> cv -> store
        │  ├─ dataset_writer.py          # raw_data + derived tables + manifests
        │  ├─ buffering.py               # Ringbuffer, chunking, batching
        │  ├─ schemas.py                 # Tabellenschemata (frames, rods, ball, events)
        │  └─ run_controller.py          # Start/Stop, keyboard, duration, fps targets
        ├─ data_management/
        │  ├─ __init__.py
        │  ├─ fdm_layout.py              # Pfadkonventionen, Run-Verzeichnisstruktur
        │  ├─ metadata.py                # metadata.json/yaml writer + validation
        │  ├─ rocrate.py                 # optional: RO-Crate Export (FDM best practice)
        │  └─ checksums.py               # sha256 manifests
        └─ tests/
           ├─ test_cv_offline.py
           ├─ test_calibration_io.py
           └─ test_dataset_writer.py
