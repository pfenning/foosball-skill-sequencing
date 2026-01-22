# Ordnerstruktur

## Repository auf Git
PROJECT_ROOT/
├─ pyproject.toml
├─ README.md
├─ LICENSE
├─ CITATION.cff
├─ .gitignore
│
├─ configs/
│  ├─ camera/
│  │  ├─ active.yaml
│  │  ├─ basler_default.yaml
│  ├─ calibration/
│  │  ├─ active.yaml
│  │  ├─ homography_manual.yaml
│  ├─ cv/
│  ├─ acquisition/
│  └─ paths_local.yaml
│  └─ config_selection.json
│
├─ artifacts/
│  ├─ calibrations/
│  │    ├─ <CALIB_ID>
│  │    │    ├─ base_calibrated.png
│  │    │    ├─ base_raw.png
│  │    │    ├─ camera_mtx.npy
│  │    │    ├─ combined_map.npy
│  │    │    ├─ dist.npy
│  │    │    ├─ H_points.json
│  │    │    ├─ homography_H.json
│  │    │    ├─ homography_H.npy
│  │    │    ├─ intrinsics_mtx.npy
│  │    │    ├─ metadata.json
│  │    │    ├─ metadata.yaml
│  │    │    ├─ preview_overlay.png
│  │    │    ├─ roi.json
│  │    │    ├─ undistort_map1.npy
│  │    │    ├─ undistort_map2.npy
│  │    │    └─ x_lines.json
│  │    └─ ACTIVE.json
│  ├─ models/
│  ├─ figures/
│  ├─ reports/
│  └─ logs/
│  ├─ qc/
│  └─ previews/
│
├─ scripts/
│  ├─ run_camera_stream.py
│  ├─ run_calibration.py
│  ├─ run_cv_live.py
│  ├─ run_cv_offline.py
│  ├─ run_acquisition.py
│  └─ export_fdm_package.py
│
│
└─ src/
   └─ foosball_skill_sequencing/
        ├─ __init__.py
        ├─ common/
        │  ├─ config_models.py
        │  ├─ config_loader.py
        │  ├─ camera_config.py
        │  ├─ paths.py
        │  ├─ io.py
        │  ├─ timebase.py
        │  ├─ logging.py
        │  ├─ typing.py
        │  └─ provenance.py 
        ├─ camera_1/
        │  ├─ __init__.py
        │  ├─ basler_device.py           # Device-Adapter (pypylon)
        │  ├─ frame_grabber.py           # Loop + Backpressure + Drop-Policy
        │  └─ simulation.py              # Mock-Kamera (für Tests/offline dev)
        │  └─ types.py
        ├─ calibration_2/
        │  ├─ __init__.py
        │  ├─ calibrator.py
        │  ├─ io.py
        │  ├─ legacy_bridge.py
        │  ├─ registry.py
        │  ├─ types.py
        ├─ computer_vision/
        ├─ acquisition/
        ├─ data_management/
        └─ tests/



## Daten auf dem Server
├─ data/
│  ├─ raw/
│  ├─ interim/
│  ├─ processed/
│  └─ derived/
│