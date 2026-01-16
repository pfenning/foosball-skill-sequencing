# ToDo zur Verwendung
 - eigenen /data/-Ordner anlegen mit folgender Struktur:



# Ordner-Struktur
/calibration/
  README.md

  /src/                          # Kalibrier-Pipeline (Code, importierbar)
    __init__.py
    main_calibration.py          # Orchestrierung (CLI / Einstieg)
    mapping.py                   # Undistortion + Homography mapping
    diagnostics.py               # Debug/Diagnose-Workflows (optional, interaktiv)
    io_acquisition.py            # Snapshot / dataset loader abstrahiert
    state_estimation.py          # falls Kalibrierung auch states auswertet
    utils/                       # kleine Hilfsfunktionen (pure)

  /configs/                      # deklarative Konfigurationen (keine Ergebnisse)
    config.schema.json           # JSON Schema (Validierung)
    default.yaml                 # Default-Parameter (portable)
    setups/
      table_default.yaml         # Tisch-Setup: x_lines, rods, marker layout, etc.
      camera_default.yaml        # Kamera defaults (fps/exposure/roi etc.)

  /data/                         # Daten nach Zustandsstufen (nicht Code!)
    /raw/                        # unverändert: Rohbilder/-videos/-frames
      /camera_snapshots/         # Einzelbilder für calibration/diagnostics
      /calibration_sequences/    # Bildserien (z.B. Schachbrett, Marker, etc.)
    /interim/                    # abgeleitet, aber nicht final (z.B. undistorted)
      /undistorted/
      /warped/
    /processed/                  # „final“ im Sinne von pipeline-intern fertig
      /reference_frames/         # Referenzbilder, die für Auswertung fix sind
      /derived_masks/            # falls genutzt
    /external/                   # externe Inputs (z.B. gelieferte CAD/Layouts)

  /artifacts/                    # Ergebnisse (Maschinen-lesbar, versionierbar)
    /camera_intrinsics/          # mtx/dist + quality metrics
    /homography/                 # H + supporting info (points, reproj error)
    /rod_geometry/               # x_lines, rod order, offsets, ROI definitions
    /graycode_phase/             # bitbreite, periods, sampling settings
    /runs/                       # jedes Ausführen schreibt hierhin
      /YYYY-MM-DD_HHMMSS_run-<id>/
        run_config_resolved.yaml # *alle* Parameter, vollständig aufgelöst
        provenance.json          # git commit, hostname, libs, timestamps
        metrics.json             # errors, residuals, success flags
        outputs/
          camera_intrinsics.json
          homography.json
          table_setup.json
        plots/
        logs/

  /reports/                      # menschen-lesbar (pdf/md), interpretativ
    /figures/
    /tables/
    calibration_report.md        # Kurzbericht: was wurde wann wie bestimmt?

  /tests/                        # Regression: bekannte Inputs -> stabile Outputs
    /fixtures/                   # kleine Testbilder / Mini-Sequenzen
    test_mapping.py
    test_homography.py

  /docs/                         # technische Doku zur Pipeline
    pipeline_overview.md
    parameter_definitions.md
    troubleshooting.md
