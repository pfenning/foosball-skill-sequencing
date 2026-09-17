# Foosball Skill Sequencing
## Dataset Generation for Robotic Skill Learning

This repository contains the software used to calibrate the recording system, acquire human expert demonstrations on a semi-autonomous foosball table, perform in-session quality control and verified backup, and generate derived trajectories and movement representations for robotic skill learning.

The software was developed in the context of the Master's thesis *Dataset Generation for Robotic Skill Learning* at TU Darmstadt (Institut für Robotische Systeme im Maschinenbau - IRM).

> **Data-management principle:** RAW recordings are immutable source evidence. Every posthoc processing step creates a separate, traceable derived data level.

## 1. Reference environment

- Python: `3.10`
- Dependency management: `uv`
- Camera runtime: Basler Pylon / `pypylon`
- GPU processing: NVIDIA/CUDA where available
- Canonical RAW pixel format: `BayerRG8`

Install the locked Python environment from the repository root:

```bash
uv sync --locked
```

Run scripts either with `uv run python ...` or from the activated `.venv` environment.

Machine-specific paths are configured in:

```text
configs/paths_local.yaml
```

Use the corresponding template as a reference.

## 2. External dependency

DMP functionality relies on the external repository `Robust_NDPs_IsaacSim`, expected at:

```text
src/external/Robust_NDPs_IsaacSim/
```

Reference used for this project:

```text
remote_url:  https://github.com/Jaykixx/Robust_NDPs_IsaacSim.git
branch:      Thesis_Pfenning
commit_hash: 5a232eefb6621f8b96a7f25ff08482f2a4dafb00
date:        2026-09-08T15:37:15+02:00
```

The external repository is not part of this repository and must be installed separately.

## 3. Repository structure

```text
.
├── configs/
│   ├── acquisition/
│   ├── calibration/
│   ├── computer_vision/
│   ├── posthoc_processing/
│   │   ├── trimming.yaml
│   │   ├── filter_params.yaml
│   │   └── dmp_params.yaml
│   └── paths_local.yaml
├── scripts/
│   ├── acquisition_run/
│   │   ├── run_acquisition.py
│   │   └── safe_skill_transfer.py
│   ├── calibration_runs/
│   │   ├── run_camera_calibration.py
│   │   ├── run_ball_calibration.py
│   │   ├── run_rod_calibration.py
│   │   └── run_world_scaling.py
│   └── posthoc_processing/
│       ├── run_posthoc_pipeline.py
│       └── param_analysis/
│           └── run_dmp_grid_search.py
├── src/
│   ├── external/
│   └── foosball_skill_sequencing/
├── artifacts/
│   ├── calibrations/
│   ├── world_scaling/
│   └── registry/
├── pyproject.toml
└── uv.lock
```

The productive package is located under `src/foosball_skill_sequencing/`. 

## 4. Main entry points

| Task | Entry point |
|---|---|
| Camera calibration | `scripts/calibration_runs/run_camera_calibration.py` |
| Ball calibration | `scripts/calibration_runs/run_ball_calibration.py` |
| Rod calibration | `scripts/calibration_runs/run_rod_calibration.py` |
| World scaling | `scripts/calibration_runs/run_world_scaling.py` |
| Record demonstrations | `scripts/acquisition_run/run_acquisition.py` |
| Verified skill backup | `scripts/acquisition_run/safe_skill_transfer.py` |
| Posthoc processing | `scripts/posthoc_processing/run_posthoc_pipeline.py` |


For the physical setup, calibration procedure, recording protocol, manual trimming methodology, backup behavior, and posthoc workflow, use [`HOW_TO_Data-acquisition_Postprocessing.md`](HOW_TO_Data-acquisition_Postprocessing.md).

## 5. Acquisition quick start

Start a new session:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-session
```

Record another run in the active skill:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record
```

Start a new skill:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-skill
```

Run the verified transfer service in a separate terminal during productive acquisition:

```bash
python .\scripts\acquisition_run\safe_skill_transfer.py --paths .\configs\paths_local.yaml
```

## 6. Posthoc processing

The canonical processing levels are:

```text
trajectory -> filtered -> segmented -> representation
```

The extraction of relevant sections of individual skills must be chosen manually and documented in `configs/posthoc_processing/trimming.yaml`. Only if done so the pipeline will proceed with the level `segmented`.

The DMP grid search is an auxiliary skill-level analysis between `segmented` and `representation`; it is **not** a canonical dataset level.

Recommended staged workflow:

```bash
# 1. Generate trajectory and filtered data for all selected valid runs.
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --cut-after filtered

# 2. Define manual trimming limits in configs/posthoc_processing/trimming.yaml by using the filtered.csv-files as reference.

# 3. Generate segmented trajectories for all selected runs.
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --start-at segmented 
```

Filtering parameters are read exclusively from:

```text
configs/posthoc_processing/filter_params.yaml
```

Selected DMP parameters are read from:

```text
configs/posthoc_processing/dmp_params.yaml
```

[//]: # (If the DMP grid search has already been completed for every selected session/skill, skip it with:)

[//]: # ()
[//]: # (```bash)

[//]: # (--grid-search-done)

[//]: # (```)

There are no numerical filtering or DMP fallback parameters in the central posthoc runner. Missing required configuration is treated as an error.

## 7. Development invariants

When extending the repository:

- never modify RAW `.npy` chunks during posthoc processing;
- never store derived files inside RAW run directories;
- use the central dataset-layout helpers instead of constructing productive paths ad hoc;
- keep machine-specific paths in configuration files;
- preserve software, calibration, parameter, quality, and integrity provenance in metadata;
- use measured camera timing (`delta_cam_ns`) when available;
- keep the canonical processing directory names unnumbered;
- do not treat `_auxiliary/` analysis output as part of the publishable dataset;
- keep low-level rod state-detection algorithms separate from dataset-management and metadata logic.

## 8. Documentation

- `HOW_TO_Data-acquisition_Postprocessing.md`: operational handover guide for calibration, acquisition, transfer, trimming, and posthoc processing.
- Dataset `README_dataset.md`: structure and interpretation of the published dataset package.
- `ONTOLOGY_MAPPING.md`: description of the foosball application vocabulary and its external semantic alignments used in `skill_catalog.json`.
- `documentation/dictionary.yaml`: semantic definitions of tabular fields.
- `documentation/skill_catalog.json`: ontology-aligned catalog of skills, runs, experts, system context, and available processing levels. Supposed to be the entry-point for possible skill-sequencing and Skill Learning methods.
