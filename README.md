# Foosball Skill Sequencing
## Dataset Generation for Robotic Skill Learning

This repository contains the software used to **calibrate the recording system, acquire human expert demonstrations on a semi-autonomous foosball table, perform in-session quality control, back up completed skills, and generate posthoc trajectory representations for Robotic Skill Learning**.

The code was developed in the context of the Master's thesis *Dataset Generation for Robotic Skill Learning* at TU Darmstadt.

**Project context**
- Institution: TU Darmstadt
- Research group: IRM
- Thesis author: Inga Pfenning
- Academic supervision: Prof. Dr. Debora Clever and Janosch Moos

The central data-management principle of the project is:

> **RAW recordings are preserved as the primary evidence. Every processing stage creates a separate, traceable derived data level.**

This allows calibration, detection, filtering, segmentation, or movement-representation methods to be rerun without repeating the original expert demonstrations.

---

## 1. Repository scope

The repository covers the complete workflow from system calibration to reusable skill representations:

```text
CALIBRATION
    ↓
RAW ACQUISITION
    ↓
IN-SESSION QC + MANUAL VALIDATION
    ↓
SAFE BACKUP
    ↓
TRAJECTORY
    ↓
FILTERED
    ↓
SEGMENTED
    ↓
REPRESENTATION
```

The four relevant human-operated rods are represented as:

| Dataset identifier | Foosball role |
|---|---|
| `bar_3_b` | offense |
| `bar_5_b` | midfield |
| `bar_2_b` | defense |
| `bar_1_b` | goalkeeper |

The reconstructed state can include:
- ball position in pixel and world coordinates,
- rod translation,
- rod rotation,
- frame-to-chunk assignment,
- camera timestamps and frame timing.

---

## 2. Reference hardware and acquisition settings

The acquisition code was developed and tested with the following setup:

| Parameter | Reference value |
|---|---|
| Camera | Basler acA1440-220uc |
| Pixel format | `BayerRG8` |
| ROI | `1432 × 900 px` |
| Offset | `OffsetX=24`, `OffsetY=96` |
| Frame rate | `250 fps` |
| Exposure | `3500 µs` |
| RAW dtype | `uint8` |
| RAW storage | chunked NumPy `.npy` files |
| Typical chunk size | `500` frames |

`BayerRG8` is the canonical RAW format. RAW chunks are stored without geometric correction and without prior conversion to final grayscale or RGB images. Required image conversion is performed inside the corresponding computer-vision pipeline.

At 250 fps, the nominal frame period is approximately 4 ms. For time-dependent processing, however, the logged camera timing (`delta_cam_ns`) is preferred over a hard-coded `1 / 250 s`.

[//]: # ()
[//]: # (A fast **local SSD** is required for acquisition. Do not record the 250-fps RAW stream directly to a slow network drive.)

---

## 3. Main repository structure

```text
.
├── configs/
│   ├── acquisition/
│   ├── calibration/
│   ├── computer_vision/
│   ├── posthoc_processing/
│   └── paths_local.yaml
│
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
│       └── run_posthoc_pipeline.py
│
├── src/
│   ├── external/
│   └── foosball_skill_sequencing/
│
└── artifacts/
    ├── calibrations/
    ├── world_scaling/
    └── registry/
```

The productive Python package is located below:

```text
src/foosball_skill_sequencing/
```

Legacy or historical implementations should not be used as default entry points for new work. In particular, the existing rod translation/rotation algorithm is treated as a dedicated low-level component; path handling, metadata, batching, and dataset management are implemented around it.

---

## 4. External dependency

Parts of the posthoc pipeline rely on the external repository:

```text
Robust_NDPs_IsaacSim
```

It is intentionally not included in this repository and must be placed at:

```text
src/external/Robust_NDPs_IsaacSim/
```

The code developed for this project uses the branch:

```text
Thesis-Pfenning
```

[//]: # ()
[//]: # (Example setup:)

[//]: # ()
[//]: # (```bash)

[//]: # (mkdir -p src/external)

[//]: # (cd src/external)

[//]: # (git clone <ROBUST_NDPS_REPOSITORY_URL> Robust_NDPs_IsaacSim)

[//]: # (cd Robust_NDPs_IsaacSim)

[//]: # (git switch Thesis-Pfenning)

[//]: # (```)

The complete posthoc workflow, especially functionality related to trajectory filtering and DMP-based representation, may not be available without this dependency.

---

## 5. Python environment

## 5. Python environment

Reference environment:

```text
Python 3.10
```

Python dependencies are managed with `uv` and defined in:

```text
pyproject.toml
```
From the repository root, run:
````bash
uv sync
````
This command automatically:
- creates the project virtual environment under `.venv/` if it does not yet exist,
- resolves the dependencies declared in `pyproject.toml`,
- installs the versions recorded in `uv.lock`,
- installs the `foosball-skill-sequencing` project itself,
- configures the PyTorch packages according to the uv-specific package sources defined in pyproject.toml.

For a handover or reproducible installation, the committed lockfile should be used without modifying its dependency resolution:
````bash
uv sync --locked
````
If `pyproject.toml` and `uv.lock` are inconsistent, this command fails instead of silently updating the lockfile.

Run scripts inside the environment either with:
```bash
uv run python <SCRIPT>
```
or by activating `.venv` and then running:
```bash
python <SCRIPT>
```

New Python dependencies should be added with
```bash
uv add <PACKAGE>
```
This updates both `pyproject.toml` and `uv.lock`. Do not use `pip` without also updating the project dependency definition.

Additional system requirements such as Basler/Pylon drivers and the external `Robust_NDPs_IsaacSim` repository must be installed separately. Additionally, compatible NVIDIA drivers are required when running the in-session-qy or the posthoc-pipeline with `cuda:0`.

[//]: # (Reference environment:)

[//]: # ()
[//]: # (```text)

[//]: # (Python 3.10)

[//]: # (```)

[//]: # ()
[//]: # (The environment must provide the packages required by the repository, including at least:)

[//]: # (- NumPy)

[//]: # (- pandas)

[//]: # (- OpenCV)

[//]: # (- PyYAML)

[//]: # (- Pydantic)

[//]: # (- SciPy)

[//]: # (- Matplotlib)

[//]: # (- pypylon / Basler Pylon)

[//]: # (- Ultralytics / YOLO)

[//]: # (- PyTorch)

[//]: # ()
[//]: # (For trajectory detection, the posthoc runner defaults to:)

[//]: # ()
[//]: # (```text)

[//]: # (cuda:0)

[//]: # (```)

[//]: # ()
[//]: # (CPU execution can be selected with:)

[//]: # ()
[//]: # (```bash)

[//]: # (--device cpu)

[//]: # (```)

[//]: # ()
[//]: # (If a project dependency file is available in the final repository state, use it as the authoritative installation source.)

---

## 6. Local path configuration

Machine-specific storage paths are configured in:

```text
configs/paths_local.yaml
```
You may use `paths_local.template.yaml` as a guide fo the necessary inputs required in this yaml-file.

The acquisition root must point to the fast local dataset location (`local_root`). The transfer configuration defines:
- `source_root`: source dataset on the local SSD,
- `hdd_root_1`: first backup target,
- `hdd_root_2`: optional/second backup target depending on transfer mode,
- `poll_interval_s`: transfer-daemon polling interval.

For the current dual-HDD configuration in `safe_skill_transfer.py`, `source_root`, `hdd_root_1`, and `hdd_root_2` must resolve to different storage locations.


---

## 7. Calibration workflow

The calibration order is:

```text
1. camera calibration
2. ball calibration
3. rod calibration
4. world scaling
```

Run all commands from the repository root.

### Camera calibration

```bash
python .\scripts\calibration_runs\run_camera_calibration.py --make-active
```

### Ball calibration

```bash
python .\scripts\calibration_runs\run_ball_calibration.py --make-active
```

### Rod calibration

```bash
python .\scripts\calibration_runs\run_rod_calibration.py --make-active
```

### World scaling

```bash
python .\scripts\calibration_runs\run_world_scaling.py --make-active
```

Calibration artifacts are stored under:

```text
artifacts/calibrations/
artifacts/world_scaling/
```

The current calibration selection is managed through the registry below `artifacts/registry/` and will be updated by using the argument `--make-active`.

For detailed physical instructions and point-selection conventions, see [HOW_TO_Data-acquisition_Postprocessing.md](DOCS____/HOW_TO_Data-acquisition_Postprocessing.md).

---

## 8. Acquisition quick start

### Start a new session

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-skill --new-session
```

A new session is created using the naming scheme ``session-XX_YYYY-MM-DD``.

### Record another run in the active skill

```bash
python .\scripts\acquisition_run\run_acquisition.py --record
```

### Start a new skill in the current/latest session

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-skill
```
A new skill expects a description to be added via terminal for the skill-logging:

| Query                          | type             | Options (e.g. Notes)                                |
|---------------------------------|------------------|-----------------------------------------------------|
| Type:                           | string           | "shot", "control", "pass"                           |
| Ball position:                  | [string, string] | (e.g.: ["f1-left-flank", none])                     |
| Skill name:                     | string           | (e.g.:                                              |
| Goal direction                  | string           | (e.g.: "center", "left")                            |
| Mode                            | string           | "single", "double"                                  |
| Bar used:                       | string           | "B3", "B5", "B2", "B1" (e.g.: `"B3", "B2"` allowed) |
| Experts used [comma seperated]: | [string, string] | (e.g.: ["E001", "E002"])                            |
| Skill notes [optional]:         | string           | - (e.g.: "Ball is passed to f2-B3-bf")              | 

You may use [skill_convention.md](DOCS____/skill_convention.md) as reference.

### Record into an explicitly selected session

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --session session-02_2026-08-25
```

`--session` and `--new-session` are mutually exclusive.

Optional runtime overrides include:

```text
--duration-s
--fps
--basler-serial
--chunk-size
```

If omitted, the values resolved from the active acquisition YAML configuration are used.

---

## 9. Dataset structure

The dataset is session-based.

```text
<data-root>/
├── project_identification.yaml
├── documentation/
│
├── demonstration/
│   └── session-XX_YYYY-MM-DD/
│       ├── .run_counter.json
│       ├── .transfer_ready/
│       ├── .transfer_complete/
│       ├── in_session_logging/
│       │   ├── skill_001_logging_file.json
│       │   └── skill_001_rod_start_positions.csv
│       ├── invalid_skills/
│       │   └── skill_XXX/
│       │       └── <run-id>/
│       └── skill_XXX/
│           └── <run-id>/
│               ├── raw_chunks/
│               │   ├── chunk_0000.npy
│               │   ├── chunk_0001.npy
│               │   └── ...
│               ├── <run-id>_frames.csv
│               └── <run-id>_raw.meta.json
│
└── derived/
    └── session-XX_YYYY-MM-DD/
        ├── trajectory/
        │   └── skill_XXX/
        │       └── <run-id>/
        │           └── artifacts/
        │               └── in_session_qc/
        │               └── state_detection/ 
        ├── filtered/
        │   └── skill_XXX/
        │       └── <run-id>/
        ├── segmented/
        │   └── skill_XXX/
        │       └── <run-id>/
        └── representation/
            └── skill_XXX/
                └── <run-id>/
```

Canonical processing names are:

```text
trajectory
filtered
segmented
representation
```
Their order is defined by the order of processing.

### Naming scheme

Example:

```text
session: session-02_2026-08-25
skill: skill_007
run: se-02_run_17-38-46
```

Invalid runs retain their original run ID. Run IDs are not reused.

---

## 10. In-session validation and logging

RAW data are persisted before manual validation. A run is then classified as valid [`y`] or invalid [`n`] during the acquisition via the running Terminal.

Valid runs are stored at:

```text
demonstration/<session>/<skill>/<run>/
```

Invalid runs are stored at:

```text
demonstration/<session>/invalid_skills/<skill>/<run>/
```

The skill logging file is the authoritative source for run-level validity and in-session QC information.

The in-session QC is intended for rapid recording decisions. It is not a replacement for the final posthoc trajectory pipeline and therefor stored inside the folder `artifacts`.

---

## 11. Safe skill transfer

Completed skills can be backed up using:

```bash
python .\scripts\acquisition_run\safe_skill_transfer.py
```

The transfer service reacts only to:

```text
demonstration/<session_id>/.transfer_ready/<skill_id>.ready
```

With the current `USE_HDD_2 = True` setting, each file is:
1. read from the SSD while computing SHA-256,
2. written to both HDDs,
3. independently read back from both HDDs and verified,
4. verified again on the SSD immediately before source deletion.

Heavy source data are deleted only after the complete verification transaction succeeds.

This script may run parallel to the acquisiton and does not have to be stopped/rerun during. The transfer of the data will be triggered as soon as `python .\scripts\acquisition_run\run_acquisition.py --new-skill` is started.

For a non-destructive test:

```bash
python .\scripts\acquisition_run\safe_skill_transfer.py --once --no-delete
```

Skill logging files and `.run_counter.json` remain on the SSD.

**Current limitation:** the acquisition runner creates the `.transfer_ready` marker for the previous skill when a new skill is started. The final skill of a session therefore requires explicit attention before the transfer service is stopped; there is currently no completed `--close-session` CLI workflow.

---

## 12. Posthoc processing

The central posthoc runner is:

```text
scripts/posthoc_processing/run_posthoc_pipeline.py
```

Processing order:

```text
trajectory -> filtered -> segmented -> representation
```

### Process all valid runs

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <PATH_TO_DATASET-ROOT>
```

### Process one run

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <PATH_TO_DATASET-ROOT> --session <SESSION_NAME> --skill <SKILL_ID> --run <RUN_ID>
```

### Stop after filtering

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <PATH_TO_DATASET-ROOT> --cut-after filtered
```

### Recompute only filtering

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <PATH_TO_DATASET-ROOT> --start-at filtered --cut-after filtered
```

`--start-at` and `--cut-after` are inclusive.

When an existing processing level is rerun for the same run, that level writes its output again to the same target location. Upstream inputs remain unchanged unless they are explicitly included in the rerun.

Only valid runs in the regular `demonstration/<session>/<skill>/<run>` hierarchy are automatically discovered. `invalid_skills/` is intentionally excluded.

Segmentation requires manually(!) defined trimming limits. If no limits are available for a run, segmentation is skipped and representation cannot continue for that run.

---

## 13. Processing levels

### `trajectory`

Reconstructs observable states from RAW data:
- rod translation,
- rod rotation,
- ball position,
- frame timing and frame mapping.

The stage uses the calibration valid for the corresponding run and stores processing metadata and state-detection artifacts.

### `filtered`

Filters the reconstructed states and computes kinematic quantities.

Reference defaults in the runner:

```text
Kalman eta:              10000.0
Kalman variance:         0.01
Savitzky-Golay window:   21
Savitzky-Golay order:    3
```

The logged camera timing is used wherever available.

### `segmented`

Extracts the skill-relevant interval using manually defined start and end frames.

Default trimming configuration:

```text
configs/posthoc_processing/trimming.yaml
```

### `representation`

Builds the movement representation, including DMP-based representations used in this project.

Default runner parameters include:

[//]: # (TODO!!!!! Ich passe noch pipeline-Skript an!)
```text
num_rbfs:      200
gain_scale:    10.0
tau_scale:     1.0
weight_scale:  1.0
kernel:        gaussian
```

---

## 14. Provenance and calibration resolution

Each processing level creates its own metadata.

Metadata are intended to preserve:
- dataset/session/skill/run identity,
- source data,
- processing timestamp,
- processing parameters,
- calibration identifiers,
- software provenance,
- integrity or QC information where applicable.

For posthoc trajectory reconstruction, historical runs must not simply use the calibration that happens to be active today. The calibration resolver uses the recorded calibration history/timeline so that each run can be processed with the calibration applicable to its acquisition context.

---

## 15. Development conventions

When extending the repository:

- do not modify RAW chunks as part of posthoc processing,
- do not store derived files inside RAW run directories,
- do not create placeholder CSV files during directory creation,
- use the central layout functions for dataset paths,
- keep machine-specific (individual) paths in configuration files,
- preserve processing provenance in metadata,
- keep rod-state algorithm internals separate from I/O and dataset-management logic,
- use the measured camera timebase when available,
- do not encode processing order through numerical directory prefixes.

---

## 16. Further documentation

For the complete operational procedure, including physical calibration instructions, acquisition-session handling, transfer behavior, QC, trimming, and rerunning individual posthoc stages, see:

**[HOW_TO_Data-acquisition_Postprocessing.md](DOCS____/HOW_TO_Data-acquisition_Postprocessing.md)**

Dataset-level documentation is stored separately below:

```text
documentation/
```

and may include the data dictionary, schema, skill catalogue, and hardware/configuration documentation.



[//]: # (# Foosball Skill Sequencing – Dataset Generation for Robotic Skill Learning)

[//]: # ()
[//]: # (- brief description of the project)

[//]: # (- installation and usage instructions)

[//]: # (- technical requirements)

[//]: # (- information on participation and contact persons)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (## External dependency: Robust_NDPs_IsaacSim)

[//]: # ()
[//]: # (Parts of the processing pipeline depend on functionality from the external repository `Robust_NDPs_IsaacSim`.)

[//]: # ()
[//]: # (The repository is **not included** in this repository and must be added manually under)

[//]: # ()
[//]: # (```text)

[//]: # (src/external/Robust_NDPs_IsaacSim/)

[//]: # (```)

[//]: # ()
[//]: # (The code developed for this thesis uses the branch)

[//]: # ()
[//]: # (```text)

[//]: # (Thesis-Pfenning)

[//]: # (```)

[//]: # ()
[//]: # (of the `Robust_NDPs_IsaacSim` repository.)

[//]: # ()
[//]: # (The resulting directory structure must therefore be:)

[//]: # ()
[//]: # (```text)

[//]: # (src/)

[//]: # (├── external/)

[//]: # (│   └── Robust_NDPs_IsaacSim/)

[//]: # (│       └── ...)

[//]: # (│)

[//]: # (└── foosball_skill_sequencing/)

[//]: # (    └── ...)

[//]: # (```)

[//]: # ()
[//]: # (Clone the external repository into `src/external/` and switch to the required branch:)

[//]: # ()
[//]: # (```bash)

[//]: # (mkdir -p src/external)

[//]: # (cd src/external)

[//]: # ()
[//]: # (git clone <ROBUST_NDPS_REPOSITORY_URL> Robust_NDPs_IsaacSim)

[//]: # (cd Robust_NDPs_IsaacSim)

[//]: # ()
[//]: # (git switch Thesis-Pfenning)

[//]: # (```)

[//]: # ()
[//]: # (The `src/external/` directory is intentionally excluded from this repository via `.gitignore`.)

[//]: # ()
[//]: # (The external repository is currently required, among other things, for functionality used in trajectory filtering and DMP-based trajectory representation. Consequently, the complete post-processing pipeline cannot be executed without this dependency.)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (Dieses Repository enthält die Software zur **Aufnahme, Kalibrierung, Qualitätskontrolle und nachgelagerten Verarbeitung menschlicher Expertendemonstrationen an einem teilautonomen Tischkicker**. Ziel ist die Erzeugung eines reproduzierbaren, provenance-fähigen Datensatzes für Robotic Skill Learning, insbesondere für die Ableitung und Untersuchung von Bewegungsrepräsentationen wie Dynamic Movement Primitives.)

[//]: # ()
[//]: # (Der zentrale Grundsatz des Projekts lautet:)

[//]: # ()
[//]: # (> **Rohdaten werden unverändert erhalten. Jede weitere Verarbeitung erzeugt eine neue, separat dokumentierte Datenebene.**)

[//]: # ()
[//]: # (Dadurch können Kalibrierungen, Detektionsverfahren, Filterparameter oder Repräsentationen später geändert und erneut ausgeführt werden, ohne Demonstrationen neu aufnehmen zu müssen.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 1. Projektüberblick)

[//]: # ()
[//]: # (Die Pipeline bildet den vollständigen Datenlebenszyklus einer Demonstration ab:)

[//]: # ()
[//]: # (```text)

[//]: # (Kalibrierung)

[//]: # (    ↓)

[//]: # (RAW / Demonstration)

[//]: # (    ↓)

[//]: # (TRAJECTORY)

[//]: # (    ↓)

[//]: # (FILTERED)

[//]: # (    ↓)

[//]: # (SEGMENTED)

[//]: # (    ↓)

[//]: # (REPRESENTATION)

[//]: # (```)

[//]: # ()
[//]: # (### Zentrale Messgrößen)

[//]: # ()
[//]: # (Für jeden Frame werden bzw. können rekonstruiert werden:)

[//]: # ()
[//]: # (- Ballposition im Bild- und Weltkoordinatensystem,)

[//]: # (- Translation der menschlich geführten Stangen,)

[//]: # (- Rotation der menschlich geführten Stangen,)

[//]: # (- Kamera-Zeitbasis und Frame-Zuordnung.)

[//]: # ()
[//]: # (Die vier für die Skill-Aufnahme ausgewerteten Stangen werden im Datensatz als)

[//]: # ()
[//]: # (- `bar_3_b` – Angriff,)

[//]: # (- `bar_5_b` – Mittelfeld,)

[//]: # (- `bar_2_b` – Abwehr,)

[//]: # (- `bar_1_b` – Torwart)

[//]: # ()
[//]: # (geführt.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 2. Hardware- und Aufnahmeannahmen)

[//]: # ()
[//]: # (Die produktive Datenaufnahme wurde für folgenden Aufbau entwickelt und getestet:)

[//]: # ()
[//]: # (| Parameter | Sollwert / Annahme |)

[//]: # (|---|---|)

[//]: # (| Kamera | Basler acA1440-220uc |)

[//]: # (| Sensor | Global Shutter |)

[//]: # (| PixelFormat | `BayerRG8` |)

[//]: # (| ROI | `1432 × 900 px` |)

[//]: # (| Offset | `OffsetX=24`, `OffsetY=96` |)

[//]: # (| Bildrate | `250 fps` |)

[//]: # (| Belichtungszeit | `3500 µs` |)

[//]: # (| Rohdatentyp | `uint8` |)

[//]: # (| Chunk-Format | NumPy `.npy` |)

[//]: # (| typische Chunk-Größe | `500` Frames |)

[//]: # (| Kamera-Grab-Strategie | verlustarme sequenzielle Aufnahme / OneByOne |)

[//]: # ()
[//]: # (**Wichtig:** `BayerRG8` ist das kanonische RAW-Eingabeformat. Bildverarbeitungsfunktionen müssen die erforderliche Graustufen- oder Farbkonvertierung intern durchführen. Die RAW-Chunks selbst werden nicht vorab demosaiced oder entzerrt.)

[//]: # ()
[//]: # (Bei 250 fps beträgt die ideale Frameperiode etwa `4 ms`. Für die weitere Verarbeitung ist jedoch die tatsächlich geloggte Kamera-Zeitbasis &#40;`delta_cam_ns`&#41; maßgeblich und nicht ein hart kodiertes `1/250 s`.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 3. Repository-Struktur)

[//]: # ()
[//]: # (Die produktiven Komponenten liegen unter `src/foosball_skill_sequencing/`. Veraltete Implementierungen und externe Abhängigkeiten sind davon getrennt zu betrachten.)

[//]: # ()
[//]: # ()
[//]: # (### Produktiv vs. Legacy)

[//]: # ()
[//]: # (Für neue Entwicklungen ist die V2-Struktur maßgeblich. Verzeichnisse wie `_history/`, ältere `acquisition/`-Varianten oder Legacy-Bridges dienen der Rückverfolgbarkeit bzw. der Nutzung bestehender Algorithmen, sind aber **keine bevorzugten Einstiegspunkte für neue Funktionalität**.)

[//]: # ()
[//]: # (Die Stangen-Zustandserkennung basiert weiterhin auf der bestehenden/übernommenen Bildverarbeitungslogik. Insbesondere `algorithms_transl_rot.py` soll nicht unnötig verändert werden; neue Infrastruktur soll um diese Algorithmen herum gebaut werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 4. Datensatzstruktur)

[//]: # ()
[//]: # (Die kanonische Datenstruktur ist session-basiert.)

[//]: # ()
[//]: # (```text)

[//]: # (<data-root>/)

[//]: # (├── project_identification.yaml)

[//]: # (├── documentation/)

[//]: # (│   ├── README.md)

[//]: # (│   ├── dictionary.yaml)

[//]: # (│   ├── schema.json)

[//]: # (│   ├── skill_catalog.json)

[//]: # (│   └── config_setup_hardware/)

[//]: # (│)

[//]: # (├── demonstration/)

[//]: # (│   └── session-XX_YYYY-MM-DD/)

[//]: # (│       ├── .run_counter.json)

[//]: # (│       ├── in_session_logging/)

[//]: # (│       │   ├── skill_001_logging_file.json)

[//]: # (│       │   └── skill_001_rod_start_positions.csv)

[//]: # (│       ├── invalid_skills/)

[//]: # (│       │   └── skill_XXX/)

[//]: # (│       │       └── <run-id>/)

[//]: # (│       └── skill_XXX/)

[//]: # (│           └── <run-id>/)

[//]: # (│               ├── raw_chunks/)

[//]: # (│               │   ├── chunk_0000.npy)

[//]: # (│               │   ├── chunk_0001.npy)

[//]: # (│               │   └── ...)

[//]: # (│               ├── <run-id>_frames.csv)

[//]: # (│               └── <run-id>_raw.meta.json)

[//]: # (│)

[//]: # (└── derived/)

[//]: # (    └── session-XX_YYYY-MM-DD/)

[//]: # (        ├── trajectory/)

[//]: # (        │   └── skill_XXX/)

[//]: # (        │       └── <run-id>/)

[//]: # (        │           ├── <run-id>_trajectory.csv)

[//]: # (        │           ├── <run-id>_trajectory.meta.json)

[//]: # (        │           └── artifacts/)

[//]: # (        │               ├── state_detection/)

[//]: # (        │               └── in_session_qc/)

[//]: # (        ├── filtered/)

[//]: # (        │   └── skill_XXX/<run-id>/)

[//]: # (        ├── segmented/)

[//]: # (        │   └── skill_XXX/<run-id>/)

[//]: # (        └── representation/)

[//]: # (            └── skill_XXX/<run-id>/)

[//]: # (```)

[//]: # ()
[//]: # (### Namensschema)

[//]: # ()
[//]: # (Aktuelles Schema:)

[//]: # ()
[//]: # (```text)

[//]: # (session-01_2026-08-24)

[//]: # (skill_001)

[//]: # (se-01_run_15-00-26)

[//]: # (```)

[//]: # ()
[//]: # (Ein Run-Name ist innerhalb einer Session eindeutig. Ungültige Runs behalten ihre erzeugte Run-ID; IDs werden **nicht wiederverwendet**.)

[//]: # ()
[//]: # (### Gültige und ungültige Runs)

[//]: # ()
[//]: # (- gültige Runs: `demonstration/<session>/<skill>/<run>/`)

[//]: # (- ungültige Runs: `demonstration/<session>/invalid_skills/<skill>/<run>/`)

[//]: # (- fachliche Bewertung: `in_session_logging/<skill>_logging_file.json`)

[//]: # ()
[//]: # (Ungültige Aufnahmen werden nicht einfach gelöscht. Sie bleiben für Provenienz, Fehleranalyse und Qualitätsdokumentation nachvollziehbar.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 5. Konfiguration)

[//]: # ()
[//]: # (### Aufnahme)

[//]: # ()
[//]: # (Die Aufnahmekonfiguration wird über)

[//]: # ()
[//]: # (```text)

[//]: # (configs/acquisition/active.yaml)

[//]: # (```)

[//]: # ()
[//]: # (aufgelöst. Diese Datei referenziert die aktiven Stream- und Kamerakonfigurationen, typischerweise:)

[//]: # ()
[//]: # (```text)

[//]: # (configs/acquisition/stream.yaml)

[//]: # (configs/acquisition/basler_camera.yaml)

[//]: # (```)

[//]: # ()
[//]: # (CLI-Parameter wie `--fps`, `--duration-s`, `--basler-serial` oder `--chunk-size` sind optionale Overrides. Ohne Override gelten die YAML-Werte.)

[//]: # ()
[//]: # (### Lokale Datenpfade)

[//]: # ()
[//]: # (Maschinenspezifische Speicherorte werden über)

[//]: # ()
[//]: # (```text)

[//]: # (configs/paths_local.yaml)

[//]: # (```)

[//]: # ()
[//]: # (konfiguriert. Diese Datei muss vor der ersten Aufnahme auf dem jeweiligen Rechner geprüft werden.)

[//]: # ()
[//]: # (**Keine absoluten lokalen Pfade in produktiven Python-Dateien hardcoden.**)

[//]: # ()
[//]: # (### Kalibrierungen)

[//]: # ()
[//]: # (Für Kalibrierungen werden zwei unterschiedliche Referenzmechanismen verwendet:)

[//]: # ()
[//]: # (```text)

[//]: # (active_calibration_pointer.json)

[//]: # (calibration_timeline.json)

[//]: # (```)

[//]: # ()
[//]: # (Der **Active Pointer** beschreibt den aktuell vorgesehenen Kalibrierungsstand und ist insbesondere vor einer neuen Aufnahme bzw. für erhebungsnahe Verarbeitung zu prüfen. Er referenziert getrennte IDs für Kamera-/Bildkalibrierung, Stangenkalibrierung, Ballkalibrierung und World Scaling.)

[//]: # ()
[//]: # (Die **Posthoc-Verarbeitung historischer Runs** darf dagegen nicht pauschal den heute aktiven Pointer verwenden. Der aktuelle V2-Workflow löst den für einen Run gültigen Kalibrierungsstand über `calibration_timeline.json` auf. Damit bleibt erhalten, welche Kalibrierung zum jeweiligen Aufnahmezeitpunkt gültig war.)

[//]: # ()
[//]: # (Kalibrierungs-IDs dürfen bei der Nachbereitung nicht stillschweigend ersetzt werden. Jede abgeleitete Datei muss auf die tatsächlich verwendeten Kalibrierungen zurückführbar bleiben.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 6. Datenaufnahme – Quick Start)

[//]: # ()
[//]: # (Weiterführende technische Dokumentation:)

[//]: # ()
[//]: # (- [`HOWTO_Datenaufnahme_und_Nachbereitung.md`]&#40;DOCS____/HOWTO_Datenaufnahme_und_Nachbereitung.md&#41; – operative End-to-End-Anleitung)

[//]: # (- [`ARCHITECTURE.md`]&#40;DOCS____/ARCHITECTURE.md&#41; – Datenfluss, Modulgrenzen und Provenienz)

[//]: # ()
[//]: # (### Neue Session starten)

[//]: # ()
[//]: # (```bash)

[//]: # (python scripts/acquisition_run/run_acquisition.py --record --new-session)

[//]: # (```)

[//]: # ()
[//]: # (Optional können Aufnahmeparameter überschrieben werden:)

[//]: # ()
[//]: # (```bash)

[//]: # (python scripts/acquisition_run/run_acquisition.py \)

[//]: # (    --record \)

[//]: # (    --new-session \)

[//]: # (    --duration-s 5 \)

[//]: # (    --fps 250 \)

[//]: # (    --chunk-size 500)

[//]: # (```)

[//]: # ()
[//]: # (### Weiteren Run im aktiven Skill aufnehmen)

[//]: # ()
[//]: # (```bash)

[//]: # (python scripts/acquisition_run/run_acquisition.py --record)

[//]: # (```)

[//]: # ()
[//]: # (### Neuen Skill in der aktuellen Session starten)

[//]: # ()
[//]: # (```bash)

[//]: # (python scripts/acquisition_run/run_acquisition.py --record --new-skill)

[//]: # (```)

[//]: # ()
[//]: # (### Explizite Session verwenden)

[//]: # ()
[//]: # (```bash)

[//]: # (python scripts/acquisition_run/run_acquisition.py \)

[//]: # (    --record \)

[//]: # (    --session session-02_2026-08-25)

[//]: # (```)

[//]: # ()
[//]: # (`--session` und `--new-session` dürfen nicht gleichzeitig verwendet werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 7. Ablauf eines Aufnahme-Runs)

[//]: # ()
[//]: # (Der V2-Aufnahmeprozess folgt konzeptionell diesem Ablauf:)

[//]: # ()
[//]: # (1. Session auswählen oder erzeugen.)

[//]: # (2. Skill auswählen oder erzeugen.)

[//]: # (3. Run-ID erzeugen.)

[//]: # (4. aktive Aufnahmekonfiguration auflösen.)

[//]: # (5. Kamera öffnen und angeforderte/applizierte Konfiguration protokollieren.)

[//]: # (6. Frames aufnehmen.)

[//]: # (7. RAW zunächst sicher speichern.)

[//]: # (8. gespeicherte Chunks auf Integrität prüfen.)

[//]: # (9. ggf. In-Session-QC durchführen.)

[//]: # (10. Run manuell als gültig/ungültig bewerten.)

[//]: # (11. Run an endgültigen Speicherort verschieben.)

[//]: # (12. RAW-Metadaten schreiben.)

[//]: # (13. QC-Artefakte abhängig von der Validität behandeln.)

[//]: # (14. Skill-Logging aktualisieren.)

[//]: # (15. Session-Counter aktualisieren.)

[//]: # ()
[//]: # (Die Validitätsentscheidung erfolgt **nach** der Aufnahme. Rohdaten werden vor der fachlichen Bewertung bereits sicher persistiert, damit ein Fehler in der QC keinen Verlust der Aufnahme verursacht.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 8. In-Session-Qualitätskontrolle)

[//]: # ()
[//]: # (Die In-Session-QC dient ausschließlich der schnellen Entscheidung, ob eine Aufnahme wiederholt werden muss. Sie ersetzt nicht die finale Nachbereitung.)

[//]: # ()
[//]: # (Geprüft werden insbesondere:)

[//]: # ()
[//]: # (- technische Lesbarkeit der RAW-Chunks,)

[//]: # (- Framezahl und Zeitstabilität,)

[//]: # (- Marker-/Stangenerkennung,)

[//]: # (- Plausibilität der rekonstruierten Stangenbewegung,)

[//]: # (- bei vorgesehenen QC-Runs visuelle Diagnoseplots bzw. Beispielbilder.)

[//]: # ()
[//]: # (Die QC wird nicht zwingend bei jedem Run ausgeführt. Der QC-Status wird daher pro Run im Skill-Logging dokumentiert.)

[//]: # ()
[//]: # (**Wichtig:** Das Feld `qc_done` bzw. die entsprechende QC-Zusammenfassung im Logging ist die Quelle dafür, ob tatsächlich eine QC durchgeführt wurde. Das Vorhandensein einzelner Dateien darf nicht als Ersatz für diesen Status interpretiert werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 9. Nachbereitungspipeline)

[//]: # ()
[//]: # (### 9.1 TRAJECTORY)

[//]: # ()
[//]: # (Aus den gültigen RAW-Daten werden die beobachtbaren Zustandsgrößen rekonstruiert. Dazu gehören:)

[//]: # ()
[//]: # (- Frame-/Zeitinformationen aus `<run-id>_frames.csv`,)

[//]: # (- Stangen-Translation und -Rotation,)

[//]: # (- Ballposition,)

[//]: # (- Skalierung von Pixel- in physikalische Koordinaten.)

[//]: # ()
[//]: # (Ziel:)

[//]: # ()
[//]: # (```text)

[//]: # (derived/<session>/trajectory/<skill>/<run>/<run-id>_trajectory.csv)

[//]: # (```)

[//]: # ()
[//]: # (Die zugehörige Metadatei dokumentiert Provenienz, Kalibrierungen, Softwarestand, Detektionsparameter und Qualitätsmerkmale.)

[//]: # ()
[//]: # (Persistente CV-Zwischenprodukte gehören ausschließlich in den `artifacts/`-Ordner dieser Ebene.)

[//]: # ()
[//]: # (### 9.2 FILTERED)

[//]: # ()
[//]: # (Die Trajektorien werden gefiltert, geglättet und zeitliche Ableitungen werden gebildet.)

[//]: # ()
[//]: # (Verwendete Grundlogik im bisherigen Pipeline-Stand:)

[//]: # ()
[//]: # (- Kalman-Filter für Zustandsgrößen,)

[//]: # (- Savitzky-Golay-Glättung,)

[//]: # (- Ableitungsbildung unter Verwendung der geloggten `delta_cam_ns`-Zeitbasis.)

[//]: # ()
[//]: # (Die Filterung darf die TRAJECTORY-Datei nicht überschreiben.)

[//]: # ()
[//]: # (Ziel:)

[//]: # ()
[//]: # (```text)

[//]: # (derived/<session>/filtered/<skill>/<run>/<run-id>_filtered.csv)

[//]: # (```)

[//]: # ()
[//]: # (### 9.3 SEGMENTED / TRIMMED)

[//]: # ()
[//]: # (Aus dem vollständigen Run wird der skillrelevante Bewegungsabschnitt ausgeschnitten. Start- und Endframe müssen dokumentiert und reproduzierbar sein.)

[//]: # ()
[//]: # (Im aktuellen Layout-Code heißt diese Ebene `segmented`; in der fachlichen Beschreibung der Thesis wird sie als `TRIMMED` bezeichnet.)

[//]: # ()
[//]: # (### 9.4 REPRESENTATION / DMP)

[//]: # ()
[//]: # (Aus den segmentierten Trajektorien werden Bewegungsrepräsentationen erzeugt. Im bisherigen Projekt ist dies insbesondere das Fitting von DMPs.)

[//]: # ()
[//]: # (Die Repräsentation ist kein Ersatz für die zugrunde liegende Trajektorie; sie verweist auf das segmentierte Eingabedatenobjekt und dokumentiert ihre Parameter separat.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 10. Posthoc-Pipeline ausführen)

[//]: # ()
[//]: # (Der aktuelle zentrale V2-Runner ist:)

[//]: # ()
[//]: # (```text)

[//]: # (scripts/posthoc_processing/v2_run_posthoc_pipeline.py)

[//]: # (```)

[//]: # ()
[//]: # (Er verarbeitet die Derived-Stufen in der kanonischen Reihenfolge)

[//]: # ()
[//]: # (```text)

[//]: # (trajectory → filtered → segmented → representation)

[//]: # (```)

[//]: # ()
[//]: # (für die im Dataset vorhandenen gültigen Runs. Standardmäßig beginnt die Verarbeitung bei `trajectory`. Mit `--start-at` kann bei einer bereits vorhandenen Zwischenstufe fortgesetzt werden; `--cut-after` beendet die Pipeline gezielt nach einer Stufe.)

[//]: # ()
[//]: # (Beispiele:)

[//]: # ()
[//]: # (```bash)

[//]: # (# vollständige Pipeline)

[//]: # (python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>")

[//]: # ()
[//]: # (# nur die ersten beiden Stufen &#40;TRAJECTORY + FILTERED&#41;)

[//]: # (python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --cut-after filtered)

[//]: # ()
[//]: # (# FILTERED neu erzeugen, vorhandene TRAJECTORY vorausgesetzt)

[//]: # (python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --start-at filtered --cut-after filtered)

[//]: # ()
[//]: # (# ab SEGMENTED weiterarbeiten)

[//]: # (python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --start-at segmented)

[//]: # (```)

[//]: # ()
[//]: # (**Wichtig:** Für `trajectory` werden die zum Aufnahmezeitpunkt gültigen Kalibrierungen über `calibration_timeline.json` aufgelöst. Ein heute aktiver Calibration Pointer darf nicht rückwirkend auf ältere Runs angewendet werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 11. Zeitbasis)

[//]: # ()
[//]: # (Für alle zeitabhängigen Berechnungen gilt:)

[//]: # ()
[//]: # (```text)

[//]: # (Kamera-Timestamp → delta_cam_ns → dt [s])

[//]: # (```)

[//]: # ()
[//]: # (Nicht einfach `dt = 1 / fps` voraussetzen, wenn reale Timestamps verfügbar sind.)

[//]: # ()
[//]: # (Für 250-fps-Aufnahmen liegt `delta_cam_ns` typischerweise ungefähr bei `4.0e6 ns`, d. h. etwa `0.004 s`.)

[//]: # ()
[//]: # (Numerische Ableitungen, Filter und spätere Simulationsschnittstellen sollen diese gemessene Zeitbasis verwenden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 12. Bildverarbeitung)

[//]: # ()
[//]: # (### Stangen)

[//]: # ()
[//]: # (Die Stangenerkennung basiert auf optischen Markern und der bestehenden Translation-/Rotationslogik. Die Legacy-Algorithmen wurden aus der Vorarbeit von Leoni Schwerdtfeger übernommen und im aktuellen Projekt in eine neue Daten- und Metadateninfrastruktur eingebettet.)

[//]: # ()
[//]: # (Die eigentlichen Algorithmen zur Translation und Rotation sollen möglichst isoliert bleiben; Pfadauflösung, Dateischreiben, Metadaten und Batch-Verarbeitung gehören in die übergeordneten Module.)

[//]: # ()
[//]: # (### Ball)

[//]: # ()
[//]: # (Die Ballposition wird separat mit YOLO bestimmt. Die Ball-Detection bleibt eine eigene Detektionskomponente und soll nicht in die Legacy-Stangenalgorithmen eingebaut werden.)

[//]: # ()
[//]: # (Aktuell relevante Konfiguration:)

[//]: # ()
[//]: # (```text)

[//]: # (configs/computer_vision/yolo_cfg.yaml)

[//]: # (```)

[//]: # ()
[//]: # (Das für die Datensatzverarbeitung verwendete Modell muss in der jeweiligen Metadatei referenziert werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 13. Kalibrierungsabhängigkeiten)

[//]: # ()
[//]: # (Die Reihenfolge ist relevant:)

[//]: # ()
[//]: # (```text)

[//]: # (1. Kamera-/Bildkalibrierung)

[//]: # (2. Ballkalibrierung)

[//]: # (3. Stangenkalibrierung)

[//]: # (4. World-/Koordinatenskalierung)

[//]: # (```)

[//]: # ()
[//]: # (Eine Änderung an Kamera, Objektiv, Fokus, Kamerapose, ROI oder relevanter Mechanik kann nachgelagerte Kalibrierungen ungültig machen.)

[//]: # ()
[//]: # (Vor jeder neuen Datenerhebung ist deshalb der aktuelle Calibration Pointer zu prüfen. Für die spätere Offline-Verarbeitung bereits aufgezeichneter Runs ist hingegen die historische Zuordnung aus `calibration_timeline.json` maßgeblich.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 14. Metadaten und Provenienz)

[//]: # ()
[//]: # (Jede Datenebene besitzt eine eigene `.meta.json`-Datei. Diese soll mindestens nachvollziehbar machen:)

[//]: # ()
[//]: # (- welchem Dataset, welcher Session, welchem Skill und welchem Run das Objekt zugeordnet ist,)

[//]: # (- welche Eingabedatei&#40;en&#41; verwendet wurden,)

[//]: # (- welche Softwareversion bzw. welcher Git-Commit verwendet wurde,)

[//]: # (- welche Parameter verwendet wurden,)

[//]: # (- welche Kalibrierungen aktiv waren,)

[//]: # (- wann die Verarbeitung durchgeführt wurde,)

[//]: # (- welche Qualitätsinformationen verfügbar sind.)

[//]: # ()
[//]: # (RAW-Metadaten enthalten zusätzlich die angeforderte und tatsächlich angewendete Kamerakonfiguration.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 15. Forschungsdatenmanagement)

[//]: # ()
[//]: # (Die Datenarchitektur ist bewusst auf Nachvollziehbarkeit und Nachnutzung ausgelegt:)

[//]: # ()
[//]: # (- RAW-Daten bleiben unverändert.)

[//]: # (- Verarbeitungsebenen werden getrennt gespeichert.)

[//]: # (- offene Formate werden bevorzugt &#40;`CSV`, `JSON`, `YAML`, `NPY`&#41;.)

[//]: # (- Kalibrierungen werden versioniert und über IDs referenziert.)

[//]: # (- Softwarestände werden über Git dokumentiert.)

[//]: # (- Validitätsentscheidungen bleiben im Session-/Skill-Logging erhalten.)

[//]: # (- menschliche Demonstratoren sollen nur über anonymisierte IDs referenziert werden.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 16. Typische Fehlerquellen)

[//]: # ()
[//]: # (### Kamera liefert nicht zuverlässig 250 fps)

[//]: # ()
[//]: # (Prüfen:)

[//]: # ()
[//]: # (- wird direkt auf eine schnelle lokale SSD geschrieben?)

[//]: # (- stimmen ROI und PixelFormat?)

[//]: # (- ist `BayerRG8` tatsächlich angewendet?)

[//]: # (- ist die Belichtungszeit kleiner als die Frameperiode?)

[//]: # (- steigen Host-/Kamerapuffer an?)

[//]: # (- zeigen `delta_cam_ns` oder Frameindizes Lücken?)

[//]: # ()
[//]: # (### Falsche Farben / falsches Bayer-Pattern)

[//]: # ()
[//]: # (RAW ist `BayerRG8`. Für Graustufen-Pipelines nicht blind eine RGB-Konvertierung verwenden. Die im jeweiligen Detektionspfad vorgesehene Konvertierung muss verwendet werden.)

[//]: # ()
[//]: # (### Stangenwinkel springen)

[//]: # ()
[//]: # (Prüfen:)

[//]: # ()
[//]: # (- korrekte aktive Stangenkalibrierung,)

[//]: # (- korrekte Startpositionen/Referenzierung,)

[//]: # (- Marker mechanisch fest,)

[//]: # (- keine verdrehte oder verrutschte Markerhülse,)

[//]: # (- Unwrapping nicht vor der Kalibrierung verfälscht.)

[//]: # ()
[//]: # (### Ballkoordinaten sind systematisch verschoben)

[//]: # ()
[//]: # (Prüfen:)

[//]: # ()
[//]: # (- Ballkalibrierung,)

[//]: # (- Kamera-Pose bzw. Homographie,)

[//]: # (- richtige Höhe der verwendeten Referenzpunkte,)

[//]: # (- keine Verwechslung zwischen Rod-Scaling und Ball-Scaling.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 17. Entwicklungskonventionen)

[//]: # ()
[//]: # (- Python 3.10 ist die Referenzumgebung der Thesis-Pipeline.)

[//]: # (- produktive Pfade nicht hardcoden; über `configs/paths_local.yaml` bzw. Layout-Funktionen auflösen.)

[//]: # (- keine abgeleitete Datei im RAW-Verzeichnis erzeugen.)

[//]: # (- keine leeren CSV-Dateien durch reine Directory-Erstellung erzeugen.)

[//]: # (- Dateien werden von dem Verarbeitungsschritt angelegt, der ihren Inhalt tatsächlich erzeugt.)

[//]: # (- für jede neue Derived-Stufe `build_processing_level_paths&#40;...&#41;` bzw. die zentrale Layout-Abstraktion verwenden.)

[//]: # (- Legacy-Algorithmen möglichst nicht mit Datenmanagementlogik vermischen.)

[//]: # (- Git-Commit in Metadaten festhalten.)

[//]: # (- Fehler nicht durch stilles Überschreiben vorhandener Runs beheben.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 18. Bekannte Übergabepunkte / noch zu prüfen)

[//]: # ()
[//]: # (Vor finaler Übergabe des Repositories sollten folgende Punkte einmal gegen den letzten produktiven Commit geprüft werden:)

[//]: # ()
[//]: # (1. Session-Abschlusslogik `--close-session` prüfen/ergänzen, damit der letzte Skill einer Session explizit als transferbereit markiert werden kann.)

[//]: # (2. sicherstellen, dass keine veralteten `raw/`-/`metadata/`-Layouts mehr von neuen produktiven Funktionen erzeugt werden.)

[//]: # (3. `requirements.txt` oder `pyproject.toml` mit reproduzierbarer Umgebung ergänzen; im vorhandenen Übergabe-Export fehlt eine zentrale Dependency-Datei.)

[//]: # (4. `_history/` und tote auskommentierte Codeblöcke vor Übergabe entweder entfernen oder deutlich als nicht produktiv kennzeichnen.)

[//]: # (5. `active_calibration_pointer.json`, `calibration_timeline.json` und die Pfade in `configs/paths_local.yaml` auf dem Übergaberechner validieren.)

[//]: # (6. den vollständigen Posthoc-Lauf `trajectory → filtered → segmented → representation` einmal mit dem finalen Commit als Regressionstest ausführen.)

[//]: # ()
[//]: # (---)

[//]: # ()
[//]: # (## 19. Weiterführende Dokumentation)

[//]: # ()
[//]: # (Für die operative Nutzung siehe:)

[//]: # ()
[//]: # (- [`HOWTO_Datenaufnahme_und_Nachbereitung.md`]&#40;DOCS____/HOWTO_Datenaufnahme_und_Nachbereitung.md&#41;)

[//]: # (- Datensatzdokumentation unter `documentation/`)

[//]: # (- Skill-Katalog unter `documentation/skill_catalog.json`)

[//]: # (- Kalibrierungsregistry &#40;`active_calibration_pointer.json` und `calibration_timeline.json`&#41; unter `artifacts/registry/`)

[//]: # ()
[//]: # (Die wissenschaftliche Motivation, Systembeschreibung und Herleitung der Datenpipeline sind in der zugehörigen Masterarbeit „Erstellung eines Datensets für Robotic Skill Learning“ dokumentiert.)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (# Foosball-Skill-Sequencing)

[//]: # ()
[//]: # ()
[//]: # (Einstieg in den Code:)

[//]: # ()
[//]: # (1. ``configs/paths_local.yaml`` :)

[//]: # (   1. ``dataset_root`` anpassen )

[//]: # (   2. ``network_root`` anpassen... TODO: muss ich das wirklich? wofür? )

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (===========================================================)

[//]: # ()
[//]: # (Ausführungscode zugehörig zu dem Datensatz "foosball-skill-sequencing". )

[//]: # (Beinhaltet:)

[//]: # (1. Kalibrierung des Aufnahmesystems)

[//]: # (2. Aufnahmeprotokoll der Daten)

[//]: # (3. Verarbeitung der Daten)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (## How-To Kamera-Setup)

[//]: # ()
[//]: # (* welche Kamera? Welches Objektiv?)

[//]: # (* welche Einstellungen gewählt?)

[//]: # ()
[//]: # ()
[//]: # (## Anforderung an Ausführung)

[//]: # (* braucht unbedingt eine SSD als direkt Speicherort, damit die 250 fps garantiert werden können!!)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (## How-To Kalibrierungen &#40;calibration_runs&#41;)

[//]: # ()
[//]: # (Was der Code macht:)

[//]: # (1. undistorted Bild berechnen &#40;``base_und``&#41;)

[//]: # (2. Aufforderung, die Points auszuwählen)

[//]: # (   3. nutzt ``base_und``)

[//]: # (   4. berechnet ``H``)

[//]: # (3. saving images as overlay of points onto undistorted image)

[//]: # (4. )

[//]: # ()
[//]: # ()
[//]: # (Reihenfolge für pick-points:)

[//]: # (1. Top-Left = &#40;0,0&#41;)

[//]: # (2. &#40;w-1,0&#41; = Top-Right)

[//]: # (3. &#40;0,h-1&#41; = Bottom-Left )

[//]: # (4. &#40;w-1,h-1&#41; = Bottom-Right)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (## How-To Aufnahmesession &#40;acquisiton_run&#41;)

[//]: # ()
[//]: # (* Voraussetzung:)

[//]: # (  * paths_local an eigenes Projekt anpassen)

[//]: # ()
[//]: # (1. paths aufsetzen &#40;an // oder \\ denken..ersetzen!!&#41;)

[//]: # (2. unbedingt mit ```--record --new-skill --new-session``` anfangen!!!)

[//]: # (3. für die runs danach KEIN ``--new-session`` mehr benutzen)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (## How-To Aufbereitung der aufgenommenen Daten &#40;posthoc-processing&#41;)

[//]: # ()
[//]: # (* erster Aufbereitungsschritt ALLER aufgenommenen Skills -- Detektion der Rot+Transl+Ball)

[//]: # (* manuelles Aussortieren der invaliden skills)

[//]: # (  * Skill vollständig abgebildet in Video?)

[//]: # (  * individuelles Skill-Ziel erreicht?)

[//]: # (* manuelles Trimmen der valid skills)

[//]: # ()
[//]: # (* Important note: es werden ROHdaten aufgenommen. Um die fps zu erreichen, werden die frames NICHT kalibriert beim Aufzeichnen, bzw abspeichern!)

[//]: # ()
[//]: # ()
[//]: # (## How-To Verarbeitung der Daten für finalen Datensatz)

[//]: # ()
[//]: # ()
[//]: # (## How-To Anwendung in Simulation)

[//]: # ()
[//]: # ()
[//]: # (## How-To Anwendung an realem Tisch)

[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # ()
[//]: # (Aufgabe beschreiben, was genau ist die Rolle vom Repo/dem Code in der Aufgabe?)

[//]: # (# Ordnerstruktur)

[//]: # (# Ausführungsanweisungen &#40;wie man neue Session startet&#41;)

[//]: # (     * Pfade erstetzen zB)

[//]: # ()
[//]: # ()
[//]: # (## NICHT MEHR AKTUELL:)

[//]: # ()
[//]: # (PROJECT_ROOT/)

[//]: # (├─ pyproject.toml)

[//]: # (├─ README.md)

[//]: # (├─ LICENSE)

[//]: # (├─ CITATION.cff)

[//]: # (├─ .gitignore)

[//]: # (│)

[//]: # (├─ configs/)

[//]: # (│  ├─ camera/)

[//]: # (│  │  ├─ basler_default.yaml)

[//]: # (│  │  └─ roi_1432x900.yaml)

[//]: # (│  ├─ calibration/)

[//]: # (│  │  ├─ intrinsics_template.yaml)

[//]: # (│  │  └─ board_definition.yaml)

[//]: # (│  ├─ cv/)

[//]: # (│  │  ├─ rods_and_markers.yaml)

[//]: # (│  │  ├─ graycode.yaml)

[//]: # (│  │  └─ detection_yolo.yaml)

[//]: # (│  ├─ acquisition/)

[//]: # (│  │  ├─ run_template.yaml)

[//]: # (│  │  └─ storage_policy.yaml)

[//]: # (│  └─ paths_local.example.yaml)

[//]: # (│)

[//]: # (├─ data/)

[//]: # (│  ├─ raw/                                      # unverändert, nur append-only)

[//]: # (│  │    └─ <project>/<date>/<run_id>/)

[//]: # (│  │        ├─ raw_frames/)

[//]: # (│  │        │  ├─ frame_000001.png              # optional; oder chunked video/container)

[//]: # (│  │        │  └─ ...)

[//]: # (│  │        ├─ raw_stream/)

[//]: # (│  │        │  ├─ camera_packets.bin             # optional &#40;wenn du device-level sichern willst&#41;)

[//]: # (│  │        │  └─ ...)

[//]: # (│  │        ├─ manifests/)

[//]: # (│  │        │  ├─ checksums.sha256)

[//]: # (│  │        │  └─ file_inventory.csv)

[//]: # (│  │        └─ metadata/)

[//]: # (│  │           ├─ run_metadata.json)

[//]: # (│  │           ├─ config_snapshot.yaml          # exakt verwendete Config &#40;frozen&#41;)

[//]: # (│  │            └─ environment.json             # python, pip freeze, git hash, hostname, os)

[//]: # (│  ├─ interim/                                  # temporär / Zwischenergebnisse &#40;optional&#41;)

[//]: # (│  ├─ processed/                                # bereinigte/kalibrierte Signale)

[//]: # (│  └─ derived/                                  # Features, Trajektorien, Dataset-Splits, etc.)

[//]: # (│       └─ <project>/<date>/<run_id>/)

[//]: # (│           ├─ tables/)

[//]: # (│           │  ├─ frames.parquet                # frame-level metadata &#40;ts, exposure, dropped?&#41;)

[//]: # (│           │  ├─ rods.parquet                  # pro frame x rod: angle, translation, qc metrics)

[//]: # (│           │  ├─ ball.parquet                  # ball detections)

[//]: # (│           │  └─ events.parquet                # segmentation, actions, labels &#40;später&#41;)

[//]: # (│           └─ metadata/)

[//]: # (│              └─ schema_version.json)

[//]: # (│)

[//]: # (├─ artifacts/)

[//]: # (│  ├─ calibrations/                             # H, map1/map2, mtx/dist, ROI, Checks)

[//]: # (│  │    ├─ intrinsics_mtx.npy)

[//]: # (│  │    ├─ dist.npy)

[//]: # (│  │    ├─ homography_H.npy)

[//]: # (│  │    ├─ undistort_map1.npy)

[//]: # (│  │    ├─ undistort_map2.npy)

[//]: # (│  │    └─ combined_map.npy)

[//]: # (│  ├─ models/                                   # z.B. YOLO weights &#40;oder nur pointer&#41;)

[//]: # (│  ├─ figures/                                  # Plots aus Runs)

[//]: # (│  ├─ reports/                                  # automatisch generierte Run-Reports)

[//]: # (│  └─ logs/                                     # Laufzeit-Logs, Profiling, Debug)

[//]: # (│       ├─ pipeline.jsonl)

[//]: # (│       └─ profiling.pstats)

[//]: # (│  ├─ qc/)

[//]: # (│       ├─ calibration_report.md)

[//]: # (│       ├─ cv_qc_summary.json)

[//]: # (│       ├─ pipeline.jsonl)

[//]: # (│       └─ figures/)

[//]: # (│  └─ previews/)

[//]: # (│       ├─ annotated_video.mp4        # optional)

[//]: # (│       ├─ pipeline.jsonl)

[//]: # (│       └─ sample_frames/)

[//]: # (│)

[//]: # (├─ scripts/)

[//]: # (│  ├─ run_camera_stream.py)

[//]: # (│  ├─ run_calibration.py)

[//]: # (│  ├─ run_cv_live.py)

[//]: # (│  ├─ run_cv_offline.py)

[//]: # (│  ├─ run_acquisition.py)

[//]: # (│  └─ export_fdm_package.py)

[//]: # (│)

[//]: # (├─ docs/)

[//]: # (│  ├─ data_management_plan.md)

[//]: # (│  ├─ metadata_schema.md)

[//]: # (│  └─ interface_specs.md)

[//]: # (│)

[//]: # (├─ notebooks/                    # optional, nie „Source of Truth“)

[//]: # (│)

[//]: # (└─ src/)

[//]: # (   └─ foosball_skill_sequencing/)

[//]: # (        ├─ __init__.py)

[//]: # (        ├─ common/)

[//]: # (        │  ├─ config_models.py           # Pydantic/Dataclasses für Config-Schemas)

[//]: # (        │  ├─ io.py                      # einheitliche Reader/Writer &#40;img, csv, parquet&#41;)

[//]: # (        │  ├─ timebase.py                # timestamps, sync, monotonic vs. device time)

[//]: # (        │  ├─ logging.py                 # strukturierte Logs &#40;jsonl&#41;)

[//]: # (        │  ├─ typing.py                  # gemeinsame Types &#40;Frame, Observation, etc.&#41;)

[//]: # (        │  └─ provenance.py              # Run-ID, git hash, env capture)

[//]: # (        ├─ camera/)

[//]: # (        │  ├─ __init__.py)

[//]: # (        │  ├─ basler_device.py           # Device-Adapter &#40;pypylon&#41;)

[//]: # (        │  ├─ frame_grabber.py           # Loop + Backpressure + Drop-Policy)

[//]: # (        │  ├─ triggers.py                # software/hardware trigger abstraction)

[//]: # (        │  └─ simulation.py              # Mock-Kamera &#40;für Tests/offline dev&#41;)

[//]: # (        ├─ calibration/)

[//]: # (        │  ├─ __init__.py)

[//]: # (        │  ├─ intrinsics.py              # mtx/dist Schätzung + QC)

[//]: # (        │  ├─ homography.py              # H schätzen &#40;z.B. 4 Punkte&#41; + QC)

[//]: # (        │  ├─ rectification.py           # map1/map2 + combined maps)

[//]: # (        │  ├─ roi_and_axes.py            # x_lines / line_width / coordinate frames)

[//]: # (        │  └─ artifacts.py               # Save/Load der Kalibrierartefakte)

[//]: # (        ├─ computer_vision/)

[//]: # (        │  ├─ __init__.py)

[//]: # (        │  ├─ preprocessing.py           # gamma/scale/undistort/warp &#40;pipeline&#41;)

[//]: # (        │  ├─ rods/)

[//]: # (        │  │  ├─ translation.py          # cross-corr &#40;ref_marker&#41; / alternative methods)

[//]: # (        │  │  ├─ rotation_graycode.py    # graycode + phase &#40;DFT&#41;)

[//]: # (        │  │  └─ model.py                # RodObservation Schema + validity checks)

[//]: # (        │  ├─ ball/)

[//]: # (        │  │  ├─ yolo_detector.py        # optional; kapselt weights, classes, thresholds)

[//]: # (        │  │  └─ model.py                # BallObservation)

[//]: # (        │  ├─ cv_engine.py               # „run_cv“ als zustandsloser Service)

[//]: # (        │  └─ qc.py                      # CV-Qualitätsmetriken &#40;SNR, corr-peak, etc.&#41;)

[//]: # (        ├─ acquisition/)

[//]: # (        │  ├─ __init__.py)

[//]: # (        │  ├─ pipeline.py                # Orchestrierung: camera -> preprocess -> cv -> store)

[//]: # (        │  ├─ dataset_writer.py          # raw_data + derived tables + manifests)

[//]: # (        │  ├─ buffering.py               # Ringbuffer, chunking, batching)

[//]: # (        │  ├─ schemas.py                 # Tabellenschemata &#40;frames, rods, ball, events&#41;)

[//]: # (        │  └─ run_controller.py          # Start/Stop, keyboard, duration, fps targets)

[//]: # (        ├─ data_management/)

[//]: # (        │  ├─ __init__.py)

[//]: # (        │  ├─ fdm_layout.py              # Pfadkonventionen, Run-Verzeichnisstruktur)

[//]: # (        │  ├─ metadata.py                # metadata.json/yaml writer + validation)

[//]: # (        │  ├─ rocrate.py                 # optional: RO-Crate Export &#40;FDM best practice&#41;)

[//]: # (        │  └─ checksums.py               # sha256 manifests)

[//]: # (        └─ tests/)

[//]: # (           ├─ test_cv_offline.py)

[//]: # (           ├─ test_calibration_io.py)

[//]: # (           └─ test_dataset_writer.py)
