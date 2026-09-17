# HowTo: Data Acquisition and Posthoc Processing

This document is the operational handover guide for the foosball skill dataset pipeline. It is intended for a successor who needs to prepare the system, calibrate it, record expert demonstrations, monitor acquisition quality, back up completed skills, manually define skill segments, and generate the final derived dataset levels.

> **Do not manually repair or alter RAW recordings.** If processing must be changed, rerun the corresponding derived stage from its documented input.

## 1. Operational workflow

The recommended workflow is:

```text
1. Prepare hardware and storage
2. Configure local paths
3. Calibrate the system
4. Start the transfer service
5. Start or resume an acquisition session
6. Record and validate demonstration runs
7. Complete skills and verify backup transfer
8. Generate trajectory data
9. Filter trajectories
10. Determine and document manual trimming limits
11. Segment all valid runs of a skill
12. Perform skill-level DMP parameter grid search
13. Generate movement representations
14. Perform final quality checks
```

The canonical dataset processing hierarchy is:

```text
RAW
 ↓
trajectory
 ↓
filtered
 ↓
segmented
 ↓
representation
```

[//]: # (The DMP grid search is an auxiliary analysis step between `segmented` and `representation`. It does not create a canonical processing level and its intermediate results are not part of the final dataset.)

# Part I — System preparation

## 2. Repository and environment

Run productive commands from the repository root. Before a productive session, record or check the software state:

```bash
git status
git rev-parse HEAD
```

Reference environment:

```text
Python 3.10
```

Python dependencies are managed by `uv`:

```bash
uv sync --locked
```

The Basler Pylon runtime must be installed separately and the camera must be accessible through `pypylon`. Compatible NVIDIA/CUDA drivers are required when GPU processing is used.

DMP functionality uses the external repository:

```text
src/external/Robust_NDPs_IsaacSim/
```

Reference state:

```text
remote_url:  https://github.com/Jaykixx/Robust_NDPs_IsaacSim.git
branch:      Thesis_Pfenning
commit_hash: 5a232eefb6621f8b96a7f25ff08482f2a4dafb00
date:        2026-09-08T15:37:15+02:00
```

## 3. Storage and local paths

The 250-fps RAW camera stream requires a fast local SSD for acquisition. Do not record directly to a network share, slow HDD, or removable medium with uncertain sustained write performance.

Machine-specific paths are configured in:

```text
configs/paths_local.yaml
```

The acquisition root must point to the local SSD dataset root. The transfer configuration contains at least:

```yaml
transfer:
  source_root: ...
  hdd_root_1: ...
  hdd_root_2: ...
  poll_interval_s: 2.0
```

`source_root` must refer to the same dataset populated by `run_acquisition.py`. With the current dual-HDD transfer mode, both HDD targets are required and must represent different physical storage locations.

Before recording, verify free SSD capacity, write permissions, dataset path, and both backup targets.

## 4. Physical system check

### Camera

- camera mechanically fixed and centered above the table;
- lens and focus unchanged;
- stable USB3 connection;
- reproducible illumination (use both the room lighting and lamp fixed above table);
- no unexpected object obstructing the field of view.

### Foosball table

- all relevant rods move freely (feel free to lubricate with WD-40);
- marker cylinders are mechanically fixed;
- markers are clean and visible;
- figures and ball match the intended experiment setup (otherwise create an adapted project_setup.yaml).

Rotational slippage of a marker cylinder changes the absolute rod-angle reference. If a marker cylinder was loosened, removed, replaced, or visibly rotated, repeat the rod calibration before collecting new demonstrations.

## 5. Acquisition camera configuration

The active acquisition configuration is resolved through:

```text
configs/acquisition/active.yaml
```

Reference acquisition settings:

```yaml
pixel_format: BayerRG8
fps: 250
exposure_time_micros: 3500
roi:
  width: 1432
  height: 900
  offset_x: 24
  offset_y: 96
chunk_size: 500
```

`BayerRG8` is the canonical RAW format. RAW frames are intentionally stored without geometric calibration or final color conversion. Geometric remapping and model-specific image conversion are performed later.

The RAW metadata distinguish requested and actually applied camera settings. Use the applied values when diagnosing an acquisition.

# Part II — Calibration

## 6. When to recalibrate

Repeat calibration when relevant geometry changes, including camera pose or height, lens/focus, ROI, table geometry, marker mounting/orientation, rod-marker mounting, or physical reference points. Illumination changes do not necessarily invalidate geometric calibration but can affect computer-vision performance and must be tested.

Always use the calibration order:

```text
1. Camera calibration
2. Ball calibration
3. Rod calibration
4. World scaling
```

## 7. Camera calibration

```bash
python .\scripts\calibration_runs\run_camera_calibration.py --make-active
```

Artifacts are stored below:

```text
artifacts/calibrations/calib_<timestamp>_camera/
```

Before execution, use the Basler viewer (App installed on computer) to verify that the camera is centered and aligned with the table.

During homography definition, select the four symmetric physical table reference points in this order:

```text
1. top-left
2. top-right
3. bottom-right
4. bottom-left
```

A second interactive step defines the vertical center line of the five marker-equipped rods. Select the visually estimated symmetry axis of each rod.

After calibration, inspect the stored preview and verify plausible field geometry, point ordering, and rod x-lines.

## 8. Ball calibration

```bash
python .\scripts\calibration_runs\run_ball_calibration.py --make-active
```

Artifacts are stored below:

```text
artifacts/calibrations/calib_<timestamp>_ball/
```

Select the four points in the configured order:

```text
1. top_left
2. top_right
3. bottom_right
4. bottom_left
```

The physical reference positions are defined in:

```text
configs/calibration/calib_ball_config.yaml
```

Use field-level reference points for ball scaling. Do not substitute rod-height geometry because projection differs with object height.
[ATTENTION:] The inner (!) corners of the penalty areas are used as reference points. 

## 9. Rod calibration

```bash
python .\scripts\calibration_runs\run_rod_calibration.py --make-active
```
Make use of the four designated printed cubes; one for each rod. Follow the instructions given in the terminal.

Artifacts are stored below:

```text
artifacts/calibrations/calib_<timestamp>_rods/
```

Calibrated human-operated rods:

```text
bar_3_b
bar_5_b
bar_2_b
bar_1_b
```

### Image 1 — upper mechanical stop

1. Move all four human-operated rods to the stop on the human side; in the camera view this is the upper stop.
2. Clamp one calibration cube per rod between the rod/figure geometry and the corresponding stop side.
3. Align the figures consistently in one rotational direction.
4. Press `ENTER` when all rods are correctly positioned.

### Image 2 — lower mechanical stop

1. Move all four rods to the stop on the autonomous/motor side; in the camera view this is the lower stop.
2. Move each calibration cube to the opposite side.
3. Align the figures in the opposite rotational direction.
4. Press `ENTER` for the second image.

The opposing configurations are used to derive translation scaling and the angular zero reference.

| Rod | Translation range |
|---|---:|
| `bar_3_b` | `-116.0 ... +116.0 mm` |
| `bar_5_b` | `-57.5 ... +57.5 mm` |
| `bar_2_b` | `-182.5 ... +182.5 mm` |
| `bar_1_b` | `-118.5 ... +118.5 mm` |

## 10. World scaling

```bash
python .\scripts\calibration_runs\run_world_scaling.py --make-active
```

The script combines the active ball and rod calibration results with the configured physical reference coordinates and stores pixel-to-millimetre scaling below:

```text
artifacts/world_scaling/world_scaling_<timestamp>/
```

## 11. Calibration registry and historical processing

The active calibration state is referenced through:

```text
artifacts/registry/active_calibration_pointer.json
```

For historical posthoc processing, do not apply whichever calibration is active today. The trajectory pipeline resolves the calibration valid for the recorded run using the calibration history/timeline. Do not select calibration artifacts by simply taking the newest directory.

Before productive demonstrations, inspect all calibration images, the active pointer, and at least one diagnostic state-detection example.

# Part III — Skill conventions

## 12. Skill categories

The dataset uses three skill categories:

1. `pass`
2. `control`
3. `shot`

A longer foosball sequence can therefore be composed from a pass from a rear rod to a forward rod, followed by a control motion that positions the ball for a shot, and finally a shot from that placement. The recorded control skills were selected to connect to both the recorded passes and shots and therefore support later skill sequencing.

## 13. Ball-position notation

`ball_position` is represented as exactly two entries:

```text
[start_zone, end_zone]
```

The second entry may be `null` when the skill has no defined terminal ball zone, for example a shot into the goal:

```json
["f1_B3_fp", null]
```

A pass that starts at the second figure of the midfield rod and is caught at the first figure of the offense rod can be represented as:

```json
["f2_B5_rs", "f1_B3_bf"]
```

### Figure identifier

`f1`, `f2`, ... denote the figures on a rod. In top view, numbering increases from the human side toward the autonomous side, corresponding to increasing world `y`.

### Rod identifier

- `B3`: offense
- `B5`: midfield
- `B2`: defense
- `B1`: goalkeeper

### Contact/location suffix

- `ff`: front flank
- `bf`: back flank
- `fp`: front pin
- `bp`: back pin
- `lf`: left side
- `rs`: right side

Interpretation:

- **flank**: the figure is approximately vertical and forms a pocket; the ball contacts the inclined flank surface (long side of figure);
- **pin**: the ball is trapped to one side by the lower edge of the figure;
- **side**: the ball contacts the short side of a figure;
- **left**: positive world `y` side;
- **right**: negative world `y` side;
- **front**: toward the opponent goal, positive world `x` direction;
- **back**: toward the own goal, negative world `x` direction.

## 14. Recorded skill overview

### Pass

| Session / skill | Skill name | Ball-position sequence |
|---|---|---|
| `se-01 skill_008` | Brush Pass to Wall | `f1_B5_ff -> f1_B3_bf` |
| `se-01 skill_009` | Brush Pass to Inner Field (diagonal) | `f1_B5_ff -> f1_B3_bf` |
| `se-01 skill_012` | Long Pass to Field, straight (DOUBLE) | `f1_B2_fs -> f1_B3_bf` |
| `se-01 skill_015` | Long Pass to Wall (DOUBLE) | `f1_B2_ls -> f1_B3_bf` |
| `se-02 skill_005` | Back Pin to Brush Pass Field, diagonal | `f2_B5_bp -> f1_B5_ff -> f1_B3_bf` (caught in pocket or redirected to `f2_B3`) |

### Control

| Session / skill | Skill name | Ball-position sequence |
|---|---|---|
| `se-01 skill_001` | Front Pin to Front Pin | `f2_B3_fp -> f1_B3_fp` |
| `se-01 skill_004` | Tic-Tac | `f2_B5_rs <-> f1_B5_lf` (cycling between the two figures) |
| `se-01 skill_013` | Side to Front Pin | `f1_B3_ls -> f2_B3_fp` |
| `se-02 skill_001` | Outer Side to Wall for Push Shot | `f1_B3_rs -> wall -> f1_B3_ls -> f3_B3_rs -> f2_B3_ls` |
| `se-02 skill_006` | Front to Back Pin (and back) | `f2_B3_fp -> f2_B3_bp` and back on the same figure |

### Shot

| Session / skill | Skill name | Start zone |
|---|---|---|
| `se-01 skill_005` | Push Shot, Long | `f2_B3_ls` |
| `se-01 skill_006` | Push Shot, Short (E001) | `f2_B3_ls` |
| `se-01 skill_007` | Slice Shot | `f2_B3_ls` |
| `se-01 skill_010` | Jet Shot, Center, static | `f2_B3_fp` |
| `se-01 skill_011` | Jet Shot, Center, wobbling | `f2_B3_fp` |
| `se-02 skill_002` | Jet Shot, Left | `f2_B3_fp` |
| `se-02 skill_003` | Push Shot, Short (E002) | `f2_B3_ls` |
| `se-02 skill_004` | Push with Countermovement | `f1_B2_ls` |
| `se-02 skill_007` | Pin Shot, center/long | `f2_B3_fp` |

## 15. Extending the skill set from the recorded data

The recorded skill selection does not represent the complete set of skills used intuitively by experienced foosball players. Especially for passing and control, continuous and intuitive sub-motions were grouped into discrete dataset skills to obtain a tractable skill catalog.

The dataset can nevertheless support additional derived skills. For example, shots were recorded only in one translational direction for time-efficiency reasons. A pull shot is translationally symmetric to a corresponding push shot; reversing the detected `y` trajectory while retaining the rotational sequence can therefore provide a mirrored motion hypothesis. In addition, several recorded skills contain meaningful sub-motions that may be extracted (by manual segmentation) and treated as separate skills in future work. Such transformations must be documented as derived data and must not overwrite the original demonstrations.

## 16. Possible reasons for invalidating a run

- timing error;
- operational/handling error;
- inaccurate execution;
- hand visible in the recording;
- goal not hit;
- ball not hit;
- ball not caught;
- hit on an opponent figure.

# Part IV — Acquisition and backup

## 17. Start the transfer service

Run the transfer daemon in a separate terminal:

```bash
python .\scripts\acquisition_run\safe_skill_transfer.py --paths .\configs\paths_local.yaml
```

Before first productive use on a new machine or drive configuration, perform a non-destructive test:

```bash
python .\scripts\acquisition_run\safe_skill_transfer.py --paths .\configs\paths_local.yaml --once --no-delete
```

With dual-HDD mode enabled, each file is hashed with SHA-256, written to both HDDs, independently read back and verified, and the SSD source is verified again before source deletion. If any required verification fails, the heavy SSD source data are retained.

## 18. Start or continue an acquisition session

Start a new session:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-session
```

If no active skill exists, `skill_001` is initialized automatically and the skill description is requested interactively.

Record another run in the active skill:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record
```

Start a new skill:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --new-skill
```

When a new skill is created, the previous skill is marked transfer-ready below:

```text
demonstration/<session>/.transfer_ready/<previous_skill>.ready
```

To continue a known session explicitly:

```bash
python .\scripts\acquisition_run\run_acquisition.py --record --session session-02_2026-08-25
```

Do not combine `--session` and `--new-session`.

Optional acquisition overrides include `--duration-s`, `--fps`, `--basler-serial`, and `--chunk-size`. Use them only when intentionally deviating from the active YAML configuration.

## 19. Transactional acquisition behavior

For each run, the acquisition runner determines session, skill, run ID, and skill-local run index; records the requested and applied camera configuration; stores the RAW data first in the pre-validation area; verifies written chunks; records rod start-state information; optionally performs scheduled in-session QC; asks for manual validity classification; moves the run into the valid or invalid hierarchy; and finally updates RAW metadata, skill logging, and counters.

Valid run:

```text
demonstration/<session>/<skill>/<run>/
```

Invalid run:

```text
demonstration/<session>/invalid_skills/<skill>/<run>/
```

Rejected run IDs are retained and are not reused.

## 20. Skill logging

Each skill has:

```text
in_session_logging/<skill_id>_logging_file.json
in_session_logging/<skill_id>_rod_start_positions.csv
```

The logging file is the authoritative source for the skill description, `bar_used`, expert IDs, run validity, operator notes, and whether in-session QC was performed. Do not infer `qc_done` only from the existence of auxiliary files.

## 21. Final skill transfer limitation

A `.transfer_ready` marker is created when the next skill is started. Therefore, the last skill of a session requires explicit attention before stopping the transfer service. Verify `.transfer_ready`, `.transfer_state`, and both backup targets. Do not assume that the final skill was transferred automatically, and do not disconnect the drives while transfer or verification is active.

# Part V — Posthoc processing

## 22. Central posthoc runner

Entry point:

```text
scripts/posthoc_processing/run_posthoc_pipeline.py
```

Canonical processing order:

```text
trajectory -> filtered -> segmented -> representation
```

Only valid runs below `demonstration/<session>/<skill>/<run>/` are automatically discovered. `invalid_skills/` is excluded.

A valid run is discovered when it contains:

```text
<run-id>_raw.meta.json
<run-id>_frames.csv
raw_chunks/
```

## 23. Recommended posthoc sequence

Because trimming is currently manual and DMP parameter selection is skill-wide, use the pipeline in phases.

### Phase A — trajectory and filtering

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --cut-after filtered
```

This generates the full reconstructed and filtered trajectories required for manual trimming.

### Phase B — manual trimming

Inspect the filtered trajectories and enter the selected frame ranges into:

```text
configs/posthoc_processing/trimming.yaml
```

The methodology is described in Section 27.

### Phase C — segmentation, grid search, and representation

After trimming limits have been documented for all valid runs to be represented:

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --start-at segmented
```

A DMP parameter grid search is performed between the segmentation and representation stages. The grid search is executed once per skill for which segmented runs are available. The selected DMP parameters are stored in ``configs/posthoc_processing/dmp_params.yaml``.

The representation stage then uses these selected parameters to generate the movement representation for the corresponding runs.



### Important skill-level requirement

The grid search selects one DMP parameter configuration for the complete skill. Therefore, before a new grid search is allowed, the pipeline requires segmented trajectories for **all valid runs of that session/skill**, not merely for the run supplied on the command line. This prevents parameter selection from depending on an incomplete subset of demonstrations.

## 24. Restricting the posthoc run

One session:

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --session session-02_2026-08-25
```

One skill:

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --session session-02_2026-08-25 --skill skill_007
```

One run:

```bash
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46
```

`--start-at` and `--cut-after` are inclusive. Starting at an intermediate stage requires the preceding stage output to exist.

Use `--stop-on-error` to abort at the first failed run. Use `--device cpu` when CUDA should not be used for trajectory detection. Use `--no-dmp-plot` to suppress the optional DMP diagnostic plot.

## 25. `trajectory` stage

Purpose: reconstruct observable state variables from the RAW camera recording.

Inputs include RAW chunks, frame/timing CSV, RAW metadata, historical calibration resolution, computer-vision configuration, and the ball-detection model.

Output:

```text
derived/<session>/trajectory/<skill>/<run>/
├── <run-id>_trajectory.csv
├── <run-id>_trajectory.meta.json
└── artifacts/
    ├── state_detection/
    └── in_session_qc/
```

The trajectory level retains detector evidence. Implausible ball positions are not destructively removed here merely to make later filtering easier.

## 26. `filtered` stage

Filtering parameters are read exclusively from:

```text
configs/posthoc_processing/filter_params.yaml
```

Current structure:

```yaml
Kalman_filter:
  eta: 10000.0
  var: 0.01
Savitzky_golay:
  window_length: 21
  polyorder: 3
```

The central runner has no numerical filter fallback and no CLI override for these values.

The filtering stage can mark physically impossible ball observations as `NaN` in its unfiltered copy and close resulting gaps during filtering, while the original detector output remains preserved in `trajectory`.

The measured camera time base `delta_cam_ns` is preferred for time-dependent processing. A fixed `1/250 s` is only a fallback when actual camera timing is unavailable.

Output:

```text
derived/<session>/filtered/<skill>/<run>/
├── <run-id>_filtered.csv
└── <run-id>_filtered.meta.json
```

## 27. Manual trimming methodology

> **Current status:** trimming is still performed manually. The signal deviation and frame boundaries are read manually from the filtered trajectories. This is a clear candidate for automation when processing larger skill sets.

### 27.1 Procedure

1. Run state detection and filtering for all frames so that `<run-id>_filtered.csv` exists.
2. Determine the relevant rod from the skill description/logging (`bar_used`).
3. Inspect the filtered translation and/or rotation signal of that rod, for example:

```text
bar_3_b_y_trans_mm_filtered
bar_3_b_angle_combined_unwrapped_deg_filtered
```

4. Determine the stationary reference value immediately before/after the demonstrated motion.
5. Use the following deviation thresholds as the manual criterion for movement onset/offset:

```text
translation: ±0.2 mm
rotation:    ±0.1°
```

6. The first frame at which either relevant translation or rotation exceeds the chosen tolerance is treated as the detected motion start. Determine the motion end analogously from the return to the stationary region / final stationary state.
7. Add a short symmetric buffer so that the skill is not cut exactly at the first detected deviation.

### 27.2 Buffer convention

The **total additional buffer** should correspond to approximately `10 %` of the detected skill length and is distributed before the detected start and after the detected end. Each side is capped at `5 frames`, which corresponds to approximately `20 ms` at 250 fps.

For an approximately `240 ms` Jet Shot (`~60 frames`), a total 10 % buffer corresponds to approximately `6 frames`, i.e. approximately `3 frames` before and `3 frames` after the detected interval. Using the full `±5 frames` would add approximately `40 ms` in total, or about `16.7 %` of a 240-ms skill, and is therefore unnecessarily large for such a short motion.

The resulting frame limits are written to:

```text
configs/posthoc_processing/trimming.yaml
```

Do not trim CSV files manually. The stored frame limits are the reproducible definition of the segmentation.

When defining limits, verify that the complete relevant rod motion and ball interaction are retained, unnecessary stationary lead-in/out is removed, and all demonstrations of one skill follow the same segmentation logic.

## 28. `segmented` stage

Purpose: remove recording lead-in and lead-out and retain only the skill-relevant episode.

Input:

```text
<run-id>_filtered.csv
```

Output:

```text
derived/<session>/segmented/<skill>/<run>/
├── <run-id>_segmented.csv
└── <run-id>_segmented.meta.json
```

The canonical processing identifier is `segmented`. Earlier notes may refer to the same conceptual stage as `trimmed`.

The relevant rod stored in segmented metadata is later used by the representation stage.

## 29. DMP parameter grid search

The grid search is executed automatically before representation unless `--grid-search-done` is supplied.

The auxiliary runner is located at:

```text
scripts/posthoc_processing/param_analysis/run_dmp_grid_search.py
```

### Relevant rod

The grid search reads the relevant rod from the authoritative skill logging file:

```text
demonstration/<session>/in_session_logging/<skill>_logging_file.json
```

Specifically, it uses `skill.bar_used` and maps `B1`, `B2`, `B3`, or `B5` to the corresponding canonical dataset rod prefix. The current DMP representation requires exactly one relevant rod per skill.

### Search space

```text
num_rbfs:     10, 25, 50, 75, 100, 150, 200, 250, 500, 1000
gain_scale:   2.5, 5.0, 10.0, 25.0
tau_scale:    1.0
weight_scale: 1.0
kernel:       gaussian
```

Each candidate is fitted to every segmented run of the skill. A candidate is eligible only if it succeeds on all runs. Selection is primarily based on the smallest median `score_mean_nrmse` across runs.

### Auxiliary outputs

Intermediate search results are written below:

```text
<DATA_ROOT>/_auxiliary/dmp_grid_search/<session>/<skill>/
├── grid_results_per_run.csv
└── skill_grid_aggregate.csv
```

`_auxiliary/` is intentionally outside the canonical dataset processing hierarchy and is not part of the final publishable dataset.

### Selected parameter configuration

After a successful skill-level search, the selected configuration is written into the repository file:

```text
configs/posthoc_processing/dmp_params.yaml
```

Example:

```yaml
session-01_2026-08-24:
  skill_004:
    num_rbfs: 200
    gain_scale: 10.0
    tau_scale: 1.0
    weight_scale: 1.0
    kernel: gaussian
```

The representation stage reads these values. It does not silently fall back to hard-coded defaults.

The grid-search result table is written incrementally so an interrupted search can be resumed. Previously successful run/candidate combinations are skipped unless the search is explicitly restarted.

## 30. `representation` stage

Purpose: fit a Dynamic Movement Primitive representation to the segmented trajectory using the skill-specific parameter configuration selected by the grid search.

Output:

```text
derived/<session>/representation/<skill>/<run>/
├── <run-id>_representation.meta.json
├── dmp_rollout.csv
├── theta_translation_dmp.npz
├── theta_rotation_dmp.npz
└── dmp_rollout.png            # optional
```

`dmp_rollout.csv` stores the time-aligned segmented input, DMP rollout, derivatives, and reconstruction errors. The `.npz` files store the fitted translational and rotational DMP parameters. Representation metadata contain the selected rod, DMP parameters, time-base behavior, unit conversion, simulation-coordinate transformation, and NRMSE quality metrics.

## 31. Rerunning stages

Rerunning a stage writes the new output to the same level-specific target path while leaving upstream data unchanged unless those stages are also selected. If an upstream level changes, regenerate all dependent downstream levels.

Examples:

```bash
# Filtering only
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --start-at filtered --cut-after filtered

# Segmentation only
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --start-at segmented --cut-after segmented

# Representation with an already completed grid search
python .\scripts\posthoc_processing\run_posthoc_pipeline.py <DATA_ROOT> --start-at representation --grid-search-done
```

# Part VI — Quality control

## 32. RAW checks

Inspect expected versus recorded frame count, chunk count, timestamp monotonicity, applied pixel format, frame rate, ROI, exposure, and camera serial number. At 250 fps, frame spacing should be close to 4 ms, but use logged timing for numerical processing.

## 33. Trajectory checks

Check frame-index monotonicity, ball plausibility, physically meaningful rod translations, correct angle unwrapping, systematic coordinate offsets, and diagnostic state-detection artifacts. Diagnose RAW, calibration, preprocessing, detection, or scaling errors before adjusting the filter.

## 34. Filtered-data checks

Check plausible gap closure, absence of artificial oscillations, preservation of fast skill dynamics, stable velocity/acceleration, and angle continuity.

## 35. Segmentation checks

Check that the start precedes the relevant action, the complete skill and ball interaction are retained, the end is not cut off, and the same manual criterion was used across runs of the skill.

## 36. Representation checks

Check that DMP rollouts follow the segmented trajectories qualitatively, extrema and motion direction are reproduced, and reconstruction metrics and selected parameters are documented.

# Part VII — Troubleshooting and handover rules

## 37. Common problems

### Too few frames

Check requested duration, RAW metadata, `frames.csv`, chunk counts, camera timestamps, camera/host buffering, and SSD performance.

### Incorrect image colors

RAW is `BayerRG8`. Incorrect visualization commonly results from a wrong Bayer conversion and does not necessarily indicate corrupted RAW data.

### Rod angles suddenly shifted

Check marker-cylinder rotation, rod calibration, camera calibration, rod start state, and marker visibility.

### Ball positions systematically shifted

Check camera homography, ball calibration, world scaling, and whether field-level rather than rod-height reference geometry was used.

### No QC files for a run

Check the run entry in skill logging first. Full in-session QC is not executed for every run.

## 38. Do not

- modify RAW `.npy` chunks manually;
- reuse rejected run IDs;
- store derived files inside RAW run directories;
- infer run validity from file existence instead of skill logging;
- hard-code local user paths in productive modules;
- use `dt = 1/250` when valid camera timing is available;
- replace historical calibration IDs silently;
- treat `_auxiliary/` grid-search output as final dataset content;
- disconnect backup HDDs while transfer or verification is active;
- delete SSD source data before verified backup completion.

## 39. Minimum handover smoke test

A successor should complete this chain once:

- [ ] configure `configs/paths_local.yaml`;
- [ ] open the Basler camera in Pylon Viewer;
- [ ] verify the active acquisition configuration;
- [ ] inspect or perform all four calibration steps;
- [ ] start the safe-transfer daemon;
- [ ] create a test acquisition session;
- [ ] record and validate one run;
- [ ] inspect skill logging and RAW metadata;
- [ ] generate `trajectory` and `filtered`;
- [ ] determine and store manual trimming limits;
- [ ] generate `segmented` for all valid runs of the test skill;
- [ ] run the DMP grid search;
- [ ] verify the generated entry in `dmp_params.yaml`;
- [ ] generate `representation`;
- [ ] trace the representation through metadata back to the segmented, filtered, trajectory, and RAW source and to the applied calibration.

If this chain succeeds, the core acquisition and posthoc infrastructure is operational.
