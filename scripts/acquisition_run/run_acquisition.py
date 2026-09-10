"""
Run the complete dataset acquisition workflow for one foosball demonstration.

The script coordinates session and skill selection, camera acquisition, temporary raw-data persistence, raw-data verification, rod start-state
logging, scheduled in-session QC, manual run validation, metadata generation, and final run registration.

Typical workflow:
- start or resume an acquisition session,
- select or create a skill,
- acquire one camera run,
- persist and verify the raw data,
- perform optional in-session QC,
- validate the run manually,
- move the run to its final valid or invalid location,
- write metadata and update run counters.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root:
#   python .\scripts\acquisition_run\run_acquisition.py --record
#
# -------------------------------------------------------------------------
# Session handling
# -------------------------------------------------------------------------
# Continue recording in the most recent session:
#   python .\scripts\acquisition_run\run_acquisition.py --record
# Create a new session automatically:
#   python .\scripts\acquisition_run\run_acquisition.py --record --new-session
# Record explicitly into an existing session:
#   python .\scripts\acquisition_run\run_acquisition.py --record --session session-01_2026-08-24
# Note:
#   --session and --new-session are mutually exclusive.
#
# -------------------------------------------------------------------------
# Skill handling
# -------------------------------------------------------------------------
#
# Continue recording with the currently active skill:
#   python .\scripts\acquisition_run\run_acquisition.py --record
# Start a new skill in the active/latest session:
#   python .\scripts\acquisition_run\run_acquisition.py --record --new-skill
# Start a new skill in an explicitly selected session:
#   python .\scripts\acquisition_run\run_acquisition.py --record --session session-01_2026-08-24 --new-skill
# Record explicitly into an existing skill:
#   python .\scripts\acquisition_run\run_acquisition.py --record --session session-01_2026-08-24 --skill-id skill_007
#
# -------------------------------------------------------------------------
# Optional runtime overrides
# -------------------------------------------------------------------------
# Override recording duration:
#   python .\scripts\acquisition_run\run_acquisition.py --record --duration-s 5
# Override frame rate:
#   python .\scripts\acquisition_run\run_acquisition.py --record --fps 250
# Override chunk size:
#   python .\scripts\acquisition_run\run_acquisition.py --record --chunk-size 250
# Select a specific Basler camera by serial number:
#   python .\scripts\acquisition_run\run_acquisition.py --record --basler-serial <SERIAL_NUMBER>
# Combine multiple runtime overrides:
#   python .\scripts\acquisition_run\run_acquisition.py --record --new-session --duration-s 5 --fps 250 --chunk-size 250
# Unless explicitly overridden, acquisition parameters are loaded from the active YAML configuration resolved through configs/acquisition/active.yaml.
#
# The dataset root is loaded from:
#   configs/paths_local.yaml
# A different path configuration can be selected with:
#   python .\scripts\acquisition_run\run_acquisition.py --record --paths configs/paths_local.yaml
#
# =============================================================================


import shutil
import json
import os
import argparse
from pathlib import Path

from datetime import datetime
from zoneinfo import ZoneInfo


# Session, skill, run-layout, and acquisition-state handling.
from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.data_layout import (
    build_session_layout,
    build_run_layout,
    build_invalid_run_layout
)
from src.foosball_skill_sequencing.dataset_acquisition.in_session_logging.skill_logging import (
    append_run_result,
    create_skill_logging_file,
    get_skill_run_counts
)
from src.foosball_skill_sequencing.dataset_acquisition.in_session_logging.run_validation import (
    ask_run_validation,
)
from src.foosball_skill_sequencing.dataset_acquisition.in_session_logging.run_result_handler import (
    finalize_in_session_qc,
)
from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.utilities.acquisition_state import (
    select_skill_context,
    register_run_result,
    get_latest_session_id,
    create_session_id,
    create_run_id)  # Legacy counter update import removed during acquisition-state refactor.
from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.utilities.data_paths import (
    load_data_root_paths,
    ensure_directory
)

# Camera acquisition and raw-data persistence.
from src.foosball_skill_sequencing.dataset_acquisition.basler_camera_setup.basler_device import BaslerDevice
from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.camera_config import (
    build_runtime_configs,
    resolve_active_acquisition,)
from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.frame_grabber import FrameGrabber
from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.raw_chunk_writer import (
    write_raw_acquisition,
)

# Raw acquisition metadata.
from src.foosball_skill_sequencing.meta_templates.metadata_writers.raw_meta import write_raw_run_metadata

# In-session quality control.
from src.foosball_skill_sequencing.in_session_qc import (
    log_rod_start_state,
    run_in_session_qc,
    should_run_in_session_qc,
)

from src.foosball_skill_sequencing.in_session_qc.qc_utils import (
    verify_raw_chunks,
)


DATASET_ID = "foosball_skill_dataset"
DATASET_INDEX = 1



def main() -> int:
    """Execute one complete acquisition and validation cycle."""

    ap = argparse.ArgumentParser()  # Command-line argument parser.
    mode = ap.add_mutually_exclusive_group(required=True)  # Exactly one acquisition mode is required.

    mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")

    ap.add_argument("--paths", default="configs/paths_local.yaml")

    # Session selection.
    ap.add_argument("--session", default=None, help="Optional explicit session ID.")
    ap.add_argument("--new-session", action="store_true", help="creates new acquisition session.")

    # Skill selection.
    ap.add_argument("--skill-id", default=None, help="Explizite Skill-ID (überschreibt aktiven Skill).")
    ap.add_argument("--new-skill", action="store_true", help="Erzeugt einen neuen Skill-Ordner und setzt ihn aktiv.")

    # Optional runtime overrides. If omitted, values from the active acquisition
    # YAML configuration are used.
    ap.add_argument("--duration-s", type=float, default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--basler-serial", default=None)
    ap.add_argument("--chunk-size", type=int, default=None)
    ap.add_argument("--acquisition-debug", type=bool, default=False)

    args = ap.parse_args()

    if args.session is not None and args.new_session:
        ap.error("--session and --new-session cannot be used together.")  # Mutually exclusive session-selection options.

    # Resolve the configured local dataset root.
    local_root = load_data_root_paths(Path(args.paths))  # Network-root support can be added separately.
    data_root = Path(local_root).resolve()

    # Execute a new acquisition.
    if args.record:

        # Resolve or create the acquisition session.
        if args.session is not None:
            session_id = str(args.session)
        elif args.new_session:
            session_id = create_session_id(data_root)
        else:
            session_id = get_latest_session_id(data_root)
            if session_id is None:
                session_id = create_session_id(data_root)

        session_layout = build_session_layout(data_root=data_root,session_id=session_id)
        session_layout.create_directories()

        # Resolve the active skill and create its logging file if necessary.
        skill_id, created_new_skill = select_skill_context(
            data_root=data_root,
            session_id=session_id,
            new_skill=bool(args.new_skill),
            explicit_skill_id=args.skill_id,
        )

        # When a new skill is started, mark the preceding skill as closed and ready for safe external backup.
        if args.new_skill and created_new_skill:
            new_skill_index = int(skill_id.split("_")[1])

            if new_skill_index > 1:
                previous_skill_id = f"skill_{new_skill_index - 1:03d}"

                transfer_ready_dir = data_root / "demonstration" / session_id / ".transfer_ready"
                transfer_ready_dir.mkdir(parents=True,exist_ok=True,)

                marker_path = transfer_ready_dir / f"{previous_skill_id}.ready"

                marker_data = {
                    "session_id": session_id,
                    "skill_id": previous_skill_id,
                    "closed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                }

                temp_marker = marker_path.with_suffix(".ready.tmp")

                with temp_marker.open("w",encoding="utf-8",) as file:
                    json.dump(marker_data,file,indent=2,)

                    file.flush()
                    os.fsync(file.fileno())

                os.replace(temp_marker,marker_path,)

                print(f"[TRANSFER] Previous skill marked ready: {previous_skill_id}")

        skill_logging_path = session_layout.in_session_logging_dir / f"{skill_id}_logging_file.json"

        # Describe newly created skills interactively. Missing logging files are recreated using the same procedure.
        if created_new_skill or not skill_logging_path.exists():
            create_skill_logging_file(path=skill_logging_path,
                                      session_id=session_id,
                                      skill_id=skill_id,
            )

        existing_skill_counts = get_skill_run_counts(skill_logging_path)

        # Skill-local run numbering includes both valid and invalid runs so that rejected run indices are never reused.
        run_index = existing_skill_counts.total + 1

        # Construct the valid and invalid destination layouts for the new run.
        run_id = create_run_id(session_id=session_id)
        run_layout = build_run_layout(
            data_root=data_root,
            session_id=session_id,
            skill_id=skill_id,
            run_id=run_id,
        )
        run_dir = run_layout.raw.run_dir

        # Legacy direct run-directory creation retained for reference.
        # if run_dir.exists() and any(run_dir.iterdir()):
        #     raise FileExistsError(f"{run_dir} already exists and is not empty!")
        #
        # run_layout.create_directories()

        invalid_layout = build_invalid_run_layout(session_layout=session_layout,
                                                  skill_id=skill_id,
                                                  run_id=run_id,
                                                  frames_filename=run_layout.raw.frames_csv.name,
                                                  metadata_filename=run_layout.metadata.run_json.name,
            )

        # Prevent accidental overwriting of either possible final destination.
        if run_dir.exists():
            raise FileExistsError(f"Valid run destination already exists: {run_dir}")

        if invalid_layout.run_dir.exists():
            raise FileExistsError(f"Invalid run destination already exists: {invalid_layout.run_dir}")

        # Resolve the active acquisition configuration and apply command-line overrides.
        repo_root = Path(__file__).resolve().parents[2]

        resolved = resolve_active_acquisition(repo_root=repo_root)

        acq_cfg, basler_cfg = build_runtime_configs(
            resolved=resolved,
            run_id=run_id,
            fps_override=args.fps,
            duration_s_override=args.duration_s,
            serial_number_override=args.basler_serial,
            chunk_size_override=args.chunk_size,
        )

        # Open and configure the camera, then acquire the run into memory.
        device = BaslerDevice(basler_cfg)
        device.open()

        # Capture both requested and actually applied camera configuration before the device is closed.
        requested_camera_config = (device.requested_config())

        applied_camera_config = (device.applied_config())

        recording_started_at = datetime.now(ZoneInfo("Europe/Berlin"))

        try:
            grabber = FrameGrabber(device=device,acq_cfg=acq_cfg,)

            print()
            print("[ACQ] starting camera acquisition NOW")

            # Legacy direct-to-disk FrameGrabber interface retained for reference.
            # stats = grabber.run(
            #     raw_chunks_dir=(
            #         run_layout.raw.raw_chunks_dir
            #     ),
            #     frames_csv=(
            #         run_layout.raw.frames_csv
            #     ),
            # )

            acquired = grabber.run()

        finally:
            device.close()

        recording_ended_at = datetime.now(ZoneInfo("Europe/Berlin"))

        buffer = acquired.buffer
        stats = acquired.stats

        print()
        print("[ACQ] camera acquisition finished")

        # Persist raw data to a temporary pre-validation area before any QC or manual validation is performed.
        session_dir = session_layout.in_session_logging_dir.parent

        pre_validation_run_dir = (session_dir / ".pre_validation" / skill_id / run_id)
        pre_validation_raw_chunks_dir = (pre_validation_run_dir / "raw_chunks")
        pre_validation_frames_csv = (pre_validation_run_dir / run_layout.raw.frames_csv.name)

        if pre_validation_run_dir.exists():
            raise FileExistsError(f"Pre-validation run already exists: {pre_validation_run_dir}")

        ensure_directory(pre_validation_raw_chunks_dir)

        write_raw_acquisition(raw_chunks_dir=pre_validation_raw_chunks_dir,
                              frames_csv=pre_validation_frames_csv,
                              buffer=buffer,
                              chunk_size=acq_cfg.chunk_size,
                              )

        # Verify that the persisted raw chunks can be reopened and have the expected structural properties.
        raw_integrity = verify_raw_chunks(pre_validation_raw_chunks_dir)

        print()
        print("[RAW] stored and verified")
        print(f"  chunks= {raw_integrity['chunk_count']}")

        print(f"  frames= {raw_integrity['frame_count']}"        )

        # Determine the rod start state for every run independently of the scheduled full in-session QC.
        try:
            log_rod_start_state(repo_root=repo_root,
                                raw_chunks_dir=pre_validation_raw_chunks_dir,
                                in_session_logging_dir=session_layout.in_session_logging_dir,
                                skill_id=skill_id,
                                run_id=run_id,
                                )
        except Exception as exc:
            # Raw data are already persisted. Failure of start-state estimation must therefore not invalidate or delete the acquisition.
            print()
            print("[ROD START STATE] ERROR")
            print(f"  {type(exc).__name__}: {exc}")

        # Run automated in-session QC according to the configured run schedule.
        qc_result = None

        if should_run_in_session_qc(run_index):
            print()
            print(f"[QC] automatic QC for skill run {run_index}")

            try:
                qc_result = run_in_session_qc(repo_root=repo_root,
                                              raw_chunks_dir=pre_validation_raw_chunks_dir,
                                              frames_csv=pre_validation_frames_csv,
                                              output_dir=run_layout.derived.qc_dir,
                                              in_session_logging_dir=session_layout.in_session_logging_dir,
                                              skill_id=skill_id,
                                              run_id=run_id,
                                              run_index=run_index,
                                              fps=float(acq_cfg.fps),
                                              device="cuda:0",
                                              show_rod_plots=True,
                                              )


            except Exception as exc:
                # Raw data are already persisted. A QC failure is recorded but must not destroy the acquisition.
                print()
                print("[QC] ERROR")

                print(f"  {type(exc).__name__}: {exc}")

                qc_result = {
                    "performed": True,
                    "status":"error",
                    "error": f"{type(exc).__name__}: {exc}",
                }

        else:
            print()
            print(f"[QC] skipped for skill run {run_index}")

        # Request manual validation after acquisition and optional QC.
        validation = ask_run_validation(run_id=run_id,qc_result=qc_result,)

        # Select the final raw-data destination according to the validation result.
        if validation.valid:
            target_run_dir = run_layout.raw.run_dir
            target_raw_chunks_dir = run_layout.raw.raw_chunks_dir
            target_frames_csv = run_layout.raw.frames_csv
            target_metadata_json = run_layout.metadata.run_json
        else:
            target_run_dir = invalid_layout.run_dir
            target_raw_chunks_dir = invalid_layout.raw_chunks_dir
            target_frames_csv = invalid_layout.frames_csv
            target_metadata_json = invalid_layout.run_json

        # Move the already persisted pre-validation run to its final valid or invalid destination.
        if target_run_dir.exists():
            raise FileExistsError(f"Final run destination already exists: {target_run_dir}")

        ensure_directory(target_run_dir.parent)

        shutil.move(str(pre_validation_run_dir),str(target_run_dir),)

        # Remove empty pre-validation directories after the run has been moved.
        pre_skill_dir = (session_dir / ".pre_validation" / skill_id)
        pre_root_dir = (session_dir / ".pre_validation")

        if pre_skill_dir.exists() and not any(pre_skill_dir.iterdir()):
            pre_skill_dir.rmdir()

        if pre_root_dir.exists() and not any(pre_root_dir.iterdir()):
            pre_root_dir.rmdir()

        # Generate raw acquisition metadata after the final storage location is known.
        write_raw_run_metadata(output_path=target_metadata_json,
                               data_root=data_root,
                               repo_root=repo_root,

                               # Dataset hierarchy.
                               dataset_id=DATASET_ID,
                               dataset_index=DATASET_INDEX,
                               session_id=session_id,
                               skill_id=skill_id,
                               run_id=run_id,

                               # Run index includes valid and invalid runs.
                               run_index=run_index,

                               # Acquisition timestamps.
                               started_at=recording_started_at,
                               ended_at=recording_ended_at,

                               # Runtime and camera configuration.
                               acquisition_config=acq_cfg,
                               requested_camera_config=requested_camera_config,
                               applied_camera_config=applied_camera_config,

                               # Persisted raw files.
                               raw_chunks_dir=target_raw_chunks_dir,
                               frames_csv=target_frames_csv,
                               )

        # Finalize temporary in-session QC artifacts according to the manual validation result.
        finalize_in_session_qc(valid=validation.valid,
                               qc_dir=run_layout.derived.qc_dir,
                               derived_run_dir=run_layout.derived.run_dir,
                               invalid_run_dir=(None if validation.valid else target_run_dir),
                               )

        # Update the skill-level run log only after raw data and metadata have been stored successfully.
        skill_counts = (append_run_result(path=skill_logging_path,
                                          run_id=run_id,
                                          valid=validation.valid,
                                          note=validation.note,
                                          validated_at=validation.validated_at,
                                          qc_summary=validation.qc_summary,
                                          )
        )

        # Synchronize the session-wide acquisition counter with the updated skill-level statistics.
        counter = register_run_result(data_root=data_root,
                                      session_id=session_id,
                                      skill_id=skill_id,
                                      valid=validation.valid,
                                      skill_run_count=skill_counts.total,
                                      skill_valid_run_count=skill_counts.valid,
                                      skill_invalid_run_count=skill_counts.invalid,
                                      )

        # Print the final acquisition and counter summary.
        print()
        print("=" * 64)
        print("ACQUISITION COMPLETED")
        print("=" * 64)

        print(f"Session:        {session_id}")
        print(f"Skill:          {skill_id}")
        print(f"Run:            {run_id}")
        print(f"Run index:      {run_index}")
        print(f"Valid:          {'yes' if validation.valid else 'no'}")
        print(f"Frames:         {stats.frames_buffered}")
        print(f"Stored at:      {target_run_dir}")

        print()
        print("[SKILL RUNS]")
        print(f"  total:        {skill_counts.total}")
        print(f"  valid:        {skill_counts.valid}")
        print(f"  invalid:      {skill_counts.invalid}")

        print()
        print("[SESSION RUNS]")
        print(f"  total:        {counter.total_run_count}")
        print(f"  valid:        {counter.total_valid_run_count}")
        print(f"  invalid:      {counter.total_invalid_run_count}")

        print("=" * 64)
        print()

        # Keep this as the final terminal output line of the acquisition.
        print(f"Valid Runs für diesen Skill: {skill_counts.valid}")

        return 0


if __name__ == "__main__":
    raise SystemExit(main())