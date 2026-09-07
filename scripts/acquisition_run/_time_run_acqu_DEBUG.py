# """
# python .\scripts\run_acquisition.py
#
#     Erste Aufnahme in neuer Session (Skill wird automatisch `skill_001`)
#          --record --session session_2026-02-12
#     Neuen Skill starten (ab jetzt gehen neue Runs in den neuen Skill)
#          --record --session session_2026-02-12 --new-skill
#      Explizit Skill setzen (überschreibt „active skill“)
#         --record --session session_2026-02-12 --skill-id <dein_skill_id>
#

# IMMER ZUSÄTZLICH
#     --show-plots --open-pdf --duration-s 5
#
# Sonst noch nötig vielleicht:
#     --show-plots --open-pdf --process-existing "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-02_09-46-28"


# python .\scripts\run_acquisition.py  --record --session session_2026-02-12 --show-plots --open-pdf

# """
from datetime import datetime
import time
import shutil

import argparse
from pathlib import Path

from datetime import datetime
from zoneinfo import ZoneInfo


# ---------------------------
# -- Session + run layout creation
# ---------------------------
from src.foosball_skill_sequencing.v2_dataset_acquisition.directories_counter_setup.data_layout import (
    build_session_layout,
    build_run_layout,
    build_invalid_run_layout
)
from src.foosball_skill_sequencing.v2_dataset_acquisition.in_session_logging.skill_logging import (
    append_run_result,
    create_skill_logging_file,
    get_skill_run_counts
)
from src.foosball_skill_sequencing.v2_dataset_acquisition.in_session_logging.run_validation import (
    ask_run_validation,
)
from src.foosball_skill_sequencing.v2_dataset_acquisition.in_session_logging.run_result_handler import (
    finalize_in_session_qc,
)
from src.foosball_skill_sequencing.v2_dataset_acquisition.directories_counter_setup.utilities.acquisition_state import (
    select_skill_context,
    register_run_result,
    get_latest_session_id,
    create_session_id,
    create_run_id)  # bump_counter_on_new_run,
from src.foosball_skill_sequencing.v2_dataset_acquisition.directories_counter_setup.utilities.data_paths import (
    load_data_root_paths,
    ensure_directory
)

# ---------------------------
# -- Acquisiton
# ---------------------------
from src.foosball_skill_sequencing.v2_dataset_acquisition.basler_camera_setup.basler_device import BaslerDevice
from src.foosball_skill_sequencing.v2_dataset_acquisition.recording_setup.camera_config import (
    build_runtime_configs,
    resolve_active_acquisition,)
from src.foosball_skill_sequencing.v2_dataset_acquisition.recording_setup.frame_grabber import FrameGrabber
from src.foosball_skill_sequencing.v2_dataset_acquisition.recording_setup.raw_chunk_writer import (
    write_raw_acquisition,
)

# ---------------------------
# -- Metadata
# ---------------------------
from src.foosball_skill_sequencing.v2_meta_templates.metadata_writers.raw_meta import write_raw_run_metadata

# ---------------------------
# -- In-session-QC
# ---------------------------
from src.foosball_skill_sequencing.v2_in_session_qc import (
    log_rod_start_state,
    run_in_session_qc,
    should_run_in_session_qc,
)

from src.foosball_skill_sequencing.v2_in_session_qc.qc_utils import (
    verify_raw_chunks,
)


DATASET_ID = "foosball_skill_dataset"
DATASET_INDEX = 1



def main() -> int:
    script_start_dt = datetime.now()
    script_start_perf = time.perf_counter()

    print(
        f"\nSkriptausführung gestartet: "
        f"{script_start_dt.strftime('%Y-%m-%d %H:%M:%S')}"
    )

    try:
            ap = argparse.ArgumentParser()  # non-required args
            mode = ap.add_mutually_exclusive_group(required=True)  # making args required

            mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")
            mode.add_argument("--commit-raw-chunks",type=str,metavar="RUN_REF",help="Commit a local run to network and convert chunks to PNG. RUN_REF may be a run_dir path or a run-id.")
            mode.add_argument("--process-existing",type=str,metavar="PATH",help="Run offline CV + plotting on an existing run. PATH may point to run_dir,raw_chunks/, or raw_frames_png/.")

            ap.add_argument("--paths", default="configs/paths_local.yaml")

            # session selection
            ap.add_argument("--session", default=None, help="Optional explicit session ID.")
            ap.add_argument("--new-session", action="store_true", help="creates new acquisition session.")

            # skill selection
            ap.add_argument("--skill-id", default=None, help="Explizite Skill-ID (überschreibt aktiven Skill).")
            ap.add_argument("--new-skill", action="store_true", help="Erzeugt einen neuen Skill-Ordner und setzt ihn aktiv.")

            # optional overrides. if omitted, YAML values are used (configs > acquisition)
            ap.add_argument("--duration-s", type=float, default=None)
            ap.add_argument("--fps", type=float, default=None)
            ap.add_argument("--basler-serial", default=None)
            ap.add_argument("--chunk-size", type=int, default=None)
            ap.add_argument("--acquisition-debug", type=bool, default=False)


           #
            # # commit options
            # ap.add_argument("--png-compression", type=int, default=3)
            #
            # # offline CV options
            # ap.add_argument("--skip-cv", action="store_true", help="Skip offline CV.")
            # # ap.add_argument("--no-plot", action="store_true", help="Disable plots (plotting only).")
            # ap.add_argument("--no-plot", type=str2bool, nargs="?", const=True, default=True, help="Disable plotting.")
            # ap.add_argument("--show-plots", action="store_true", help="Display plots inline in PyCharm SciView.")
            # ap.add_argument("--open-pdf", action="store_true", help="Open generated QC PDF after plotting.")
            #
            # ap.add_argument("--output-dir",type=str,default=None,help="Optionaler Zielordner für posthoc CV/Plot-Outputs bei --process-existing.",)



            args = ap.parse_args()

            if args.session is not None and args.new_session:
                ap.error("--session and --new-session cannot be used together.")  # TODO

            # loading local and network paths for the recording or reading
            local_root = load_data_root_paths(Path(args.paths))  # network_root
            data_root = Path(local_root).resolve()

            # show = bool(args.show_plots)

            # # Hard rule: no CV => no plots (because no qc CSV / cv logs)
            # if args.skip_cv:
            #     args.no_plot = True
            #




            # -----------------------
            #   RECORD
            # -----------------------
            if args.record:

                # ================================
                # 1. session lyout
                # ================================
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

                # ================================
                # 2. skill selection + logging
                # ================================
                skill_id, created_new_skill = select_skill_context(
                    data_root=data_root,
                    session_id=session_id,
                    new_skill=bool(args.new_skill),
                    explicit_skill_id=args.skill_id,
                )

                skill_logging_path = (
                        session_layout.in_session_logging_dir
                        / f"{skill_id}_logging_file.json"
                )

                # New skills are described interactively once.
                # Missing logging files are also recreated interactively.
                if (
                        created_new_skill
                        or not skill_logging_path.exists()
                ):
                    create_skill_logging_file(
                        path=skill_logging_path,
                        session_id=session_id,
                        skill_id=skill_id,
                    )

                existing_skill_counts = (
                    get_skill_run_counts(
                        skill_logging_path
                    )
                )

                # Run numbering within the skill includes valid AND invalid runs.
                #
                # Therefore an invalid run ID is never reused later.
                run_index = (
                        existing_skill_counts.total
                        + 1
                )

                # ================================
                # 3. run layout
                # ================================
                run_id = create_run_id(session_id=session_id)
                run_layout = build_run_layout(
                    data_root=data_root,
                    session_id=session_id,
                    skill_id=skill_id,
                    run_id=run_id,
                )
                run_dir = run_layout.raw.run_dir

                # if run_dir.exists() and any(run_dir.iterdir()):
                #     raise FileExistsError(f"{run_dir} already exists and is not empty!")  # prevent accidental overwriting of existing run
                #
                # run_layout.create_directories()

                invalid_layout = (
                    build_invalid_run_layout(
                        session_layout=session_layout,
                        skill_id=skill_id,
                        run_id=run_id,

                        frames_filename=(
                            run_layout
                            .raw
                            .frames_csv
                            .name
                        ),

                        metadata_filename=(
                            run_layout
                            .metadata
                            .run_json
                            .name
                        ),
                    )
                )

                # Collision protection
                # Neither destination may already exist.

                if run_dir.exists():
                    raise FileExistsError(
                        "Valid run destination already exists: "
                        f"{run_dir}"
                    )

                if invalid_layout.run_dir.exists():
                    raise FileExistsError(
                        "Invalid run destination already exists: "
                        f"{invalid_layout.run_dir}"
                    )

                # ================================
                # 4. resolve acquisition config
                # ================================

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

                # ================================
                # 5. camera acquisition
                # ================================

                device = BaslerDevice(
                    basler_cfg
                )

                device.open()

                # Store requested and actually applied camera configuration
                # before closing the camera.
                requested_camera_config = (
                    device.requested_config()
                )

                applied_camera_config = (
                    device.applied_config()
                )

                recording_started_at = datetime.now(
                    ZoneInfo("Europe/Berlin")
                )

                try:
                    grabber = FrameGrabber(
                        device=device,
                        acq_cfg=acq_cfg,
                    )

                    print()
                    print("[ACQ] starting camera acquisition NOW")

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

                recording_ended_at = datetime.now(
                    ZoneInfo("Europe/Berlin")
                )

                buffer = (
                    acquired.buffer
                )

                stats = (
                    acquired.stats
                )

                print()
                print("[ACQ] camera acquisition finished")

                # =========================================================================
                # 6. Persist RAW before QC
                # =========================================================================

                session_dir = (
                    session_layout
                    .in_session_logging_dir
                    .parent
                )

                pre_validation_run_dir = (
                        session_dir
                        / ".pre_validation"
                        / skill_id
                        / run_id
                )

                pre_validation_raw_chunks_dir = (
                        pre_validation_run_dir
                        / "raw_chunks"
                )

                pre_validation_frames_csv = (
                        pre_validation_run_dir
                        / run_layout.raw.frames_csv.name
                )

                if pre_validation_run_dir.exists():
                    raise FileExistsError(
                        "Pre-validation run already exists: "
                        f"{pre_validation_run_dir}"
                    )

                ensure_directory(
                    pre_validation_raw_chunks_dir
                )

                write_raw_acquisition(
                    raw_chunks_dir=(
                        pre_validation_raw_chunks_dir
                    ),

                    frames_csv=(
                        pre_validation_frames_csv
                    ),

                    buffer=buffer,

                    chunk_size=(
                        acq_cfg.chunk_size
                    ),
                )

                # =========================================================================
                # 7. Verify written RAW
                # =========================================================================

                raw_integrity = verify_raw_chunks(
                    pre_validation_raw_chunks_dir
                )

                print()
                print("[RAW] stored and verified")

                print(
                    f"  chunks="
                    f"{raw_integrity['chunk_count']}"
                )

                print(
                    f"  frames="
                    f"{raw_integrity['frame_count']}"
                )

                # =========================================================================
                # 8. Rod start-state logging
                #
                # Executed for EVERY run, independently of the full in-session QC schedule.
                # =========================================================================

                try:

                    log_rod_start_state(
                        repo_root=repo_root,

                        raw_chunks_dir=(
                            pre_validation_raw_chunks_dir
                        ),

                        in_session_logging_dir=(
                            session_layout
                            .in_session_logging_dir
                        ),

                        skill_id=skill_id,

                        run_id=run_id,
                    )


                except Exception as exc:

                    # RAW is already safely stored.
                    # Missing start-state values must not destroy the acquisition.

                    print()
                    print(
                        "[ROD START STATE] ERROR"
                    )

                    print(
                        f"  {type(exc).__name__}: "
                        f"{exc}"
                    )

                # =========================================================================
                # 8. Automated in-session QC
                # =========================================================================

                qc_result = None

                if should_run_in_session_qc(
                        run_index
                ):

                    print()
                    print(
                        f"[QC] automatic QC "
                        f"for skill run {run_index}"
                    )

                    try:

                        qc_result = run_in_session_qc(
                            repo_root=repo_root,

                            raw_chunks_dir=(
                                pre_validation_raw_chunks_dir
                            ),

                            frames_csv=(
                                pre_validation_frames_csv
                            ),

                            output_dir=(
                                run_layout
                                .derived
                                .qc_dir
                            ),

                            in_session_logging_dir=(
                                session_layout
                                .in_session_logging_dir
                            ),

                            skill_id=
                            skill_id,

                            run_id=
                            run_id,

                            run_index=
                            run_index,

                            fps=float(
                                acq_cfg.fps
                            ),

                            device=
                            "cuda:0",

                            show_rod_plots=
                            True,
                        )


                    except Exception as exc:

                        # RAW is already safely stored.
                        # A failed QC must not destroy the acquisition.

                        print()
                        print(
                            "[QC] ERROR"
                        )

                        print(
                            f"  {type(exc).__name__}: "
                            f"{exc}"
                        )

                        qc_result = {
                            "performed":
                                True,

                            "status":
                                "error",

                            "error":
                                (
                                    f"{type(exc).__name__}: "
                                    f"{exc}"
                                ),
                        }


                else:

                    print()
                    print(
                        f"[QC] skipped for "
                        f"skill run {run_index}"
                    )

                # =========================================================================
                # 9. Manual validation
                # =========================================================================

                validation = ask_run_validation(
                    run_id=run_id,
                    qc_result=qc_result,
                )

                # =========================================================================
                # 10. Select final RAW location
                # =========================================================================

                if validation.valid:

                    target_run_dir = (
                        run_layout.raw.run_dir
                    )

                    target_raw_chunks_dir = (
                        run_layout
                        .raw
                        .raw_chunks_dir
                    )

                    target_frames_csv = (
                        run_layout
                        .raw
                        .frames_csv
                    )

                    target_metadata_json = (
                        run_layout
                        .metadata
                        .run_json
                    )


                else:

                    target_run_dir = (
                        invalid_layout.run_dir
                    )

                    target_raw_chunks_dir = (
                        invalid_layout.raw_chunks_dir
                    )

                    target_frames_csv = (
                        invalid_layout.frames_csv
                    )

                    target_metadata_json = (
                        invalid_layout.run_json
                    )

                # =========================================================================
                # 11. Move already written run to final location
                # =========================================================================

                if target_run_dir.exists():
                    raise FileExistsError(
                        "Final run destination "
                        "already exists: "
                        f"{target_run_dir}"
                    )

                ensure_directory(
                    target_run_dir.parent
                )

                shutil.move(
                    str(
                        pre_validation_run_dir
                    ),

                    str(
                        target_run_dir
                    ),
                )

                # =========================================================================
                # 12. Clean empty staging folders
                # =========================================================================

                pre_skill_dir = (
                        session_dir
                        / ".pre_validation"
                        / skill_id
                )

                pre_root_dir = (
                        session_dir
                        / ".pre_validation"
                )

                if (
                        pre_skill_dir.exists()
                        and not any(
                    pre_skill_dir.iterdir()
                )
                ):
                    pre_skill_dir.rmdir()

                if (
                        pre_root_dir.exists()
                        and not any(
                    pre_root_dir.iterdir()
                )
                ):
                    pre_root_dir.rmdir()




                # print(
                #     f"  frames_buffered="
                #     f"{stats.frames_buffered}"
                # )
                # print(
                #     f"  shape_hw="
                #     f"{stats.shape_hw}"
                # )
                #
                # # =========================================================================
                # # 6. Temporary in-session QC
                # # =========================================================================
                #
                # # The QC must operate on the in-memory acquisition BEFORE the
                # # final RAW storage location is selected.
                # #
                # # The QC output belongs temporarily to:
                # #
                # #   run_layout.derived.qc_dir
                # #
                # # If the run is valid:
                # #   -> temporary QC is deleted.
                # #
                # # If the run is invalid:
                # #   -> QC is moved into the invalid RAW run directory.
                # #
                # #
                # # -------------------------------------------------------------------------
                # # TODO: CONNECT NEW BUFFER-BASED IN-SESSION QC HERE
                # # -------------------------------------------------------------------------
                # #
                # # Example target structure:
                # #
                # # ensure_directory(
                # #     run_layout.derived.qc_dir
                # # )
                # #
                # # qc_result = run_in_session_qc(
                # #     buffer=buffer,
                # #     output_dir=run_layout.derived.qc_dir,
                # # )
                # #
                # # -------------------------------------------------------------------------
                #
                # # qc_result = None
                #
                # # =========================================================================
                # # 8. Manual run validation
                # #
                # # The QC result is displayed by ask_run_validation() if available.
                # # =========================================================================
                #
                # validation = ask_run_validation(
                #     run_id=run_id,
                #     qc_result=qc_result,
                # )
                #
                # # =========================================================================
                # # 9. Select final storage location
                # # =========================================================================
                #
                # if validation.valid:
                #
                #     # ---------------------------------------------------------------------
                #     # Valid run
                #     # ---------------------------------------------------------------------
                #
                #     target_run_dir = (
                #         run_layout.raw.run_dir
                #     )
                #
                #     target_raw_chunks_dir = (
                #         run_layout
                #         .raw
                #         .raw_chunks_dir
                #     )
                #
                #     target_frames_csv = (
                #         run_layout
                #         .raw
                #         .frames_csv
                #     )
                #
                #     target_metadata_json = (
                #         run_layout
                #         .metadata
                #         .run_json
                #     )
                #
                #
                # else:
                #
                #     # ---------------------------------------------------------------------
                #     # Invalid run
                #     # ---------------------------------------------------------------------
                #
                #     target_run_dir = (
                #         invalid_layout.run_dir
                #     )
                #
                #     target_raw_chunks_dir = (
                #         invalid_layout.raw_chunks_dir
                #     )
                #
                #     target_frames_csv = (
                #         invalid_layout.frames_csv
                #     )
                #
                #     target_metadata_json = (
                #         invalid_layout.run_json
                #     )
                #
                # # =========================================================================
                # # 10. Create ONLY the selected final RAW destination
                # # =========================================================================
                #
                # ensure_directory(
                #     target_run_dir
                # )
                #
                # ensure_directory(
                #     target_raw_chunks_dir
                # )
                #
                # # =========================================================================
                # # 11. Persist RAW acquisition
                # # =========================================================================
                #
                # write_raw_acquisition(
                #     raw_chunks_dir=(
                #         target_raw_chunks_dir
                #     ),
                #
                #     frames_csv=(
                #         target_frames_csv
                #     ),
                #
                #     buffer=buffer,
                #
                #     chunk_size=(
                #         acq_cfg.chunk_size
                #     ),
                # )

                # =========================================================================
                # 12. RAW metadata
                # =========================================================================

                write_raw_run_metadata(
                    output_path=(
                        target_metadata_json
                    ),

                    data_root=data_root,
                    repo_root=repo_root,

                    # ---------------------------------------------------------------------
                    # Dataset hierarchy
                    # ---------------------------------------------------------------------

                    dataset_id=(
                        DATASET_ID
                    ),

                    dataset_index=(
                        DATASET_INDEX
                    ),

                    session_id=session_id,
                    skill_id=skill_id,
                    run_id=run_id,

                    # Includes valid and invalid runs.
                    run_index=run_index,

                    # ---------------------------------------------------------------------
                    # Acquisition timestamps
                    # ---------------------------------------------------------------------

                    started_at=(
                        recording_started_at
                    ),

                    ended_at=(
                        recording_ended_at
                    ),

                    # ---------------------------------------------------------------------
                    # Configuration
                    # ---------------------------------------------------------------------

                    acquisition_config=(
                        acq_cfg
                    ),

                    requested_camera_config=(
                        requested_camera_config
                    ),

                    applied_camera_config=(
                        applied_camera_config
                    ),

                    # ---------------------------------------------------------------------
                    # Written RAW files
                    # ---------------------------------------------------------------------

                    raw_chunks_dir=(
                        target_raw_chunks_dir
                    ),

                    frames_csv=(
                        target_frames_csv
                    ),
                )

                # =========================================================================
                # 13. Finalize temporary in-session QC
                # =========================================================================

                finalize_in_session_qc(
                    valid=(
                        validation.valid
                    ),

                    qc_dir=(
                        run_layout
                        .derived
                        .qc_dir
                    ),

                    derived_run_dir=(
                        run_layout
                        .derived
                        .run_dir
                    ),

                    invalid_run_dir=(
                        None
                        if validation.valid
                        else target_run_dir
                    ),
                )

                # =========================================================================
                # 14. Update skill logging
                #
                # This happens only after RAW data and metadata were stored successfully.
                # =========================================================================

                skill_counts = (
                    append_run_result(
                        path=(
                            skill_logging_path
                        ),

                        run_id=run_id,

                        valid=(
                            validation.valid
                        ),

                        note=(
                            validation.note
                        ),

                        validated_at=(
                            validation.validated_at
                        ),

                        qc_summary=(
                            validation.qc_summary
                        ),
                    )
                )

                # =========================================================================
                # 15. Update session counter
                # =========================================================================

                counter = register_run_result(
                    data_root=data_root,
                    session_id=session_id,
                    skill_id=skill_id,

                    valid=(
                        validation.valid
                    ),

                    skill_run_count=(
                        skill_counts.total
                    ),

                    skill_valid_run_count=(
                        skill_counts.valid
                    ),

                    skill_invalid_run_count=(
                        skill_counts.invalid
                    ),
                )

                # =========================================================================
                # 16. Final acquisition summary
                # =========================================================================

                print()
                print("=" * 64)
                print("ACQUISITION COMPLETED")
                print("=" * 64)

                print(
                    f"Session:        "
                    f"{session_id}"
                )

                print(
                    f"Skill:          "
                    f"{skill_id}"
                )

                print(
                    f"Run:            "
                    f"{run_id}"
                )

                print(
                    f"Run index:      "
                    f"{run_index}"
                )

                print(
                    f"Valid:          "
                    f"{'yes' if validation.valid else 'no'}"
                )

                print(
                    f"Frames:         "
                    f"{stats.frames_buffered}"
                )

                print(
                    f"Stored at:      "
                    f"{target_run_dir}"
                )

                print()
                print("[SKILL RUNS]")

                print(
                    f"  total:        "
                    f"{skill_counts.total}"
                )

                print(
                    f"  valid:        "
                    f"{skill_counts.valid}"
                )

                print(
                    f"  invalid:      "
                    f"{skill_counts.invalid}"
                )

                print()
                print("[SESSION RUNS]")

                print(
                    f"  total:        "
                    f"{counter.total_run_count}"
                )

                print(
                    f"  valid:        "
                    f"{counter.total_valid_run_count}"
                )

                print(
                    f"  invalid:      "
                    f"{counter.total_invalid_run_count}"
                )

                print("=" * 64)
                print()

                # IMPORTANT:
                # Keep this as the final output line of the acquisition.
                print(
                    f"Valid Runs für diesen Skill: "
                    f"{skill_counts.valid}"
                )

                return 0









                #
                # # ================================
                # # 7. register successful run
                # # ================================
                # counter = bump_counter_on_new_run(data_root=data_root, session_id=session_id)
                #
                # print("[ACQ] completed")
                # print(f"  session_id={session_id}")
                # print(f"  skill_id={skill_id}")
                # print(f"  run_id={run_id}")
                # print(f"  frames_buffered={stats.frames_buffered}")
                # print(f"  shape_hw={stats.shape_hw}")
                # print(f"  total_run_count={counter.total_run_count}")
                # print(f"  active_skill_run_count={counter.active_skill_run_count}")
                # print(f"  total_skill_count={counter.total_skill_count}")
                #
                # if args.acquisition_debug:
                #     # checking with additional script
                #     return 0
                #
                # # ================================
                # # 7. raw metadata documentation
                # # ================================
                #
                # write_raw_run_metadata(
                #     output_path=(
                #         run_layout.metadata.run_json
                #     ),
                #
                #     data_root=data_root,
                #     repo_root=repo_root,
                #
                #     # Dataset hierarchy
                #     dataset_id="foosball_skill_dataset",
                #     dataset_index=1,
                #
                #     session_id=session_id,
                #     skill_id=skill_id,
                #     run_id=run_id,
                #
                #     # Run number within the active skill
                #     run_index=(
                #         counter.active_skill_run_count
                #     ),
                #
                #     # Actual recording timestamps
                #     started_at=recording_started_at,
                #     ended_at=recording_ended_at,
                #
                #     # Runtime configuration
                #     acquisition_config=acq_cfg,
                #
                #     requested_camera_config=(
                #         requested_camera_config
                #     ),
                #
                #     applied_camera_config=(
                #         applied_camera_config
                #     ),
                #
                #     # Actual RAW files
                #     raw_chunks_dir=(
                #         run_layout.raw.raw_chunks_dir
                #     ),
                #
                #     frames_csv=(
                #         run_layout.raw.frames_csv
                #     ),
                # )
                #
                #
                # return 0



                    #
                    # ensure_session_skeleton(data_root, session_id)  ### AUSKOMMENTIEREN, wird in select_skill_context genausoi nochmal aufgerufen
                    #
                    # # Select/possibly create active skill
                    # skill_id, created_new_skill = select_skill_context(
                    #     data_root=data_root,
                    #     session_id=session_id,
                    #     new_skill=bool(args.new_skill),
                    #     explicit_skill_id=args.skill_id,
                    # )
                    #
                    # # Counters: bump on new skill creation
                    # if created_new_skill:
                    #     bump_counter_on_new_skill(data_root, session_id)
                    #
                    # # GLOBAL Templates deployment, KOPIERT sich die templates aus der repo-root und legt sie unter /data/metadata/ ab!
                    # repo_root = find_repo_root(Path.cwd())
                    # deploy_global_metadata_templates(repo_root=repo_root, data_root=data_root)
                    #
                    # ### TODO: AUSKOMMENTIEREN...ich erstelle keine session-metadata mehr!
                    # deploy_session_metadata_template(
                    #     repo_root=repo_root,
                    #     session_meta_yaml=(data_root / "metadata" / session_id / "session_metadata.yaml"),
                    # )
                    #
                    # run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                    # layout = build_run_layout(
                    #     data_root=data_root,
                    #     session_id=session_id,
                    #     skill_id=skill_id,
                    #     run_id=run_id,
                    #     create=False,
                    # )   # layout = Klasse RunLayout
                    # run_dir = layout.raw.run_dir
                    #
                    # if run_dir.exists() and any(run_dir.iterdir()):
                    #     raise FileExistsError(f"Run directory already exists and is not empty: {run_dir}")
                    #
                    # # Create directories (raw/derived/metadata)
                    # layout.ensure_dirs()  # TODO: sicher, dass es "create" ist??
                    #
                    # # Always deploy templates (copy-if-missing)
                    # deploy_skill_metadata_template(repo_root=repo_root, skill_meta_yaml=layout.metadata.skill_yaml)
                    # deploy_run_metadata_template(repo_root=repo_root, run_meta_yaml=layout.metadata.run_yaml)
                    #
                    # # Bump run counter once per run (now indices are current for this run)
                    # bump_counter_on_new_run(data_root, session_id)
                    # counter = load_run_counter(data_root, session_id)


                    #
                    # #####----- Acquise mit Kamera -----#####
                    # # Acquisition config...Parameter aus args werden u.a. festgelegt.  # camera_config.py
                    # acq_cfg = AcquisitionConfig(
                    #     fps=float(args.fps),
                    #     duration_s=float(args.duration_s),
                    #     stop_on_enter=True,
                    #     run_id=run_id,
                    # )
                    # # kamera-parameter werden festgelegt (basler_config.py)  TODO: Hier dann Mono8 umändern!!
                    # basler_cfg = BaslerConfig(
                    #     serial_number=args.basler_serial,
                    #     fps=float(args.fps),
                    #     exposure_time_micros=3500.0,
                    #     pixel_format="BayerRG8",  # "Mono8",
                    #     width=1432,
                    #     height=900,
                    #     offset_x=24,
                    #     offset_y=96,
                    #     retrieve_timeout_ms=5000,
                    # )
                    #
                    # # Kamera wird aufgesetzt und gestartet
                    # dev = BaslerDevice(basler_cfg)
                    # dev.open()
                    # print(f"[ACQ] device opened={dev.is_open()}")
                    #
                    # # Frame-Grabbing passiert hier!!
                    # try:
                    #     grabber = FrameGrabber(dev, acq_cfg)
                    #     stats = grabber.run(
                    #         run_dir=run_dir,
                    #         device_cfg_dump=dev.to_dict(),
                    #         chunk_size=int(args.chunk_size),
                    #     )
                    # finally:
                    #     dev.close()


                    #     # ---- Always print IDs/counters/frame stats (independent of CV)
                    #     print("[IDs]")
                    #     print(f"  session_id={session_id}")
                    #     print(f"  skill_id={skill_id}")
                    #     print(f"  run_id={run_id}")
                    #
                    #     print("[COUNTER]")
                    #     print(f"  Runs INSGESAMT       = {counter.session_run_count}")
                    #     print(f"  Runs in diesem Skill = {counter.skill_run_count}")
                    #     print(f"  Skill index          = {counter.skill_count_total}")
                    #
                    #     print("[Frame-stats]")
                    #     print(f"  frames_buffered={stats.frames_buffered}")
                    #     print(f"  max_frames={stats.max_frames}")
                    #     print(f"  shape_hw={stats.shape_hw}")
                #


            #     # ---- Always write/complete run-metadata header (even if skip_cv)
            #     meta_dict = update_run_metadata_header(  # TODO: so anpassen, dass das irgendwie kompatibel ist mit meinem skill_logging_file.json!! dort soll es rein!!
            #         run_meta_path=layout.metadata.run_yaml,
            #         session_id=session_id,
            #         skill_id=skill_id,
            #         skill_index=counter.skill_count_total,
            #         run_id=run_id,
            #         run_index_session=counter.session_run_count,
            #         run_index_within_skill=counter.skill_run_count,
            #     )
            #     # ---- Write/complete skill-metadata header only once when a new skill was created
            #     if created_new_skill:  # TODO: abgleichen mit dem, was ich in skill_logging_file.json zur verfügung stelle
            #         update_skill_metadata_once(
            #             skill_meta_path=layout.metadata.skill_yaml,
            #             session_id=session_id,
            #             skill_id=skill_id,
            #             skill_index=counter.skill_count_total,
            #             skill_duration=args.duration_s,
            #         )
            #
            #
            #
            #
            #
            #     # -----------------------
            #     #   OFFLINE CV + PLOTTING
            #     # -----------------------
            #     if not args.skip_cv:
            #         qc_cfg = LiveQcConfig(
            #             artifacts_root=Path("artifacts"),
            #             registry_relpath=Path("registry/active_calibration_pointer.json"),
            #             sample_n_frames=1,
            #             sample_strategy="uniform",
            #             write_json=False,
            #             write_csv=not args.no_plot,
            #             out_basename="qc_results_for_plotting",
            #         )
            #         # TODO: auskommentiertes WEG!!! (wird nämlihc nur in live-cv gemacht und später nicht mehr....also unnötig)
            #         # cv_started_at = datetime.now(ZoneInfo("Europe/Berlin"))
            #         t0 = time.perf_counter()
            #
            #         qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
            #
            #         # cv_finished_at = datetime.now(ZoneInfo("Europe/Berlin"))
            #         cv_total_runtime_s = time.perf_counter() - t0
            #
            #         # n_frames = int(getattr(stats, "frames_buffered", 0))
            #         #
            #         # # Update posthoc_cv block in the SAME run metadata yaml
            #         #
            #         # meta_dict = _yaml_load(layout.metadata.run_yaml)  # reload to preserve any manual edits since header write # TODO: kp wo es liegt, aber nicht in raw_metadata.yaml
            #         # write_posthoc_cv_block(
            #         #     run_meta_path=layout.metadata.run_yaml,
            #         #     meta_dict=meta_dict,
            #         #     cv_total_runtime_s=cv_total_runtime_s,
            #         #     n_frames_processed=n_frames,
            #         #     started_at_iso=cv_started_at.isoformat(),
            #         #     finished_at_iso=cv_finished_at.isoformat(),
            #         # )
            #
            #         print("[CV]")
            #         print(f"  total_duration_s={cv_total_runtime_s:.3f}")
            #
            #     else:
            #         print("[CV] skipped (--skip-cv)")
            #
            #     if not args.no_plot:
            #         written = plot_qc_results_like_legacy(
            #             run_dir=Path(run_dir),
            #             config=LegacyPlotConfig(
            #                 csv_basename="qc_results_for_plotting",
            #                 show=show,
            #                 show_in_pycharm_sciview=show,
            #                 save_png=True,
            #                 save_pdf_multipage=True,
            #             ),
            #             rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
            #         )
            #         if args.open_pdf:
            #             for p in written:
            #                 if p.suffix.lower() == ".pdf":
            #                     open_file(p)
            #
            #     return 0
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            #
            # # -----------------------
            # #   PROCESS EXISTING
            # # -----------------------
            # if args.process_existing:
            #     run_dir = resolve_run_dir_from_user_path(Path(args.process_existing))
            #     print(f"[PROCESS] resolved run_dir={run_dir}")
            #
            #     if args.skip_cv:
            #         print("[CV] skipped (--skip-cv)")
            #         print("[PLOT] skipped (because --skip-cv implies --no-plot)")
            #         return 0
            #
            #     qc_cfg = LiveQcConfig(
            #         artifacts_root=Path("artifacts"),
            #         registry_relpath=Path("registry/active_calibration_pointer.json"),
            #         sample_n_frames=1,
            #         sample_strategy="uniform",
            #         write_json=False,
            #         write_csv=not args.no_plot,
            #         out_basename="qc_results_for_plotting",
            #     )
            #
            #     print("[CV] starting offline CV pass on ALL frames ...")
            #     # qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
            #     qc_output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
            #     qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg, output_dir=qc_output_dir)
            #
            #     print("[CV] done.")
            #
            #
            #     # TODO: ACHTUNG: output_dir fehlt hier noch!! habe ich "missachtet" Stand 26-04-05
            #     if not args.no_plot:
            #         written = plot_qc_results_like_legacy(
            #             run_dir=Path(run_dir),
            #             config=LegacyPlotConfig(
            #                 csv_basename="qc_results_for_plotting",
            #                 show=show,
            #                 show_in_pycharm_sciview=show,
            #                 save_png=True,
            #                 save_pdf_multipage=True,
            #             ),
            #             rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
            #         )
            #         if args.open_pdf:
            #             for p in written:
            #                 if p.suffix.lower() == ".pdf":
            #                     open_file(p)
            #     else:
            #         print("[PLOT] skipped (--no-plot)")
            #
            #     return 0
            #
            # # -----------------------
            # #   COMMIT
            # # -----------------------
            # if args.commit_raw_chunks:
            #     run_ref = args.commit_raw_chunks
            #
            #     p = Path(run_ref)
            #     if p.exists():
            #         local_run_dir = resolve_run_dir_from_user_path(p)
            #     else:
            #         data_root = Path(local_root)
            #         session_id = str(args.session)
            #         ensure_session_skeleton(data_root, session_id)
            #
            #         skill_id, _created = select_skill_context(
            #             data_root=data_root,
            #             session_id=session_id,
            #             new_skill=False,
            #             explicit_skill_id=args.skill_id,
            #         )
            #
            #         local_run_dir = build_run_layout(
            #             data_root=data_root,
            #             session_id=session_id,
            #             skill_id=skill_id,
            #             run_id=str(run_ref),
            #             create=False,
            #         ).raw.run_dir
            #
            #     dst = commit_run_with_png_conversion(
            #         local_run_dir=local_run_dir,
            #         network_root=network_root,
            #         png_compression=int(args.png_compression),
            #     )
            #     print(f"[COMMIT] src={local_run_dir} -> {dst}")
            #     return 0
            #
            # print("[ERROR] invalid mode")
            # return 2
    finally:
        script_end_dt = datetime.now()
        total_duration_s = time.perf_counter() - script_start_perf

        print(
            f"\nSkriptausführung beendet: "
            f"{script_end_dt.strftime('%Y-%m-%d %H:%M:%S')}"
        )

        print(
            f"Gesamtdauer der Skriptausführung: "
            f"{total_duration_s:.2f} s "
            f"({total_duration_s / 60.0:.2f} min)"
        )


if __name__ == "__main__":
    raise SystemExit(main())





# =======================================
# old code dump
# =======================================