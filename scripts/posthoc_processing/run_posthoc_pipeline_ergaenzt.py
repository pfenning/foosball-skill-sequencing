"""
Run the complete posthoc processing waterfall over stored demonstration runs.
The pipeline processes valid raw demonstration runs through the following levels:
    trajectory -> filtered -> segmented -> representation

Runs can be restricted by session, skill, and run identifier. Processing may also start at an intermediate level or stop after a selected level, provided that the required outputs of preceding stages already exist.

Invalid runs stored outside the regular demonstration hierarchy are intentionally excluded from automatic run discovery.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root.
#
# Process all valid runs in the dataset through the complete pipeline:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2
#
# Process all valid runs of one session:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25
#
# Process all valid runs of one skill within one session:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007
#
# Process one specific run:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46
#
# Stop after trajectory generation:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --cut-after trajectory
#
# Stop after filtering:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --cut-after filtered
#
# Continue an already processed run starting at segmentation:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --start-at segmented
#
# Execute only filtering:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --session session-02_2026-08-25 --skill skill_007 --run se-02_run_17-38-46 --start-at filtered --cut-after filtered
#
# Use CPU instead of the default CUDA device for trajectory detection:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --device cpu
#
# Use a different trimming configuration:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --trimming-config configs\_posthoc_processing\trimming.yaml
#
# Override filtering parameters:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --kalman-eta 10000 --kalman-var 0.01 --savgol-window-length 21 --savgol-polyorder 3
#
# Override DMP parameters:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --dmp-num-rbfs 200 --dmp-gain-scale 10 --dmp-tau-scale 1 --dmp-weight-scale 1 --dmp-kernel gaussian
#
# Disable generation of the DMP plot:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --no-dmp-plot
#
# Abort the complete batch immediately when one run fails:
#   python .\scripts\posthoc_processing\run_posthoc_pipeline.py D:\DATASET_Aufnahme_v2 --stop-on-error
#
# Notes:
# - --start-at and --cut-after are inclusive.
# - Starting at an intermediate processing level requires the preceding
#   processing artifacts to exist.
# - Segmentation requires manual trimming limits in the trimming configuration.
# - Representation is skipped if no segmented trajectory is available.
# - Only valid runs below demonstration/<session>/<skill>/<run> are discovered.
#
# =============================================================================

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

REPO_ROOT = (Path(__file__).resolve().parents[2])

SRC_ROOT = (REPO_ROOT / "src")

for path in (REPO_ROOT,SRC_ROOT,):
    if str(path) not in sys.path:
        sys.path.insert(0,str(path),)

from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.data_layout import (
    build_processing_level_paths,
    build_run_layout,
)

from src.foosball_skill_sequencing.posthoc_processing.calibration_resolver import (
    resolve_calibration_for_run,
)

from src.foosball_skill_sequencing.posthoc_processing.filtering import (
    FilterParams,
    filter_trajectory,
)

from src.foosball_skill_sequencing.posthoc_processing.representation import (
    build_representation,
)

from src.foosball_skill_sequencing.posthoc_processing.segmentation import (
    get_trim_range,
    load_trimming_config,
    segment_trajectory,
)

from src.foosball_skill_sequencing.posthoc_processing.trajectory import (
    build_trajectory,
)

from src.foosball_skill_sequencing.meta_templates.dictionary import (
    initialize_dictionary,
    update_dictionary_from_metadata,
)

from src.foosball_skill_sequencing.meta_templates.skill_catalog import (
    initialize_skill_catalog,
    update_skill_catalog_for_run,
)


PIPELINE_ORDER = (
    "trajectory",
    "filtered",
    "segmented",
    "representation",
)


@dataclass(frozen=True)
class RunRef:
    """Identify one valid demonstration run within the dataset hierarchy."""

    session_id: str
    skill_id: str
    run_id: str


def discover_runs(
    data_root: Path,
    *,
    session_filter: str | None = None,
    skill_filter: str | None = None,
    run_filter: str | None = None,
) -> list[RunRef]:
    """
    Discover valid raw demonstration runs matching optional hierarchy filters.

    A run is considered available when its raw metadata file, frame-mapping CSV, and raw-chunk directory are present. Invalid runs stored outside the
    regular demonstration hierarchy are intentionally not searched.

    :param data_root: Dataset root directory.
    :param session_filter: Optional exact session identifier.
    :param skill_filter: Optional exact skill identifier.
    :param run_filter: Optional exact run identifier.

    :returnlist[RunRef]: Matching valid demonstration runs.
    """
    demonstration_root = (Path(data_root) / "demonstration")

    if not demonstration_root.is_dir():
        raise FileNotFoundError("demonstration directory not found: {demonstration_root}")

    runs = []

    for session_dir in sorted(demonstration_root.glob("session-*")):
        if not session_dir.is_dir():
            continue
        if session_filter and session_dir.name != session_filter:
            continue
        for skill_dir in sorted(session_dir.glob("skill_*")):
            if not skill_dir.is_dir():
                continue
            if skill_filter and skill_dir.name != skill_filter:
                continue

            for run_dir in sorted(skill_dir.iterdir()):
                if not run_dir.is_dir():
                    continue
                if run_filter and run_dir.name != run_filter:
                    continue

                raw_meta = run_dir / f"{run_dir.name}_raw.meta.json"
                frames_csv = (run_dir / f"{run_dir.name}_frames.csv")
                raw_chunks = (run_dir / "raw_chunks")

                if raw_meta.is_file() and frames_csv.is_file() and raw_chunks.is_dir():
                    runs.append(RunRef(session_id=session_dir.name,
                                       skill_id=skill_dir.name,
                                       run_id=run_dir.name,
                        )
                    )
    return runs


def initialize_dataset_documentation(
    data_root: Path,
) -> None:
    """
    Initialize dataset-wide documentation before posthoc processing.

    Existing RAW and derived metadata are scanned so both documents reflect
    the complete dataset state already available at pipeline start.
    """

    dictionary_path = (
        initialize_dictionary(
            data_root
        )
    )

    skill_catalog_path = (
        initialize_skill_catalog(
            data_root
        )
    )

    print(
        "[META] dictionary: "
        f"{dictionary_path}"
    )

    print(
        "[META] skill catalog: "
        f"{skill_catalog_path}"
    )


def update_dataset_documentation(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    metadata_path: Path,
) -> None:
    """
    Update dataset-wide documentation after one successful processing stage.
    """

    update_dictionary_from_metadata(
        data_root=
            data_root,

        metadata_path=
            metadata_path,
    )

    update_skill_catalog_for_run(
        data_root=
            data_root,

        session_id=
            session_id,

        skill_id=
            skill_id,

        run_id=
            run_id,

        metadata_path=
            metadata_path,
    )



def selected_stages(
    start_at: str,
    cut_after: str | None,
) -> tuple[str, ...]:
    """
    Select the inclusive section of the processing waterfall to execute.

    :param start_at: First processing level to execute.
    :param cut_after: Optional final processing level. If omitted, processing continues through the representation level.

    :return tuple[str, ...]: Ordered processing levels between the requested boundaries.

    :raise ValueError: If the requested final stage precedes the requested start stage.
    """

    start_index = PIPELINE_ORDER.index(start_at)

    end_index = (PIPELINE_ORDER.index(cut_after) if cut_after is not None else len(PIPELINE_ORDER) - 1)

    if end_index < start_index:
        raise ValueError(f"--cut-after {cut_after} is before --start-at {start_at}.")

    return PIPELINE_ORDER[start_index:end_index + 1]


def build_arg_parser(
) -> argparse.ArgumentParser:
    """Create the command-line parser for posthoc batch processing."""

    parser = argparse.ArgumentParser(description="Posthoc waterfall: trajectory -> filtered -> segmented -> representation. RAW acquisition is assumed to be complete."
    )

    parser.add_argument("data_root",type=Path,)
    parser.add_argument("--session",type=str,default=None,)
    parser.add_argument("--skill",type=str,default=None,)
    parser.add_argument("--run",type=str,default=None,)
    parser.add_argument("--start-at", choices=PIPELINE_ORDER, default="trajectory", help="First processing level to execute. Default: trajectory.", )
    parser.add_argument("--cut-after", choices=PIPELINE_ORDER, default=None, help="Optional last processing level to execute.", )
    parser.add_argument("--trimming-config",type=Path,default=(REPO_ROOT / "configs" / "posthoc_processing" / "trimming.yaml"),)
    parser.add_argument("--device",type=str,default="cuda:0",)

    # Filtering parameters.
    parser.add_argument("--kalman-eta",type=float,default=10000.0,)
    parser.add_argument("--kalman-var",type=float,default=0.01,)
    parser.add_argument("--savgol-window-length",type=int,default=21,)
    parser.add_argument("--savgol-polyorder",type=int,default=3,)

    # Legacy global ball-position cutoff retained for reference.
    # parser.add_argument("--ball-x-cutoff-mm, type=float,default=617.0,)

    # DMP representation parameters.
    parser.add_argument("--dmp-num-rbfs",type=int,default=200,)
    parser.add_argument("--dmp-gain-scale",type=float,default=10.0,)
    parser.add_argument("--dmp-tau-scale",type=float,default=1.0,)
    parser.add_argument("--dmp-weight-scale",type=float,default=1.0,)
    parser.add_argument("--dmp-kernel",type=str,default="gaussian",)
    parser.add_argument("--no-dmp-plot",action="store_true",)
    parser.add_argument("--stop-on-error", action="store_true", help="Abort the complete batch at the first failed run.", )

    return parser


def main(
) -> int:
    """Execute the selected posthoc processing stages for all matching runs."""

    args = (build_arg_parser().parse_args())
    repo_root = (REPO_ROOT.resolve())
    data_root = (args.data_root.expanduser().resolve())

    # Initialize dataset-wide metadata documents before any posthoc stage runs.
    initialize_dataset_documentation(data_root)

    trimming_config_path = (args.trimming_config.expanduser().resolve())
    stages = selected_stages(args.start_at,args.cut_after,)
    trim_config = load_trimming_config(trimming_config_path)

    runs = discover_runs(data_root,
                         session_filter=args.session,
                         skill_filter=args.skill,
                         run_filter=args.run,
    )
    if not runs:
        print("No matching runs found.")
        return 0

    print(f"Found {len(runs)} run(s).")
    print("Stages: "+ " -> ".join(stages))

    failures = []

    for index, ref in enumerate(runs,start=1,):
        print("\n"+ "=" * 90)
        print(f"[{index}/{len(runs)}] {ref.session_id} / {ref.skill_id} / {ref.run_id}")
        print("=" * 90)

        # Resolve the persisted raw acquisition layout.
        raw_layout = build_run_layout(data_root,ref.session_id,ref.skill_id,ref.run_id)

        # Resolve output paths for all derived processing levels.
        trajectory = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"trajectory",)
        filtered = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"filtered",)
        segmented = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"segmented",)
        representation = build_processing_level_paths(data_root,ref.session_id,ref.skill_id,ref.run_id,"representation",)

        try:
            can_continue = True

            # Build the complete state trajectory from persisted raw frames.
            if "trajectory" in stages:
                trajectory.create_directories()
                calibration = resolve_calibration_for_run(repo_root=repo_root,
                                                          raw_metadata_path=raw_layout.metadata.run_json,
                )
                build_trajectory(repo_root=repo_root,
                                 data_root=data_root,
                                 session_id=ref.session_id,
                                 skill_id=ref.skill_id,
                                 run_id=ref.run_id,
                                 raw_chunks_dir=raw_layout.raw.raw_chunks_dir,
                                 frames_csv=raw_layout.raw.frames_csv,
                                 raw_metadata_path=raw_layout.metadata.run_json,
                                 output_csv=trajectory.data_file,
                                 output_metadata=trajectory.metadata_file,
                                 state_detection_dir=trajectory.state_detection_dir,
                                 calibration=calibration,
                                 device=args.device,
                )

                update_dataset_documentation(
                    data_root=
                    data_root,

                    session_id=
                    ref.session_id,

                    skill_id=
                    ref.skill_id,

                    run_id=
                    ref.run_id,

                    metadata_path=
                    trajectory.metadata_file,
                )

                print(f"[OK] trajectory: {trajectory.data_file}")

            # Filter trajectory states and derive kinematic quantities.
            if "filtered" in stages and can_continue:
                if not trajectory.data_file.is_file() or not trajectory.metadata_file.is_file():
                    raise FileNotFoundError(f"Trajectory input is incomplete for {ref.run_id}.")

                filtered.create_directories()

                filter_trajectory(repo_root=repo_root,
                                  data_root=data_root,
                                  session_id=ref.session_id,
                                  skill_id=ref.skill_id,
                                  run_id=ref.run_id,
                                  input_csv=trajectory.data_file,
                                  source_metadata=trajectory.metadata_file,
                                  output_csv=filtered.data_file,
                                  output_metadata=filtered.metadata_file,
                                  params=FilterParams(kalman_eta=args.kalman_eta,
                                                      kalman_var=args.kalman_var,
                                                      savgol_window_length=args.savgol_window_length,
                                                      savgol_polyorder=args.savgol_polyorder,

                            # Legacy global ball-position cutoff retained
                            # for reference.
                            # ball_x_cutoff_mm=
                            #     args.ball_x_cutoff_mm,
                        ),
                )

                update_dataset_documentation(
                    data_root=
                    data_root,

                    session_id=
                    ref.session_id,

                    skill_id=
                    ref.skill_id,

                    run_id=
                    ref.run_id,

                    metadata_path=
                    filtered.metadata_file,
                )

                print(f"[OK] filtered: {filtered.data_file}")

            # Segment the filtered trajectory using manually defined frame limits and retain only the skill-relevant rod states.
            if "segmented" in stages and can_continue:
                if not filtered.data_file.is_file() or not filtered.metadata_file.is_file():
                    raise FileNotFoundError(f"Filtered input is incomplete for {ref.run_id}."                    )

                trim_range = get_trim_range(trim_config,
                                            session_id=ref.session_id,
                                            skill_id=ref.skill_id,
                                            run_id=ref.run_id,
                )

                if trim_range is None:
                    print("[SKIP] segmented: no manual trimming limits available.")
                    can_continue = False
                else:
                    segmented.create_directories()
                    start_frame,end_frame, = trim_range

                    segment_trajectory(repo_root=repo_root,
                                       data_root=data_root,
                                       session_id=ref.session_id,
                                       skill_id=ref.skill_id,
                                       run_id=ref.run_id,
                                       input_csv=filtered.data_file,
                                       source_metadata=filtered.metadata_file,
                                       output_csv=segmented.data_file,
                                       output_metadata=segmented.metadata_file,
                                       skill_logging_path=raw_layout.metadata.skill_logging_json,
                                       trimming_config_path=trimming_config_path,
                                       start_frame=start_frame,
                                       end_frame=end_frame,
                    )

                    update_dataset_documentation(
                        data_root=
                        data_root,

                        session_id=
                        ref.session_id,

                        skill_id=
                        ref.skill_id,

                        run_id=
                        ref.run_id,

                        metadata_path=
                        segmented.metadata_file,
                    )

                    print(f"[OK] segmented: {segmented.data_file}")

            # Fit and store the DMP representation of the segmented trajectory.
            if "representation" in stages and can_continue:
                if not segmented.data_file.is_file() or not segmented.metadata_file.is_file():
                    print("[SKIP] representation: segmented input is not available.")
                else:
                    representation.create_directories()
                    build_representation(repo_root=repo_root,
                                         data_root=data_root,
                                         session_id=ref.session_id,
                                         skill_id=ref.skill_id,
                                         run_id=ref.run_id,
                                         input_csv=segmented.data_file,
                                         source_metadata=segmented.metadata_file,
                                         output_dir=representation.run_dir,
                                         output_metadata=representation.metadata_file,
                                         num_rbfs=args.dmp_num_rbfs,
                                         kernel=args.dmp_kernel,
                                         gain_scale=args.dmp_gain_scale,
                                         tau_scale=args.dmp_tau_scale,
                                         weight_scale=args.dmp_weight_scale,
                                         make_plot=not args.no_dmp_plot,
                    )

                    update_dataset_documentation(
                        data_root=
                        data_root,

                        session_id=
                        ref.session_id,

                        skill_id=
                        ref.skill_id,

                        run_id=
                        ref.run_id,

                        metadata_path=
                        representation.metadata_file,
                    )

                    print(f"[OK] representation: {representation.run_dir}"                    )

        except Exception as exc:
            failures.append(ref)

            print(f"[ERROR] {type(exc).__name__}: {exc}")

            if args.stop_on_error:
                raise

    if failures:
        print("\nFailed runs:")
        for ref in failures:
            print(f"  - {ref.session_id}/{ref.skill_id}/{ref.run_id}")
        return 1

    print("\nPosthoc pipeline completed successfully.")

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )