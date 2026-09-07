"""Run the posthoc processing waterfall over stored demonstration runs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys


REPO_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

SRC_ROOT = (
    REPO_ROOT
    / "src"
)

for path in (
    REPO_ROOT,
    SRC_ROOT,
):

    if str(
        path
    ) not in sys.path:

        sys.path.insert(
            0,
            str(
                path
            ),
        )


from src.foosball_skill_sequencing.v2_dataset_acquisition.directories_counter_setup.data_layout import (
    build_processing_level_paths,
    build_run_layout,
)

from src.foosball_skill_sequencing.v2_posthoc_processing.calibration_resolver import (
    resolve_calibration_for_run,
)

from src.foosball_skill_sequencing.v2_posthoc_processing.filtering import (
    FilterParams,
    filter_trajectory,
)

from src.foosball_skill_sequencing.v2_posthoc_processing.representation import (
    build_representation,
)

from src.foosball_skill_sequencing.v2_posthoc_processing.segmentation import (
    get_trim_range,
    load_trimming_config,
    segment_trajectory,
)

from src.foosball_skill_sequencing.v2_posthoc_processing.trajectory import (
    build_trajectory,
)


PIPELINE_ORDER = (
    "trajectory",
    "filtered",
    "segmented",
    "representation",
)


@dataclass(frozen=True)
class RunRef:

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
    Discover valid demonstration runs.

    invalid_skills is intentionally not searched.
    """

    demonstration_root = (
        Path(
            data_root
        )
        / "demonstration"
    )

    if not demonstration_root.is_dir():
        raise FileNotFoundError(
            "demonstration directory not found: "
            f"{demonstration_root}"
        )

    runs = []

    for session_dir in sorted(
        demonstration_root.glob(
            "session-*"
        )
    ):

        if not session_dir.is_dir():
            continue

        if (
            session_filter
            and session_dir.name
            != session_filter
        ):
            continue

        for skill_dir in sorted(
            session_dir.glob(
                "skill_*"
            )
        ):

            if not skill_dir.is_dir():
                continue

            if (
                skill_filter
                and skill_dir.name
                != skill_filter
            ):
                continue

            for run_dir in sorted(
                skill_dir.iterdir()
            ):

                if not run_dir.is_dir():
                    continue

                if (
                    run_filter
                    and run_dir.name
                    != run_filter
                ):
                    continue

                raw_meta = (
                    run_dir
                    / f"{run_dir.name}_raw.meta.json"
                )

                frames_csv = (
                    run_dir
                    / f"{run_dir.name}_frames.csv"
                )

                raw_chunks = (
                    run_dir
                    / "raw_chunks"
                )

                if (
                    raw_meta.is_file()
                    and frames_csv.is_file()
                    and raw_chunks.is_dir()
                ):

                    runs.append(
                        RunRef(
                            session_id=
                                session_dir.name,

                            skill_id=
                                skill_dir.name,

                            run_id=
                                run_dir.name,
                        )
                    )

    return runs


def selected_stages(
    start_at: str,
    cut_after: str | None,
) -> tuple[str, ...]:
    """
    Return the inclusive waterfall section requested
    through --start-at and --cut-after.
    """

    start_index = PIPELINE_ORDER.index(
        start_at
    )

    end_index = (
        PIPELINE_ORDER.index(
            cut_after
        )
        if cut_after is not None
        else len(
            PIPELINE_ORDER
        ) - 1
    )

    if end_index < start_index:
        raise ValueError(
            f"--cut-after {cut_after} is before "
            f"--start-at {start_at}."
        )

    return PIPELINE_ORDER[
        start_index:
        end_index + 1
    ]


def build_arg_parser(
) -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Posthoc waterfall: "
            "trajectory -> filtered -> segmented -> representation. "
            "RAW acquisition is assumed to be complete."
        )
    )

    parser.add_argument(
        "data_root",
        type=Path,
    )

    parser.add_argument(
        "--session",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--skill",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--run",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--start-at",
        choices=PIPELINE_ORDER,
        default="trajectory",
        help=(
            "First processing level to execute. "
            "Default: trajectory."
        ),
    )

    parser.add_argument(
        "--cut-after",
        choices=PIPELINE_ORDER,
        default=None,
        help=(
            "Optional last processing level to execute."
        ),
    )

    parser.add_argument(
        "--trimming-config",
        type=Path,
        default=(
            REPO_ROOT
            / "configs"
            / "posthoc_processing"
            / "trimming.yaml"
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
    )

    # Filtering
    parser.add_argument(
        "--kalman-eta",
        type=float,
        default=10000.0,
    )

    parser.add_argument(
        "--kalman-var",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--savgol-window-length",
        type=int,
        default=21,
    )

    parser.add_argument(
        "--savgol-polyorder",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--ball-x-cutoff-mm",
        type=float,
        default=617.0,
    )

    # DMP
    parser.add_argument(
        "--dmp-num-rbfs",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--dmp-gain-scale",
        type=float,
        default=10.0,
    )

    parser.add_argument(
        "--dmp-tau-scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--dmp-weight-scale",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--dmp-kernel",
        type=str,
        default="gaussian",
    )

    parser.add_argument(
        "--no-dmp-plot",
        action="store_true",
    )

    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help=(
            "Abort the complete batch at "
            "the first failed run."
        ),
    )

    return parser


def main(
) -> int:

    args = (
        build_arg_parser()
        .parse_args()
    )

    repo_root = (
        REPO_ROOT
        .resolve()
    )

    data_root = (
        args.data_root
        .expanduser()
        .resolve()
    )

    trimming_config_path = (
        args.trimming_config
        .expanduser()
        .resolve()
    )

    stages = selected_stages(
        args.start_at,
        args.cut_after,
    )

    trim_config = load_trimming_config(
        trimming_config_path
    )

    runs = discover_runs(
        data_root,

        session_filter=
            args.session,

        skill_filter=
            args.skill,

        run_filter=
            args.run,
    )

    if not runs:
        print(
            "No matching runs found."
        )

        return 0

    print(
        f"Found {len(runs)} run(s)."
    )

    print(
        "Stages: "
        + " -> ".join(
            stages
        )
    )

    failures = []

    for index, ref in enumerate(
        runs,
        start=1,
    ):

        print(
            "\n"
            + "=" * 90
        )

        print(
            f"[{index}/{len(runs)}] "
            f"{ref.session_id} / "
            f"{ref.skill_id} / "
            f"{ref.run_id}"
        )

        print(
            "=" * 90
        )

        # ---------------------------------------------------------------------
        # RAW layout
        # ---------------------------------------------------------------------

        raw_layout = build_run_layout(
            data_root,
            ref.session_id,
            ref.skill_id,
            ref.run_id,
        )

        # ---------------------------------------------------------------------
        # Derived layouts
        # ---------------------------------------------------------------------

        trajectory = build_processing_level_paths(
            data_root,
            ref.session_id,
            ref.skill_id,
            ref.run_id,
            "trajectory",
        )

        filtered = build_processing_level_paths(
            data_root,
            ref.session_id,
            ref.skill_id,
            ref.run_id,
            "filtered",
        )

        segmented = build_processing_level_paths(
            data_root,
            ref.session_id,
            ref.skill_id,
            ref.run_id,
            "segmented",
        )

        representation = build_processing_level_paths(
            data_root,
            ref.session_id,
            ref.skill_id,
            ref.run_id,
            "representation",
        )

        try:

            can_continue = True

            # =================================================================
            # 1. TRAJECTORY
            # =================================================================

            if "trajectory" in stages:

                trajectory.create_directories()

                calibration = resolve_calibration_for_run(
                    repo_root=
                        repo_root,

                    raw_metadata_path=
                        raw_layout.metadata.run_json,
                )

                build_trajectory(
                    repo_root=
                        repo_root,

                    data_root=
                        data_root,

                    session_id=
                        ref.session_id,

                    skill_id=
                        ref.skill_id,

                    run_id=
                        ref.run_id,

                    raw_chunks_dir=
                        raw_layout.raw.raw_chunks_dir,

                    frames_csv=
                        raw_layout.raw.frames_csv,

                    raw_metadata_path=
                        raw_layout.metadata.run_json,

                    output_csv=
                        trajectory.data_file,

                    output_metadata=
                        trajectory.metadata_file,

                    state_detection_dir=
                        trajectory.state_detection_dir,

                    calibration=
                        calibration,

                    device=
                        args.device,
                )

                print(
                    "[OK] trajectory: "
                    f"{trajectory.data_file}"
                )

            # =================================================================
            # 2. FILTERED
            # =================================================================

            if (
                "filtered" in stages
                and can_continue
            ):

                if (
                    not trajectory.data_file.is_file()
                    or not trajectory.metadata_file.is_file()
                ):
                    raise FileNotFoundError(
                        "Trajectory input is incomplete "
                        f"for {ref.run_id}."
                    )

                filtered.create_directories()

                filter_trajectory(
                    repo_root=
                        repo_root,

                    data_root=
                        data_root,

                    session_id=
                        ref.session_id,

                    skill_id=
                        ref.skill_id,

                    run_id=
                        ref.run_id,

                    input_csv=
                        trajectory.data_file,

                    source_metadata=
                        trajectory.metadata_file,

                    output_csv=
                        filtered.data_file,

                    output_metadata=
                        filtered.metadata_file,

                    params=
                        FilterParams(
                            kalman_eta=
                                args.kalman_eta,

                            kalman_var=
                                args.kalman_var,

                            savgol_window_length=
                                args.savgol_window_length,

                            savgol_polyorder=
                                args.savgol_polyorder,

                            ball_x_cutoff_mm=
                                args.ball_x_cutoff_mm,
                        ),
                )

                print(
                    "[OK] filtered: "
                    f"{filtered.data_file}"
                )

            # =================================================================
            # 3. SEGMENTED
            # =================================================================

            if (
                "segmented" in stages
                and can_continue
            ):

                if (
                    not filtered.data_file.is_file()
                    or not filtered.metadata_file.is_file()
                ):
                    raise FileNotFoundError(
                        "Filtered input is incomplete "
                        f"for {ref.run_id}."
                    )

                trim_range = get_trim_range(
                    trim_config,

                    session_id=
                        ref.session_id,

                    skill_id=
                        ref.skill_id,

                    run_id=
                        ref.run_id,
                )

                if trim_range is None:

                    print(
                        "[SKIP] segmented: "
                        "no manual trimming limits available."
                    )

                    can_continue = False

                else:

                    segmented.create_directories()

                    (
                        start_frame,
                        end_frame,
                    ) = trim_range

                    segment_trajectory(
                        repo_root=
                            repo_root,

                        data_root=
                            data_root,

                        session_id=
                            ref.session_id,

                        skill_id=
                            ref.skill_id,

                        run_id=
                            ref.run_id,

                        input_csv=
                            filtered.data_file,

                        source_metadata=
                            filtered.metadata_file,

                        output_csv=
                            segmented.data_file,

                        output_metadata=
                            segmented.metadata_file,

                        skill_logging_path=
                            raw_layout.metadata.skill_logging_json,

                        trimming_config_path=
                            trimming_config_path,

                        start_frame=
                            start_frame,

                        end_frame=
                            end_frame,
                    )

                    print(
                        "[OK] segmented: "
                        f"{segmented.data_file}"
                    )

            # =================================================================
            # 4. REPRESENTATION
            # =================================================================

            if (
                "representation" in stages
                and can_continue
            ):

                if (
                    not segmented.data_file.is_file()
                    or not segmented.metadata_file.is_file()
                ):

                    print(
                        "[SKIP] representation: "
                        "segmented input is not available."
                    )

                else:

                    representation.create_directories()

                    build_representation(
                        repo_root=
                            repo_root,

                        data_root=
                            data_root,

                        session_id=
                            ref.session_id,

                        skill_id=
                            ref.skill_id,

                        run_id=
                            ref.run_id,

                        input_csv=
                            segmented.data_file,

                        source_metadata=
                            segmented.metadata_file,

                        output_dir=
                            representation.run_dir,

                        output_metadata=
                            representation.metadata_file,

                        num_rbfs=
                            args.dmp_num_rbfs,

                        kernel=
                            args.dmp_kernel,

                        gain_scale=
                            args.dmp_gain_scale,

                        tau_scale=
                            args.dmp_tau_scale,

                        weight_scale=
                            args.dmp_weight_scale,

                        make_plot=
                            not args.no_dmp_plot,
                    )

                    print(
                        "[OK] representation: "
                        f"{representation.run_dir}"
                    )

        except Exception as exc:

            failures.append(
                ref
            )

            print(
                "[ERROR] "
                f"{type(exc).__name__}: "
                f"{exc}"
            )

            if args.stop_on_error:
                raise

    if failures:

        print(
            "\nFailed runs:"
        )

        for ref in failures:
            print(
                "  - "
                f"{ref.session_id}/"
                f"{ref.skill_id}/"
                f"{ref.run_id}"
            )

        return 1

    print(
        "\nPosthoc pipeline completed successfully."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )