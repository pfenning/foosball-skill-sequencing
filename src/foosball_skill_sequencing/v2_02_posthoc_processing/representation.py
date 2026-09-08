"""Create the DMP representation of one segmented skill trajectory."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.foosball_skill_sequencing.v2_02_posthoc_processing.modeling.DMPs.fit_dmp_single import (
    fit_single_dmp,
)

from src.foosball_skill_sequencing.v2_meta_templates.metadata_writers.processing_meta import (
    build_csv_file_entry,
    build_file_entry,
    write_processing_metadata,
)


BERLIN = ZoneInfo(
    "Europe/Berlin"
)


def _selected_rod(
    segmented_metadata: Path,
) -> str:

    metadata = json.loads(
        Path(
            segmented_metadata
        ).read_text(
            encoding="utf-8"
        )
    )

    rods = (
        metadata
        .get(
            "processing",
            {},
        )
        .get(
            "parameters",
            {},
        )
        .get(
            "selected_rods",
            [],
        )
    )

    if (
        not isinstance(
            rods,
            list,
        )
        or len(
            rods
        ) != 1
    ):
        raise ValueError(
            "The current DMP implementation expects "
            "exactly one relevant rod per skill. "
            f"Segmented metadata contains: {rods!r}"
        )

    return str(
        rods[
            0
        ]
    )


def build_representation(
    *,
    repo_root: Path,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    input_csv: Path,
    source_metadata: Path,
    output_dir: Path,
    output_metadata: Path,
    num_rbfs: int = 200,
    kernel: str = "gaussian",
    gain_scale: float = 10.0,
    tau_scale: float = 1.0,
    weight_scale: float = 1.0,
    make_plot: bool = True,
) -> Path:

    started_at = datetime.now(
        tz=BERLIN
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Remove only the files created by the currently used
    # single-parameter DMP fit.
    #
    # Future alternative parameter sets can be kept in
    # separate subdirectories inside this run directory.
    for filename in (
        "dmp_rollout.csv",
        "theta_translation_dmp.npz",
        "theta_rotation_dmp.npz",
        "metadata.yaml",
        "dmp_rollout.png",
        output_metadata.name,
    ):

        (
            output_dir
            / filename
        ).unlink(
            missing_ok=True
        )

    rod = _selected_rod(
        source_metadata
    )

    dmp_result = fit_single_dmp(
        input_csv=
            input_csv,

        output_dir=
            output_dir,

        skill=
            skill_id,

        bar_prefix=
            rod,

        num_rbfs=
            int(
                num_rbfs
            ),

        kernel=
            str(
                kernel
            ),

        gain_scale=
            float(
                gain_scale
            ),

        tau_scale=
            float(
                tau_scale
            ),

        weight_scale=
            float(
                weight_scale
            ),

        make_plot=
            bool(
                make_plot
            ),
    )

    generated = [
        path
        for path
        in sorted(
            output_dir.iterdir()
        )

        if (
            path.is_file()
            and path.resolve()
            != output_metadata.resolve()
        )
    ]

    if not generated:
        raise RuntimeError(
            "DMP fitting produced no files in: "
            f"{output_dir}"
        )

    file_entries = []

    rollout_csv = (
        output_dir
        / "dmp_rollout.csv"
    )

    if rollout_csv.is_file():

        rollout_df = pd.read_csv(
            rollout_csv
        )

        file_entries.append(
            build_csv_file_entry(
                csv_path=
                    rollout_csv,

                dataframe=
                    rollout_df,

                data_root=
                    data_root,

                name=
                    "dmp_rollout",

                role=
                    "representation_rollout",

                description=(
                    "DMP rollout and the time-aligned "
                    "segmented input trajectory used "
                    "for reconstruction assessment."
                ),
            )
        )

    descriptions = {
        "theta_translation_dmp.npz": (
            "dmp_parameters_translation",
            "Fitted DMP parameters for rod translation.",
        ),

        "theta_rotation_dmp.npz": (
            "dmp_parameters_rotation",
            "Fitted DMP parameters for rod rotation.",
        ),

        "metadata.yaml": (
            "dmp_fit_details",
            "Detailed metadata emitted by the existing DMP fitting core.",
        ),

        "dmp_rollout.png": (
            "diagnostic_plot",
            "Diagnostic comparison of segmented input and DMP rollout.",
        ),
    }

    for path in generated:

        if path == rollout_csv:
            continue

        (
            role,
            description,
        ) = descriptions.get(
            path.name,
            (
                "representation_output",
                "Output generated during DMP fitting.",
            ),
        )

        file_entries.append(
            build_file_entry(
                path=
                    path,

                data_root=
                    data_root,

                name=
                    path.stem,

                role=
                    role,

                description=
                    description,
            )
        )

    metrics = dmp_result.get(
        "metrics",
        {},
    )

    ended_at = datetime.now(
        tz=BERLIN
    )

    parameters = {
        "representation_type":
            "dynamic_movement_primitive",

        "selected_rod":
            rod,

        "dmp_parameters":
            dmp_result.get(
                "dmp_params",
                {},
            ),

        "timebase":
            dmp_result.get(
                "timebase",
                {},
            ),

        "unit_conversion_before_fit":
            dmp_result.get(
                "unit_conversion_before_fit",
                {},
            ),

        "simulation_coordinate_transform":
            dmp_result.get(
                "simulation_coordinate_transform",
                {},
            ),

        "rotation_offset":
            dmp_result.get(
                "rotation_offset",
                {},
            ),

        "implementation_note": (
            "The existing validated DMP fitting core is reused. "
            "The modeling module is intentionally outside the "
            "current posthoc refactor."
        ),
    }

    quality_metrics = []

    if "score_mean_nrmse" in metrics:

        quality_metrics.append(
            {
                "name":
                    "score_mean_nrmse",

                "value":
                    float(
                        metrics[
                            "score_mean_nrmse"
                        ]
                    ),

                "unit":
                    "1",

                "description":
                    "Mean normalized RMSE over translation and rotation rollout.",
            }
        )

    for name in (
        "translation",
        "rotation",
    ):

        if (
            isinstance(
                metrics.get(
                    name
                ),
                dict,
            )
            and "nrmse"
            in metrics[
                name
            ]
        ):

            quality_metrics.append(
                {
                    "name":
                        f"{name}_nrmse",

                    "value":
                        float(
                            metrics[
                                name
                            ][
                                "nrmse"
                            ]
                        ),

                    "unit":
                        "1",

                    "description":
                        f"Normalized RMSE of the {name} DMP rollout.",
                }
            )

    quality = {
        "status":
            "not_evaluated",

        "score":
            None,

        "metrics":
            quality_metrics,

        "exclusion_reason":
            None,

        "notes":
            None,
    }

    write_processing_metadata(
        processing_level=
            "representation",

        output_path=
            output_metadata,

        source_metadata_path=
            source_metadata,

        data_root=
            data_root,

        repo_root=
            repo_root,

        session_id=
            session_id,

        skill_id=
            skill_id,

        run_id=
            run_id,

        started_at=
            started_at,

        ended_at=
            ended_at,

        parameters=
            parameters,

        files=
            file_entries,

        integrity_files=
            generated,

        integrity_base_dir=
            output_dir,

        integrity_scope=
            "representation_processing_files",

        quality=
            quality,
    )

    return output_dir