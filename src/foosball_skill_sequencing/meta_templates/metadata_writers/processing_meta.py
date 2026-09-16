"""Create metadata for posthoc processing levels."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Iterable

import pandas as pd

from ..metadata_utils import (
    atomic_write_json,
    build_integrity_block,
    derive_hierarchy_id,
    get_git_commit,
    relative_posix,
)


ROD_PATTERN = re.compile(
    r"^bar_(1|2|3|5)_b_(.+)$"
)

ROD_PLACEHOLDER = "<rod>"
ROD_VALUES = (1, 2, 3, 5)


PROCESSING_SUFFIXES = {
    "unfiltered": (
        "Input value before filtering.",
        None,
    ),
    "kf": (
        "Kalman-filter estimate.",
        None,
    ),
    "filtered": (
        "Smoothed output after the filtering pipeline.",
        None,
    ),
    "vel": (
        "First temporal derivative of the filtered signal.",
        "velocity",
    ),
    "acc": (
        "Second temporal derivative of the filtered signal.",
        "acceleration",
    ),
}


BASE_FIELD_SEMANTICS = {
    "frame_idx": {
        "datatype": "integer",
        "unit": "frame",
        "description": (
            "Zero-based frame index within the run."
        ),
    },
    "chunk_id": {
        "datatype": "integer",
        "unit": "chunk",
        "description": (
            "Zero-based identifier of the RAW chunk containing the frame."
        ),
    },
    "index_in_chunk": {
        "datatype": "integer",
        "unit": "frame",
        "description": (
            "Zero-based frame index within the referenced RAW chunk."
        ),
    },

    # Camera timing
    "ts_cam_ns": {
        "datatype": "integer",
        "unit": "ns",
        "description": (
            "Camera hardware timestamp of the acquired frame."
        ),
    },
    "delta_cam_ns": {
        "datatype": "number",
        "unit": "ns",
        "description": (
            "Time difference between consecutive camera hardware timestamps."
        ),
    },
    "ts_host_receive_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately after frame retrieval."
        ),
    },
    "delta_host_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Time difference between consecutive host-side frame reception timestamps."
        ),
    },
    "ts_host_grab_start_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately before blocking frame retrieval."
        ),
    },
    "ts_host_grab_end_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately after blocking frame retrieval."
        ),
    },
    "grab_block_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host-side duration of the blocking frame-retrieval operation."
        ),
    },
    "ts_host_process_start_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately before frame processing."
        ),
    },
    "ts_host_process_end_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately after frame processing."
        ),
    },
    "process_block_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host-side duration of frame processing."
        ),
    },
    "host_proc_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host-side processing duration associated with the acquired frame."
        ),
    },

    # Ball detection
    "ball_x_px": {
        "datatype": "float",
        "unit": "px",
        "description": (
            "Horizontal center coordinate of the selected ball detection."
        ),
    },
    "ball_y_px": {
        "datatype": "float",
        "unit": "px",
        "description": (
            "Vertical center coordinate of the selected ball detection."
        ),
    },
    "ball_width_px": {
        "datatype": "float",
        "unit": "px",
        "description": (
            "Width of the bounding box of the selected ball detection."
        ),
    },
    "ball_height_px": {
        "datatype": "float",
        "unit": "px",
        "description": (
            "Height of the bounding box of the selected ball detection."
        ),
    },
    "ball_confidence": {
        "datatype": "float",
        "unit": "1",
        "description": (
            "Confidence score of the selected ball detection."
        ),
    },
    "ball_x_mm": {
        "datatype": "float",
        "unit": "mm",
        "description": (
            "Horizontal ball-center position in the physical table/world coordinate system."
        ),
    },
    "ball_y_mm": {
        "datatype": "float",
        "unit": "mm",
        "description": (
            "Vertical ball-center position in the physical table/world coordinate system."
        ),
    },

    # Rod detection and calibration
    "bar_<rod>_b_y_trans_px": {
        "datatype": "float",
        "unit": "px",
        "description": (
            "Detected translational rod position in image coordinates."
        ),
    },
    "bar_<rod>_b_y_trans_mm": {
        "datatype": "float",
        "unit": "mm",
        "description": (
            "Calibrated translational rod position in physical coordinates."
        ),
    },
    "bar_<rod>_b_angle_combined_deg": {
        "datatype": "float",
        "unit": "deg",
        "description": (
            "Calibrated wrapped rod rotation angle."
        ),
    },
    "bar_<rod>_b_angle_combined_unwrapped_deg": {
        "datatype": "float",
        "unit": "deg",
        "description": (
            "Calibrated and temporally unwrapped rod rotation angle."
        ),
    },
}

REPRESENTATION_FIELD_SEMANTICS = {
    "t_s": {
        "datatype": "float",
        "unit": "s",
        "description": (
            "Relative time coordinate of the DMP input and rollout trajectory."
        ),
    },

    "input_translation_m": {
        "datatype": "float",
        "unit": "m",
        "description": (
            "Translational rod position of the demonstrated trajectory used "
            "as input for DMP fitting."
        ),
    },

    "input_translation_velocity_m_s": {
        "datatype": "float",
        "unit": "m/s",
        "description": (
            "Translational rod velocity of the demonstrated trajectory used "
            "as input for DMP fitting."
        ),
    },

    "input_translation_acceleration_m_s2": {
        "datatype": "float",
        "unit": "m/s^2",
        "description": (
            "Translational rod acceleration of the demonstrated trajectory "
            "used as input for DMP fitting."
        ),
    },

    "input_rotation_rad": {
        "datatype": "float",
        "unit": "rad",
        "description": (
            "Rod rotation angle of the demonstrated trajectory used as input "
            "for DMP fitting."
        ),
    },

    "input_rotation_velocity_rad_s": {
        "datatype": "float",
        "unit": "rad/s",
        "description": (
            "Rod angular velocity of the demonstrated trajectory used as "
            "input for DMP fitting."
        ),
    },

    "input_rotation_acceleration_rad_s2": {
        "datatype": "float",
        "unit": "rad/s^2",
        "description": (
            "Rod angular acceleration of the demonstrated trajectory used "
            "as input for DMP fitting."
        ),
    },

    "rollout_translation_m": {
        "datatype": "float",
        "unit": "m",
        "description": (
            "Translational rod position reconstructed by the fitted DMP."
        ),
    },

    "rollout_translation_velocity_m_s": {
        "datatype": "float",
        "unit": "m/s",
        "description": (
            "Translational rod velocity reconstructed by the fitted DMP."
        ),
    },

    "rollout_rotation_rad": {
        "datatype": "float",
        "unit": "rad",
        "description": (
            "Rod rotation angle reconstructed by the fitted DMP."
        ),
    },

    "rollout_rotation_velocity_rad_s": {
        "datatype": "float",
        "unit": "rad/s",
        "description": (
            "Rod angular velocity reconstructed by the fitted DMP."
        ),
    },

    "abs_error_translation_m": {
        "datatype": "float",
        "unit": "m",
        "description": (
            "Absolute pointwise deviation between demonstrated and "
            "DMP-reconstructed translational rod position."
        ),
    },

    "abs_error_rotation_rad": {
        "datatype": "float",
        "unit": "rad",
        "description": (
            "Absolute pointwise deviation between demonstrated and "
            "DMP-reconstructed rod rotation angle."
        ),
    },
}


def generalize_field_name(
    name: str,
) -> str:
    """
    Replace a concrete black-side rod index by the
    semantic <rod> placeholder.
    """

    match = ROD_PATTERN.match(
        str(name)
    )

    if match is None:
        return str(name)

    suffix = match.group(
        2
    )

    return (
        f"bar_{ROD_PLACEHOLDER}_b_{suffix}"
    )


def _split_processing_suffix(
    name: str,
) -> tuple[str, str | None]:
    """Separate a known processing suffix from a field name."""

    for suffix in PROCESSING_SUFFIXES:

        marker = (
            f"_{suffix}"
        )

        if name.endswith(
            marker
        ):
            return (
                name[
                    :-len(marker)
                ],
                suffix,
            )

    return (
        name,
        None,
    )


def _datatype_from_series(
    series: pd.Series,
) -> str:
    """Convert a pandas dtype into a compact metadata datatype."""

    if pd.api.types.is_bool_dtype(
        series
    ):
        return "boolean"

    if pd.api.types.is_integer_dtype(
        series
    ):
        return "integer"

    if pd.api.types.is_numeric_dtype(
        series
    ):
        return "float"

    return "string"


def _derivative_unit(
    base_unit: str | None,
    derivative: str | None,
) -> str | None:
    """Derive the physical unit for velocity or acceleration."""

    if base_unit is None:
        return None

    if derivative == "velocity":
        return f"{base_unit}/s"

    if derivative == "acceleration":
        return f"{base_unit}/s^2"

    return base_unit


def _rod_scope_description(
    name: str,
) -> str:
    """Describe the allowed values of the rod placeholder."""

    if (
        f"bar_{ROD_PLACEHOLDER}_b_"
        not in name
    ):
        return ""

    values = ", ".join(
        str(value)
        for value
        in ROD_VALUES
    )

    return (
        f" <rod> can be one of {{{values}}}."
    )


def build_semantic_field(
    *,
    column_name: str,
    series: pd.Series,
) -> dict[str, Any]:
    """
    Build one compact semantic field description.

    Concrete rod identifiers are generalized while the
    actual CSV schema remains unchanged elsewhere.
    """

    generalized_name = (
        generalize_field_name(
            column_name
        )
    )

    base_name, processing_suffix = (
        _split_processing_suffix(
            generalized_name
        )
    )

    # semantics = (
    #     BASE_FIELD_SEMANTICS.get(
    #         base_name
    #     )
    # )
    semantics = (
        BASE_FIELD_SEMANTICS.get(
            base_name
        )
    )

    if semantics is None:
        semantics = (
            REPRESENTATION_FIELD_SEMANTICS.get(
                base_name
            )
        )

    # if semantics is None:
    #
    #     datatype = (
    #         _datatype_from_series(
    #             series
    #         )
    #     )
    #
    #     unit = None
    #
    #     description = (
    #         f"Recorded dataset variable '{base_name}'."
    #     )

    if semantics is None:

        raise KeyError(
            "Missing semantic field definition for "
            f"column '{column_name}' "
            f"(generalized as '{generalized_name}')."
        )

    # else:
    #
    #     datatype = semantics[
    #         "datatype"
    #     ]
    #
    #     unit = semantics[
    #         "unit"
    #     ]
    #
    #     description = semantics[
    #         "description"
    #     ]
    datatype = semantics[
        "datatype"
    ]

    unit = semantics[
        "unit"
    ]

    description = semantics[
        "description"
    ]

    if processing_suffix is not None:

        suffix_description, derivative = (
            PROCESSING_SUFFIXES[
                processing_suffix
            ]
        )

        unit = _derivative_unit(
            unit,
            derivative,
        )

        description = (
            f"{description} "
            f"{suffix_description}"
        )

    description += (
        _rod_scope_description(
            generalized_name
        )
    )

    field = {
        "name":
            generalized_name,

        "datatype":
            datatype,

        "unit":
            unit,

        "description":
            description.strip(),
    }

    return field


def build_semantic_fields(
    dataframe: pd.DataFrame,
) -> list[dict[str, Any]]:
    """
    Build deduplicated semantic field definitions for a CSV.

    Multiple concrete rod columns therefore produce only one
    field definition for the corresponding <rod> pattern.
    """

    fields_by_name: dict[
        str,
        dict[str, Any],
    ] = {}

    for column in dataframe.columns:

        field = build_semantic_field(
            column_name=str(
                column
            ),
            series=dataframe[
                column
            ],
        )

        name = field[
            "name"
        ]

        if name not in fields_by_name:
            fields_by_name[
                name
            ] = field

    return list(
        fields_by_name.values()
    )


def build_file_entry(
    *,
    path: Path,
    data_root: Path,
    name: str,
    role: str,
    description: str,
    file_format: str,
) -> dict[str, Any]:
    """
    Build metadata for one non-tabular processing artifact.

    This helper is used for representation artifacts such as
    DMP parameter files and diagnostic plots.
    """

    path = Path(
        path
    )

    return {
        "name":
            str(
                name
            ),

        "path":
            relative_posix(
                path,
                data_root,
            ),

        "file_format":
            str(
                file_format
            ),

        "role":
            str(
                role
            ),

        "description":
            str(
                description
            ),
    }


def build_csv_file_entry(
    *,
    csv_path: Path,
    dataframe: pd.DataFrame,
    data_root: Path,
    name: str,
    role: str,
    description: str,
) -> dict[str, Any]:
    """
    Build metadata for one CSV data object.

    Exact physical columns are stored separately from the
    generalized semantic field definitions.
    """

    csv_path = Path(
        csv_path
    )

    return {
        "name":
            str(
                name
            ),

        "path":
            relative_posix(
                csv_path,
                data_root,
            ),

        "file_format":
            "csv",

        "role":
            str(
                role
            ),

        "description":
            str(
                description
            ),

        "csv_dialect": {
            "delimiter":
                ",",

            "encoding":
                "utf-8",

            "header":
                True,

            "decimal_separator":
                ".",
        },

        "shape": {
            "rows":
                int(
                    len(
                        dataframe
                    )
                ),

            "columns":
                int(
                    len(
                        dataframe.columns
                    )
                ),
        },

        # Exact physical CSV schema.
        "columns": [
            str(
                column
            )
            for column
            in dataframe.columns
        ],

        # Compact semantic schema used by dictionary.yaml.
        "fields":
            build_semantic_fields(
                dataframe
            ),
    }


def _load_json(
    path: Path,
) -> dict[str, Any]:
    """Load one JSON metadata document."""

    path = Path(
        path
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {path}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Metadata must contain a JSON object: {path}"
        )

    return data


def _source_data_path(
    source_metadata: dict[str, Any],
) -> str | None:
    """Return the primary data path referenced by source metadata."""

    files = source_metadata.get(
        "files",
        [],
    )

    if not isinstance(
        files,
        list,
    ):
        return None

    # Prefer tabular data when available.
    for file_entry in files:

        if (
            isinstance(
                file_entry,
                dict,
            )
            and file_entry.get(
                "file_format"
            ) == "csv"
            and file_entry.get(
                "path"
            )
        ):
            return str(
                file_entry[
                    "path"
                ]
            )

    for file_entry in files:

        if (
            isinstance(
                file_entry,
                dict,
            )
            and file_entry.get(
                "path"
            )
        ):
            return str(
                file_entry[
                    "path"
                ]
            )

    return None


def _activity_type(
    processing_level: str,
) -> str:
    """Map a processing level to its processing activity."""

    mapping = {
        "trajectory":
            "state_reconstruction",

        "filtered":
            "signal_filtering",

        "segmented":
            "trajectory_segmentation",

        "representation":
            "movement_representation",
    }

    return mapping.get(
        processing_level,
        "posthoc_processing",
    )


def write_processing_metadata(
    *,
    processing_level: str,
    output_path: Path,
    source_metadata_path: Path,
    data_root: Path,
    repo_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    started_at: datetime,
    ended_at: datetime,
    parameters: dict[str, Any],
    files: list[dict[str, Any]],
    integrity_files: Iterable[Path],
    integrity_base_dir: Path,
    integrity_scope: str,
    quality: dict[str, Any],
) -> dict[str, Any]:
    """Write metadata for one posthoc processing level."""

    source_metadata = _load_json(
        source_metadata_path
    )

    source_hierarchy_id = (
        source_metadata.get(
            "hierarchy_id"
        )
    )

    if not source_hierarchy_id:
        raise KeyError(
            "Source metadata has no hierarchy_id: "
            f"{source_metadata_path}"
        )

    source_hierarchy = (
        source_metadata.get(
            "hierarchy",
            {}
        )
    )

    dataset_id = (
        source_hierarchy.get(
            "dataset"
        )
    )

    if not dataset_id:
        raise KeyError(
            "Source metadata has no hierarchy.dataset: "
            f"{source_metadata_path}"
        )

    metadata = {
        "schema_name":
            source_metadata.get(
                "schema_name",
                "run_processing_level_metadata",
            ),

        "schema_version":
            source_metadata.get(
                "schema_version",
                "1.0.0",
            ),

        "hierarchy_id":
            derive_hierarchy_id(
                str(
                    source_hierarchy_id
                ),
                processing_level,
            ),

        "hierarchy": {
            "dataset":
                dataset_id,

            "session":
                session_id,

            "skill":
                skill_id,

            "run":
                run_id,

            "processing_level":
                processing_level,
        },

        "status":
            "complete",

        "files":
            files,

        "derived_from": [
            {
                "relation":
                    "wasDerivedFrom",

                "processing_level":
                    source_hierarchy.get(
                        "processing_level"
                    ),

                "metadata_path":
                    relative_posix(
                        source_metadata_path,
                        data_root,
                    ),

                "data_path":
                    _source_data_path(
                        source_metadata
                    ),

                "description": (
                    "Direct input data object used to generate "
                    f"the {processing_level} processing level."
                ),
            }
        ],

        "processing": {
            "activity_type":
                _activity_type(
                    processing_level
                ),

            "stage":
                processing_level,

            "started_at":
                started_at.isoformat(),

            "ended_at":
                ended_at.isoformat(),

            "software": [
                {
                    "repository":
                        Path(
                            repo_root
                        ).name,

                    "commit":
                        get_git_commit(
                            repo_root
                        ),
                }
            ],

            "parameters":
                parameters,
        },

        "quality":
            quality,

        "integrity":
            build_integrity_block(
                files=
                    integrity_files,

                base_dir=
                    integrity_base_dir,

                scope=
                    integrity_scope,
            ),

        "notes":
            None,
    }

    atomic_write_json(
        output_path,
        metadata,
    )

    return metadata