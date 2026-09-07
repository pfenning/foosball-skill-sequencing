"""Metadata writer shared by all posthoc processing levels."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from ..metadata_utils import (
    atomic_write_json,
    build_integrity_block,
    derive_hierarchy_id,
    get_git_commit,
    load_json_template,
    relative_posix,
)


TEMPLATE_DIR = (
    Path(__file__).resolve().parents[1]
    / "individual_templates"
)


def _datatype(
    dtype: Any,
) -> str:

    if pd.api.types.is_integer_dtype(
        dtype
    ):
        return "integer"

    if pd.api.types.is_float_dtype(
        dtype
    ):
        return "float"

    if pd.api.types.is_bool_dtype(
        dtype
    ):
        return "boolean"

    return "string"


def _unit(
    column: str,
) -> str | None:

    if column in {
        "frame_idx",
        "index_in_chunk",
    }:
        return "frame"

    if column == "chunk_id":
        return "chunk"

    if column.endswith(
        "_ns"
    ):
        return "ns"

    if column.endswith(
        "_mm_acc"
    ):
        return "mm/s^2"

    if column.endswith(
        "_mm_vel"
    ):
        return "mm/s"

    if "_mm" in column:
        return "mm"

    if column.endswith(
        "_deg_acc"
    ):
        return "deg/s^2"

    if column.endswith(
        "_deg_vel"
    ):
        return "deg/s"

    if "_deg" in column:
        return "deg"

    if "_px" in column:
        return "px"

    if column.endswith(
        "_s"
    ):
        return "s"

    if (
        "confidence" in column
        or "phase" in column
    ):
        return "1"

    return None


def _description(
    column: str,
) -> str:

    fixed = {
        "frame_idx":
            "Zero-based frame index within the run.",

        "chunk_id":
            "Zero-based identifier of the RAW chunk containing the frame.",

        "index_in_chunk":
            "Zero-based frame index within the referenced RAW chunk.",

        "ts_cam_ns":
            "Camera hardware timestamp.",

        "delta_cam_ns":
            "Difference to the preceding camera timestamp.",

        "ball_x_mm":
            "Detected ball x-position in the world coordinate system.",

        "ball_y_mm":
            "Detected ball y-position in the world coordinate system.",

        "ball_x_px":
            "Detected ball center x-coordinate in the calibrated image.",

        "ball_y_px":
            "Detected ball center y-coordinate in the calibrated image.",

        "ball_confidence":
            "Confidence of the selected ball detection.",
    }

    if column in fixed:
        return fixed[
            column
        ]

    if "_y_trans_" in column:
        return (
            "Rod translation for the rod encoded "
            "in the column name."
        )

    if "angle_combined_unwrapped" in column:
        return (
            "Continuous calibrated rod angle after "
            "angular unwrapping."
        )

    if "angle_combined" in column:
        return (
            "Calibrated wrapped rod angle."
        )

    if column.endswith(
        "_unfiltered"
    ):
        return (
            "Unfiltered value retained from the "
            "preceding trajectory level."
        )

    if column.endswith(
        "_kf"
    ):
        return (
            "Position estimate after Kalman filtering."
        )

    if column.endswith(
        "_filtered"
    ):
        return (
            "Smoothed position after Kalman and "
            "Savitzky-Golay filtering."
        )

    if column.endswith(
        "_vel"
    ):
        return (
            "First time derivative computed by "
            "backward differences."
        )

    if column.endswith(
        "_acc"
    ):
        return (
            "Second time derivative computed by "
            "backward differences."
        )

    return (
        "Column propagated or generated during "
        "posthoc processing."
    )


def build_csv_file_entry(
    *,
    csv_path: Path,
    dataframe: pd.DataFrame,
    data_root: Path,
    name: str,
    role: str,
    description: str,
) -> dict[str, Any]:

    fields = [
        {
            "name":
                str(
                    column
                ),

            "datatype":
                _datatype(
                    dataframe[
                        column
                    ].dtype
                ),

            "unit":
                _unit(
                    str(
                        column
                    )
                ),

            "description":
                _description(
                    str(
                        column
                    )
                ),
        }

        for column
        in dataframe.columns
    ]

    return {
        "name":
            name,

        "path":
            relative_posix(
                csv_path,
                data_root,
            ),

        "file_format":
            "csv",

        "role":
            role,

        "description":
            description,

        "csv_dialect": {
            "delimiter": ",",
            "encoding": "utf-8",
            "header": True,
            "decimal_separator": ".",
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

        "fields":
            fields,
    }


def build_file_entry(
    *,
    path: Path,
    data_root: Path,
    name: str,
    role: str,
    description: str,
    file_format: str | None = None,
) -> dict[str, Any]:

    suffix = (
        Path(path)
        .suffix
        .lower()
        .lstrip(".")
    )

    return {
        "name":
            name,

        "path":
            relative_posix(
                path,
                data_root,
            ),

        "file_format":
            file_format or suffix,

        "role":
            role,

        "description":
            description,
    }


def _load_metadata(
    path: Path,
) -> dict[str, Any]:

    data = json.loads(
        Path(path).read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Invalid metadata object: {path}"
        )

    return data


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
    notes: str | None = "",
) -> dict[str, Any]:

    template_path = (
        TEMPLATE_DIR
        / f"{processing_level}.meta.json"
    )

    metadata = load_json_template(
        template_path
    )

    source = _load_metadata(
        source_metadata_path
    )

    source_hierarchy = source.get(
        "hierarchy",
        {},
    )

    metadata[
        "hierarchy_id"
    ] = derive_hierarchy_id(
        source[
            "hierarchy_id"
        ],
        processing_level,
    )

    metadata[
        "hierarchy"
    ] = {
        "dataset":
            source_hierarchy.get(
                "dataset",
                "foosball_skill_dataset",
            ),

        "session":
            session_id,

        "skill":
            skill_id,

        "run":
            run_id,

        "processing_level":
            processing_level,
    }

    metadata[
        "processing"
    ][
        "stage"
    ] = processing_level

    metadata[
        "processing"
    ][
        "started_at"
    ] = started_at.isoformat()

    metadata[
        "processing"
    ][
        "ended_at"
    ] = ended_at.isoformat()

    metadata[
        "processing"
    ][
        "software"
    ] = [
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
    ]

    metadata[
        "processing"
    ][
        "parameters"
    ] = parameters

    metadata[
        "files"
    ] = files

    metadata[
        "derived_from"
    ] = [
        {
            "processing_level":
                source_hierarchy.get(
                    "processing_level"
                ),

            "hierarchy_id":
                source.get(
                    "hierarchy_id"
                ),

            "metadata_path":
                relative_posix(
                    source_metadata_path,
                    data_root,
                ),
        }
    ]

    metadata[
        "quality"
    ] = quality

    metadata[
        "notes"
    ] = notes

    metadata[
        "integrity"
    ] = build_integrity_block(
        files=integrity_files,
        base_dir=integrity_base_dir,
        scope=integrity_scope,
    )

    atomic_write_json(
        output_path,
        metadata,
    )

    return metadata