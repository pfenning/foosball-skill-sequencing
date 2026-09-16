"""Generate the dataset-wide semantic data dictionary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .metadata_writers.processing_meta import (
    generalize_field_name,
)


DICTIONARY_FILENAME = (
    "dictionary.yaml"
)

SCHEMA_NAME = (
    "foosball_data_dictionary"
)

SCHEMA_VERSION = (
    "1.0.0"
)

FIELD_ORDER = {
    # Frame structure
    "frame_idx": 10,
    "chunk_id": 11,
    "index_in_chunk": 12,

    # Timing
    "ts_cam_ns": 20,
    "delta_cam_ns": 21,
    "ts_host_receive_s": 22,
    "delta_host_s": 23,
    "host_proc_s": 24,
    "ts_host_grab_start_s": 25,
    "ts_host_grab_end_s": 26,
    "ts_host_process_start_s": 27,
    "ts_host_process_end_s": 28,
    "grab_block_s": 29,
    "process_block_s": 30,

    # Ball detection
    "ball_x_px": 40,
    "ball_y_px": 41,
    "ball_width_px": 42,
    "ball_height_px": 43,
    "ball_confidence": 44,

    # Ball x
    "ball_x_mm": 50,
    "ball_x_mm_unfiltered": 51,
    "ball_x_mm_kf": 52,
    "ball_x_mm_filtered": 53,
    "ball_x_mm_vel": 54,
    "ball_x_mm_acc": 55,

    # Ball y
    "ball_y_mm": 60,
    "ball_y_mm_unfiltered": 61,
    "ball_y_mm_kf": 62,
    "ball_y_mm_filtered": 63,
    "ball_y_mm_vel": 64,
    "ball_y_mm_acc": 65,

    # Rod translation
    "bar_<rod>_b_y_trans_px": 70,
    "bar_<rod>_b_y_trans_mm": 71,
    "bar_<rod>_b_y_trans_mm_unfiltered": 72,
    "bar_<rod>_b_y_trans_mm_kf": 73,
    "bar_<rod>_b_y_trans_mm_filtered": 74,
    "bar_<rod>_b_y_trans_mm_vel": 75,
    "bar_<rod>_b_y_trans_mm_acc": 76,

    # Rod rotation
    "bar_<rod>_b_angle_combined_deg": 80,
    "bar_<rod>_b_angle_combined_unwrapped_deg": 81,
    "bar_<rod>_b_angle_combined_unwrapped_deg_unfiltered": 82,
    "bar_<rod>_b_angle_combined_unwrapped_deg_kf": 83,
    "bar_<rod>_b_angle_combined_unwrapped_deg_filtered": 84,
    "bar_<rod>_b_angle_combined_unwrapped_deg_vel": 85,
    "bar_<rod>_b_angle_combined_unwrapped_deg_acc": 86,
}

def _field_sort_key(
    field: dict[str, Any],
) -> tuple[int, str]:
    """Return the canonical dataset field order."""

    name = str(
        field["name"]
    )

    return (
        FIELD_ORDER.get(
            name,
            10_000,
        ),
        name,
    )


def _dictionary_path(
    data_root: Path,
) -> Path:
    """Return the canonical dictionary path."""

    return (
        Path(
            data_root
        )
        / "documentation"
        / DICTIONARY_FILENAME
    )


def _load_json(
    path: Path,
) -> dict[str, Any]:
    """Load one JSON metadata file."""

    data = json.loads(
        Path(
            path
        ).read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Expected JSON object: {path}"
        )

    return data


def _load_dictionary(
    path: Path,
) -> dict[str, Any]:
    """Load an existing dictionary or create its base structure."""

    if not path.is_file():

        return {
            "schema_name":
                SCHEMA_NAME,

            "schema_version":
                SCHEMA_VERSION,

            "fields":
                [],
        }

    data = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    ) or {}

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Dictionary must contain a YAML mapping: {path}"
        )

    return data


def _write_dictionary(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Write the dictionary as UTF-8 YAML."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        yaml.safe_dump(
            payload,
            sort_keys=False,
            allow_unicode=True,
            width=10_000,
        ),
        encoding="utf-8",
    )


def _merge_datatype(
    first: str | None,
    second: str | None,
) -> str | None:
    """Merge compatible numeric datatype descriptions."""

    if first is None:
        return second

    if second is None:
        return first

    if first == second:
        return first

    if {
        first,
        second,
    } <= {
        "integer",
        "float",
        "number",
    }:
        return "number"

    return first


def _normalise_field(
    field: dict[str, Any],
) -> dict[str, Any] | None:
    """
    Keep only semantic dictionary information.

    Provenance information such as source metadata paths or
    processing-level occurrence is intentionally discarded.
    """

    name = field.get(
        "name"
    )

    if not name:
        return None

    return {
        "name":
            generalize_field_name(
                str(
                    name
                )
            ),

        "datatype":
            field.get(
                "datatype"
            ),

        "unit":
            field.get(
                "unit"
            ),

        "description":
            field.get(
                "description"
            ),
    }


def _merge_field(
    fields: dict[str, dict[str, Any]],
    candidate: dict[str, Any],
) -> None:
    """Merge one semantic field into the dictionary."""

    normalised = _normalise_field(
        candidate
    )

    if normalised is None:
        return

    name = normalised[
        "name"
    ]

    current = fields.get(
        name
    )

    if current is None:

        fields[
            name
        ] = normalised

        return

    current[
        "datatype"
    ] = _merge_datatype(
        current.get(
            "datatype"
        ),
        normalised.get(
            "datatype"
        ),
    )

    if (
        current.get(
            "unit"
        )
        is None
        and normalised.get(
            "unit"
        )
        is not None
    ):
        current[
            "unit"
        ] = normalised[
            "unit"
        ]

    # Prefer the more informative description.
    current_description = str(
        current.get(
            "description"
        )
        or ""
    )

    candidate_description = str(
        normalised.get(
            "description"
        )
        or ""
    )

    if (
        len(
            candidate_description
        )
        > len(
            current_description
        )
    ):
        current[
            "description"
        ] = candidate_description


def _extract_fields(
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract semantic field definitions from metadata file entries."""

    result = []

    files = metadata.get(
        "files",
        []
    )

    if not isinstance(
        files,
        list,
    ):
        return result

    for file_entry in files:

        if not isinstance(
            file_entry,
            dict,
        ):
            continue

        fields = file_entry.get(
            "fields",
            []
        )

        if not isinstance(
            fields,
            list,
        ):
            continue

        for field in fields:

            if isinstance(
                field,
                dict,
            ):
                result.append(
                    field
                )

    return result


def _existing_fields(
    dictionary: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Convert the current field list into a deduplicated mapping."""

    result: dict[
        str,
        dict[str, Any],
    ] = {}

    fields = dictionary.get(
        "fields",
        []
    )

    if not isinstance(
        fields,
        list,
    ):
        return result

    for field in fields:

        if isinstance(
            field,
            dict,
        ):
            _merge_field(
                result,
                field,
            )

    return result


def update_dictionary_from_metadata(
    *,
    data_root: Path,
    metadata_path: Path,
) -> Path:
    """Merge semantic fields from one metadata file into dictionary.yaml."""

    metadata_path = Path(
        metadata_path
    )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path}"
        )

    path = _dictionary_path(
        data_root
    )

    dictionary = _load_dictionary(
        path
    )

    fields = _existing_fields(
        dictionary
    )

    metadata = _load_json(
        metadata_path
    )

    for field in _extract_fields(
        metadata
    ):
        _merge_field(
            fields,
            field,
        )

    dictionary = {
        "schema_name":
            SCHEMA_NAME,

        "schema_version":
            SCHEMA_VERSION,

        # "fields":
        #     sorted(
        #         fields.values(),
        #         key=lambda item:
        #             str(
        #                 item[
        #                     "name"
        #                 ]
        #             ),
        #     ),

        # "placeholders": {
        #     "<rod>": {
        #         "values": [
        #             1,
        #             2,
        #             3,
        #             5,
        #         ],
        #
        #         "description":
        #             "Black-side foosball rod index.",
        #     },
        # },

        "fields":
            sorted(
                fields.values(),
                key=_field_sort_key
            ),
    }


    _write_dictionary(
        path,
        dictionary,
    )

    return path


def initialize_dictionary(
    data_root: Path,
) -> Path:
    """
    Initialize dictionary.yaml and import all metadata fields
    already present in the dataset.

    This makes pipeline restarts idempotent and prevents earlier
    processing levels from disappearing when --start-at is used.
    """

    data_root = Path(
        data_root
    )

    path = _dictionary_path(
        data_root
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dictionary = {
        "schema_name":
            SCHEMA_NAME,

        "schema_version":
            SCHEMA_VERSION,

        "fields":
            [],
    }

    _write_dictionary(
        path,
        dictionary,
    )

    metadata_paths = []

    demonstration_root = (
            data_root
            / "demonstration"
    )

    derived_root = (
            data_root
            / "derived"
    )

    # RAW metadata are processed first.
    if demonstration_root.is_dir():
        metadata_paths.extend(
            sorted(
                demonstration_root.rglob(
                    "*_raw.meta.json"
                )
            )
        )

    # Derived metadata are processed in canonical pipeline order.
    for processing_level in (
            "trajectory",
            "filtered",
            "segmented",
            "representation",
    ):

        level_root = (
                derived_root
                / processing_level
        )

        if not level_root.is_dir():
            continue

        metadata_paths.extend(
            sorted(
                level_root.rglob(
                    "*.meta.json"
                )
            )
        )

    for metadata_path in metadata_paths:

        update_dictionary_from_metadata(
            data_root=
                data_root,

            metadata_path=
                metadata_path,
        )

    return path