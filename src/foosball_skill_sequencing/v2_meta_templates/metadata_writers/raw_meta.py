"""
Create run-specific metadata for the RAW acquisition level.

The writer uses:
- actual acquisition runtime configuration,
- camera parameters read back from the device,
- RAW chunk files,
- frames.csv,
- run hierarchy information.

No run-specific example values are taken from the template.
"""

import csv
from datetime import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..metadata_utils import (
    atomic_write_json,
    build_hierarchy_id,
    get_git_commit,
    load_json_template,
    parse_session_index,
    parse_skill_index,
    relative_posix,
    to_mapping,
)


RAW_TEMPLATE_PATH = (
    Path(__file__).resolve().parents[1]
    / "individual_templates"
    / "raw.meta.json"
)


# =============================================================================
# RAW quality settings
# =============================================================================

# At 250 Hz the nominal frame interval is approximately 4 ms.
# A camera timestamp interval above 5 ms therefore indicates that
# at least one expected frame is missing.
DROP_THRESHOLD_NS = 5_000_000


# =============================================================================
# frames.csv schema
# =============================================================================

FRAME_FIELDS = [
    {
        "name": "frame_idx",
        "datatype": "integer",
        "unit": "frame",
        "description": (
            "Zero-based frame index within the run."
        ),
    },
    {
        "name": "chunk_id",
        "datatype": "integer",
        "unit": "chunk",
        "description": (
            "Zero-based identifier of the RAW chunk "
            "containing the frame."
        ),
    },
    {
        "name": "index_in_chunk",
        "datatype": "integer",
        "unit": "frame",
        "description": (
            "Zero-based frame index within the "
            "referenced RAW chunk."
        ),
    },
    {
        "name": "ts_cam_ns",
        "datatype": "integer",
        "unit": "ns",
        "description": (
            "Camera hardware timestamp."
        ),
    },
    {
        "name": "ts_host_receive_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host perf_counter timestamp immediately "
            "after frame retrieval."
        ),
    },
    {
        "name": "delta_cam_ns",
        "datatype": "integer",
        "unit": "ns",
        "description": (
            "Difference to the preceding camera timestamp."
        ),
    },
    {
        "name": "delta_host_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Difference to the preceding host receive timestamp."
        ),
    },
    {
        "name": "host_proc_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host-side processing duration for buffering the frame."
        ),
    },
    {
        "name": "ts_host_grab_start_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host timestamp immediately before "
            "blocking frame retrieval."
        ),
    },
    {
        "name": "ts_host_grab_end_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host timestamp immediately after frame retrieval."
        ),
    },
    {
        "name": "ts_host_process_start_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host timestamp before local frame processing."
        ),
    },
    {
        "name": "ts_host_process_end_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Host timestamp after local frame processing."
        ),
    },
    {
        "name": "grab_block_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Duration of the blocking frame retrieval call."
        ),
    },
    {
        "name": "process_block_s",
        "datatype": "float",
        "unit": "s",
        "description": (
            "Duration of local frame processing."
        ),
    },
]


# =============================================================================
# Internal helpers
# =============================================================================

def _to_iso(
    value: datetime | str,
) -> str:
    """Convert timestamp to ISO 8601 representation."""

    if isinstance(value, datetime):
        return value.isoformat()

    return str(value)


def _read_frames_csv(
    path: Path,
) -> tuple[
    list[dict[str, str]],
    list[str],
]:
    """Read frames.csv and return rows and column names."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"frames.csv not found: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        rows = list(reader)
        columns = list(
            reader.fieldnames or []
        )

    return rows, columns


def _build_chunk_metadata(
    *,
    raw_chunks_dir: Path,
    data_root: Path,
    pixel_format: str,
    frame_rate_fps: float,
) -> tuple[
    list[dict[str, Any]],
    int,
]:
    """
    Build one metadata entry for every RAW chunk.

    Shape, dtype and number of frames are read from the
    files that were actually written.
    """
    raw_chunks_dir = Path(
        raw_chunks_dir
    )

    chunk_paths = sorted(
        raw_chunks_dir.glob(
            "chunk_*.npy"
        )
    )

    if not chunk_paths:
        raise FileNotFoundError(
            f"No RAW chunks found in {raw_chunks_dir}"
        )

    entries = []
    total_frames = 0

    for chunk_path in chunk_paths:

        array = np.load(
            chunk_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        if array.ndim != 3:
            raise ValueError(
                "RAW chunk must have shape "
                "(frames, height, width), "
                f"got {array.shape} "
                f"in {chunk_path.name}."
            )

        num_frames = int(
            array.shape[0]
        )

        total_frames += num_frames

        entries.append(
            {
                "name": chunk_path.stem,

                "path": relative_posix(
                    chunk_path,
                    data_root,
                ),

                "file_format": "npy",

                "description": (
                    "Raw high-resolution frame chunk "
                    "array for one demonstrated run."
                ),

                "shape": [
                    int(value)
                    for value in array.shape
                ],

                "axis_order": [
                    "frame",
                    "height",
                    "width",
                ],

                "dtype": str(
                    array.dtype
                ),

                "color_space": pixel_format,

                "num_frames": num_frames,

                "frame_rate_fps": float(
                    frame_rate_fps
                ),

                "allow_pickle": False,
            }
        )

    return entries, total_frames


def _calculate_timing_quality(
    *,
    rows: list[dict[str, str]],
    frame_rate_fps: float,
) -> dict[str, float | int | None]:
    """
    Calculate RAW timing quality from camera timestamps.

    Timestamp gaps above 5 ms are considered evidence of
    missing frames.

    The number of missing frames is estimated from the
    multiple of the expected frame interval.
    """

    if len(rows) < 2:
        return {
            "num_frames_dropped": 0,
            "missing_frame_ratio": 0.0,
            "effective_frame_rate_fps": None,
            "recording_duration_camera_s": None,
        }

    timestamps_ns = np.asarray(
        [
            int(row["ts_cam_ns"])
            for row in rows
        ],
        dtype=np.int64,
    )

    delta_ns = np.diff(
        timestamps_ns
    ).astype(
        np.float64
    )

    expected_delta_ns = (
        1e9
        / float(frame_rate_fps)
    )

    dropped_frames = 0

    for delta in delta_ns:

        if delta <= DROP_THRESHOLD_NS:
            continue

        # Example at 250 Hz:
        #
        # ~8 ms  -> round(8 / 4) - 1 = 1 missing frame
        # ~12 ms -> round(12 / 4) - 1 = 2 missing frames
        missing = (
            int(
                round(
                    delta
                    / expected_delta_ns
                )
            )
            - 1
        )

        dropped_frames += max(
            missing,
            1,
        )

    expected_total_frames = (
        len(rows)
        + dropped_frames
    )

    missing_frame_ratio = (
        dropped_frames
        / expected_total_frames
        if expected_total_frames > 0
        else 0.0
    )

    recording_duration_camera_s = (
        float(
            timestamps_ns[-1]
            - timestamps_ns[0]
        )
        * 1e-9
    )

    effective_frame_rate_fps = None

    if recording_duration_camera_s > 0:

        effective_frame_rate_fps = (
            (len(rows) - 1)
            / recording_duration_camera_s
        )

    return {
        "num_frames_dropped":
            dropped_frames,

        "missing_frame_ratio":
            missing_frame_ratio,

        "effective_frame_rate_fps":
            effective_frame_rate_fps,

        "recording_duration_camera_s":
            recording_duration_camera_s,
    }


# =============================================================================
# RAW metadata writer
# =============================================================================

def write_raw_run_metadata(
    *,
    output_path: Path,
    data_root: Path,
    repo_root: Path,
    dataset_id: str,
    dataset_index: int,
    session_id: str,
    skill_id: str,
    run_id: str,
    run_index: int,
    started_at: datetime | str,
    ended_at: datetime | str,
    acquisition_config: Any,
    requested_camera_config: Any,
    applied_camera_config: dict[str, Any],
    raw_chunks_dir: Path,
    frames_csv: Path,
) -> dict[str, Any]:
    """
    Create the metadata file for one successfully recorded RAW run.

    Run-specific information is derived from runtime configuration,
    camera read-back values and the files that were actually written.
    """

    # ---------------------------------------------------------------------
    # Load template and runtime configuration
    # ---------------------------------------------------------------------

    metadata = load_json_template(
        RAW_TEMPLATE_PATH
    )

    acquisition = to_mapping(
        acquisition_config
    )

    requested_camera = to_mapping(
        requested_camera_config
    )

    applied_camera = dict(
        applied_camera_config
    )

    # ---------------------------------------------------------------------
    # Hierarchy
    # ---------------------------------------------------------------------

    session_index = (
        parse_session_index(
            session_id
        )
    )

    skill_index = (
        parse_skill_index(
            skill_id
        )
    )

    hierarchy_id = build_hierarchy_id(
        dataset_index=dataset_index,
        session_index=session_index,
        skill_index=skill_index,
        run_index=run_index,
        processing_level="raw",
    )

    metadata["hierarchy_id"] = (
        hierarchy_id
    )

    metadata["hierarchy"] = {
        "dataset": dataset_id,
        "session": session_id,
        "skill": skill_id,
        "run": run_id,
        "processing_level": "raw",
    }

    # ---------------------------------------------------------------------
    # Camera configuration
    # ---------------------------------------------------------------------

    pixel_format = str(
        applied_camera.get(
            "pixel_format",
            requested_camera[
                "pixel_format"
            ],
        )
    )

    frame_rate_fps = float(
        applied_camera.get(
            "fps",
            requested_camera[
                "fps"
            ],
        )
    )

    # ---------------------------------------------------------------------
    # Actual written files
    # ---------------------------------------------------------------------

    rows, columns = (
        _read_frames_csv(
            frames_csv
        )
    )

    chunk_entries, frames_in_chunks = (
        _build_chunk_metadata(
            raw_chunks_dir=raw_chunks_dir,
            data_root=data_root,
            pixel_format=pixel_format,
            frame_rate_fps=frame_rate_fps,
        )
    )

    num_recorded_frames = len(
        rows
    )

    if (
        frames_in_chunks
        != num_recorded_frames
    ):
        raise ValueError(
            "frames.csv and RAW chunks "
            "contain different frame counts: "
            f"csv={num_recorded_frames}, "
            f"chunks={frames_in_chunks}."
        )

    # ---------------------------------------------------------------------
    # Timing quality
    # ---------------------------------------------------------------------

    timing_quality = (
        _calculate_timing_quality(
            rows=rows,
            frame_rate_fps=frame_rate_fps,
        )
    )

    dropped_frames = int(
        timing_quality[
            "num_frames_dropped"
        ]
    )

    missing_frame_ratio = float(
        timing_quality[
            "missing_frame_ratio"
        ]
    )

    # ---------------------------------------------------------------------
    # Recording parameters
    # ---------------------------------------------------------------------

    num_expected_frames = int(
        math.ceil(
            float(
                acquisition["fps"]
            )
            * float(
                acquisition[
                    "duration_s"
                ]
            )
        )
    )

    parameters = {
        "recording_duration_requested_s":
            float(
                acquisition[
                    "duration_s"
                ]
            ),

        "recording_duration_camera_s":
            timing_quality[
                "recording_duration_camera_s"
            ],

        "num_expected_frames":
            num_expected_frames,

        "num_recorded_frames":
            num_recorded_frames,

        "chunk_size":
            int(
                acquisition[
                    "chunk_size"
                ]
            ),

        "stop_on_enter":
            bool(
                acquisition[
                    "stop_on_enter"
                ]
            ),

        "pixel_format_requested":
            str(
                requested_camera[
                    "pixel_format"
                ]
            ),

        "pixel_format_applied":
            pixel_format,

        "frame_rate_requested_fps":
            float(
                requested_camera[
                    "fps"
                ]
            ),

        "frame_rate_applied_fps":
            frame_rate_fps,

        "exposure_time_micros":
            float(
                applied_camera.get(
                    "exposure_time_micros",
                    requested_camera[
                        "exposure_time_micros"
                    ],
                )
            ),

        "roi": {
            "width":
                int(
                    applied_camera.get(
                        "width",
                        requested_camera[
                            "width"
                        ],
                    )
                ),

            "height":
                int(
                    applied_camera.get(
                        "height",
                        requested_camera[
                            "height"
                        ],
                    )
                ),

            "offset_x":
                int(
                    applied_camera.get(
                        "offset_x",
                        requested_camera[
                            "offset_x"
                        ],
                    )
                ),

            "offset_y":
                int(
                    applied_camera.get(
                        "offset_y",
                        requested_camera[
                            "offset_y"
                        ],
                    )
                ),
        },

        "retrieve_timeout_ms":
            int(
                requested_camera[
                    "retrieve_timeout_ms"
                ]
            ),

        "max_num_buffer":
            applied_camera.get(
                "max_num_buffer",
                requested_camera.get(
                    "max_num_buffer"
                ),
            ),

        "camera_serial_number":
            applied_camera.get(
                "serial_number",
                requested_camera.get(
                    "serial_number"
                ),
            ),
    }

    # ---------------------------------------------------------------------
    # Processing provenance
    # ---------------------------------------------------------------------

    started_iso = _to_iso(
        started_at
    )

    ended_iso = _to_iso(
        ended_at
    )

    metadata[
        "processing"
    ][
        "activity_type"
    ] = "demonstration_logging"

    metadata[
        "processing"
    ][
        "stage"
    ] = "raw"

    metadata[
        "processing"
    ][
        "started_at"
    ] = started_iso

    metadata[
        "processing"
    ][
        "ended_at"
    ] = ended_iso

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

    # ---------------------------------------------------------------------
    # frames.csv metadata
    # ---------------------------------------------------------------------

    frames_entry = {
        "name": "frames",

        "path": relative_posix(
            frames_csv,
            data_root,
        ),

        "file_format": "csv",

        "role": "timestamp_logging",

        "description": (
            "Frame-to-chunk mapping and camera/host "
            "timing information. Defines the time "
            "base of the recorded run."
        ),

        "csv_dialect": {
            "delimiter": ",",
            "encoding": "utf-8",
            "header": True,
            "decimal_separator": ".",
        },

        "shape": {
            "rows":
                num_recorded_frames,

            "columns":
                len(columns),
        },

        "fields": FRAME_FIELDS,
    }

    # RAW chunks first, frames.csv last.
    metadata["files"] = [
        *chunk_entries,
        frames_entry,
    ]

    # RAW data have no preceding processing level.
    metadata["derived_from"] = []

    # ---------------------------------------------------------------------
    # Quality
    # ---------------------------------------------------------------------

    metadata["quality"] = {
        "status": (
            "passed"
            if dropped_frames == 0
            else "warning"
        ),

        "score":
            1.0
            - missing_frame_ratio,

        "metrics": [
            {
                "name":
                    "num_frames_total",

                "value":
                    num_recorded_frames,

                "unit":
                    "frames",

                "description":
                    "Total number of frames "
                    "stored for the run.",
            },
            {
                "name":
                    "num_frames_dropped",

                "value":
                    dropped_frames,

                "unit":
                    "frames",

                "description": (
                    "Estimated number of missing "
                    "camera frames based on camera "
                    "timestamp intervals exceeding 5 ms."
                ),
            },
            {
                "name":
                    "missing_frame_ratio",

                "value":
                    missing_frame_ratio,

                "unit":
                    "1",

                "description": (
                    "Estimated fraction of camera "
                    "frames missing from the RAW sequence."
                ),
            },
            {
                "name":
                    "effective_frame_rate_fps",

                "value":
                    timing_quality[
                        "effective_frame_rate_fps"
                    ],

                "unit":
                    "frames/s",

                "description": (
                    "Effective frame rate derived "
                    "from camera hardware timestamps."
                ),
            },
        ],

        "exclusion_reason": None,

        "notes": None,
    }

    # ---------------------------------------------------------------------
    # Write metadata
    # ---------------------------------------------------------------------

    atomic_write_json(
        output_path,
        metadata,
    )

    return metadata