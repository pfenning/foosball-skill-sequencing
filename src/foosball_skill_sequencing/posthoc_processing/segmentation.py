"""
Manual trajectory segmentation with skill-specific rod selection.

The module reads manually defined frame boundaries and retains only the rod state columns associated with the demonstrated skill while preserving the general trajectory context.
"""

from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

from src.foosball_skill_sequencing.v2_meta_templates.metadata_utils import (
    relative_posix,
)

from src.foosball_skill_sequencing.v2_meta_templates.metadata_writers.processing_meta import (
    build_csv_file_entry,
    write_processing_metadata,
)


BERLIN = ZoneInfo("Europe/Berlin")


ROD_ALIASES = {
    "bar_3_b": "bar_3_b",
    "b3": "bar_3_b",
    "3b": "bar_3_b",
    "bar3": "bar_3_b",

    "bar_5_b": "bar_5_b",
    "b5": "bar_5_b",
    "5b": "bar_5_b",
    "bar5": "bar_5_b",

    "bar_2_b": "bar_2_b",
    "b2": "bar_2_b",
    "2b": "bar_2_b",
    "bar2": "bar_2_b",

    "bar_1_b": "bar_1_b",
    "b1": "bar_1_b",
    "1b": "bar_1_b",
    "bar1": "bar_1_b",
}


def load_trimming_config(
    path: Path,
) -> dict[str, Any]:
    """
    Load and validate the manual trimming configuration.

    :param path:Path to the trimming YAML file.

    :return dict[str, Any]: Parsed trimming configuration.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Trimming config not found: {path}")

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    if not isinstance(data,dict,):
        raise ValueError(f"Trimming config must contain a YAML mapping: {path}")

    return data


def _normalise_bound(
    value: Any,
) -> int | None:
    """
    Convert a trimming boundary to an integer frame index or ``None``.
    Empty, null-like, and NaN values are interpreted as undefined bounds.

    :param value: Raw trimming-bound value.

    :return int | None: Normalized frame index or ``None``.
    """

    if value is None:
        return None

    if isinstance(value,float) and math.isnan(value):
        return None

    if isinstance(value,(int,float)):
        return int(value)

    if isinstance(value,str,):
        stripped = (value.strip().lower())

        if stripped in {"","none","null","nan",}:
            return None

        return int(float(stripped))

    raise ValueError(f"Invalid trimming bound: {value!r}")


def get_trim_range(
    config: dict[str, Any],
    *,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> tuple[int, int | None] | None:
    """
    Return the manually defined inclusive trimming range of one run.

    ``None`` indicates that no manual segmentation has been defined for the
    requested run.

    :param config:Parsed trimming configuration.
    :param session_id: Acquisition session identifier.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.

    :return tuple[int, int | None] | None: Inclusive ``(start_frame, end_frame)`` range, or ``None`` if no trimming entry exists.
    """

    run_entry = (config.get(session_id,{},).get(skill_id,{},).get(run_id))

    if run_entry is None:
        return None

    if not isinstance(run_entry,dict,):
        raise ValueError(f"Expected mapping with start_frame/end_frame for {session_id}/{skill_id}/{run_id}.")

    start = _normalise_bound(run_entry.get("start_frame"))
    end = _normalise_bound(run_entry.get("end_frame"))

    if start is None:
        raise ValueError(f"start_frame is required for {session_id}/{skill_id}/{run_id}.")

    if end is not None and end < start:
        raise ValueError(f"end_frame ({end}) is smaller than start_frame ({start}).")

    return start,end


def _normalise_rods(
    raw_value: Any,
) -> list[str]:
    """
    Normalize ``skill.bar_used`` from the in-session skill logging file.

    Rod identifiers may be provided either as a list or as a delimited string. Supported aliases are mapped to the canonical rod names.

    :param raw_value: Raw ``skill.bar_used`` value.

    :return list[str]: Unique canonical rod names in input order.
    """

    if isinstance(raw_value,list):
        tokens = [str(value) for value in raw_value]
    elif isinstance(raw_value,str,):
        tokens = [token for token in re.split(r"[,;+\s]+",raw_value.strip()) if token]
    else:
        raise ValueError(f"Unsupported skill.bar_used value: {raw_value!r}")

    rods = []

    for token in tokens:
        key = (token.strip().lower())

        if key not in ROD_ALIASES:
            raise ValueError(f"Unknown rod identifier '{token}' in skill logging. Use one of: {sorted(set(ROD_ALIASES.values()))}.")

        rod = ROD_ALIASES[key]

        if rod not in rods:
            rods.append(rod)

    if not rods:
        raise ValueError(f"No relevant rod found in skill logging.")

    return rods


def load_relevant_rods(
    skill_logging_path: Path,
) -> list[str]:
    """
    Load the rod or rods documented as relevant for one skill.

    :param skill_logging_path: Path to the in-session skill logging file.

    :return list[str]: Canonical rod names extracted from ``skill.bar_used``.
    """

    data = json.loads(Path(skill_logging_path).read_text(encoding="utf-8"))

    try:
        raw_value = data["skill"]["bar_used"]

    except (KeyError,TypeError) as exc:
        raise KeyError(f"Missing skill.bar_used in {skill_logging_path}") from exc

    return _normalise_rods(raw_value)


def _select_skill_columns(
    df: pd.DataFrame,
    rods: list[str],
) -> pd.DataFrame:
    """
    Retain general trajectory context and only the relevant rod-state columns.

    Columns unrelated to rod states, such as frame timing and ball state, are preserved. Rod-state columns are retained only for the rods associated with the demonstrated skill.

    :param df: Input trajectory data.
    :param rods: Canonical rod names relevant for the skill.

    :return pd.DataFrame: Reduced trajectory containing general context and selected rod states.
    """

    rod_prefixes = (
        "bar_3_b_",
        "bar_5_b_",
        "bar_2_b_",
        "bar_1_b_",
    )

    keep = []

    for column in df.columns:
        if not column.startswith(rod_prefixes):
            keep.append(column)
            continue

        if any(column.startswith(f"{rod}_") for rod in rods):
            keep.append(column)

    return df.loc[:,keep,].copy()


def segment_trajectory(
    *,
    repo_root: Path,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    input_csv: Path,
    source_metadata: Path,
    output_csv: Path,
    output_metadata: Path,
    skill_logging_path: Path,
    trimming_config_path: Path,
    start_frame: int,
    end_frame: int | None,
) -> Path:
    """
    Extract and store one manually bounded skill segment.

    The input trajectory is restricted to the inclusive frame range defined by ``start_frame`` and ``end_frame``. Afterwards, rod-state columns are reduced to the rods documented as relevant in the in-session skill log.

    :param repo_root: Repository root directory.
    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.
    :param input_csv: Input filtered trajectory CSV.
    :param source_metadata: Metadata file associated with the input processing level.
    :param output_csv: Target path of the segmented trajectory CSV.
    :param output_metadata: Target path of the segmentation metadata.
    :param skill_logging_path: Path to the in-session skill logging file.
    :param trimming_config_path: Path to the manual trimming configuration.
    :param start_frame: Inclusive start frame index.
    :param end_frame: Inclusive end frame index, or ``None`` for an open-ended segment.

    :return Path: Path to the generated segmented trajectory CSV.
    """

    started_at = datetime.now(tz=BERLIN)

    df = pd.read_csv(input_csv)

    if "frame_idx" not in df.columns:
        raise KeyError(f"Missing frame_idx in filtered trajectory: {input_csv}")

    mask = (df["frame_idx"] >= int(start_frame))

    if end_frame is not None:
        mask &= (df["frame_idx"] <= int(end_frame))

    segment = df.loc[mask].copy()

    if segment.empty:
        raise ValueError(f"Segmentation is empty for {run_id}: [{start_frame}, {end_frame}]")

    rods = load_relevant_rods(skill_logging_path)
    segment = _select_skill_columns(segment,rods)

    output_csv.parent.mkdir(parents=True,exist_ok=True)
    segment.to_csv(output_csv,index=False)

    # Derive segment duration from camera timestamps when available.
    if "ts_cam_ns" in segment.columns and len(segment) > 1:
        duration_s = float((segment["ts_cam_ns"].iloc[-1] - segment["ts_cam_ns"].iloc[0]) * 1e-9)

    elif "delta_cam_ns" in segment.columns:
        duration_s = float(segment["delta_cam_ns"].iloc[1:].sum() * 1e-9)

    else:
        duration_s = None

    ended_at = datetime.now(tz=BERLIN)

    file_entry = build_csv_file_entry(csv_path=output_csv,
                                      dataframe=segment,
                                      data_root=data_root,
                                      name=f"{run_id}_segmented",
                                      role="skill_segment",
                                      description="Manually bounded skill segment. Rod-state columns are restricted to the rod(s) documented as relevant in the in-session skill log.",
                                      )

    parameters = {
        "trimming": {
            "mode":"manual",
            "start_frame_index":int(start_frame),
            "end_frame_index":(None if end_frame is None else int(end_frame)),
            "num_samples":int(len(segment)),
            "duration_s":duration_s,
            "config_path":relative_posix(trimming_config_path,repo_root,),
        },
        "selected_rods":rods,
        "rod_selection_source":relative_posix(skill_logging_path,data_root),
    }

    quality = {
        "status":"passed",
        "score":1.0,
        "metrics": [
            {
                "name":"num_samples",
                "value":int(len(segment)),
                "unit":"samples",
                "description":"Number of samples in the segmented skill trajectory.",
            },
            {
                "name":"segment_duration",
                "value":duration_s,
                "unit":"s",
                "description":"Duration of the segmented trajectory.",
            },
            {
                "name":"num_selected_rods",
                "value":int(len(rods)),
                "unit":"1",
                "description":"Number of rod state groups retained for this skill.",
            },
        ],
        "exclusion_reason": None,
        "notes":None,
    }

    write_processing_metadata(processing_level="segmented",
                              output_path=output_metadata,
                              source_metadata_path=source_metadata,
                              data_root=data_root,
                              repo_root=repo_root,
                              session_id=session_id,
                              skill_id=skill_id,
                              run_id=run_id,
                              started_at=started_at,
                              ended_at=ended_at,
                              parameters=parameters,
                              files=[file_entry],
                              integrity_files=[output_csv],
                              integrity_base_dir=output_csv.parent,
                              integrity_scope="segmented_processing_files",
                              quality=quality,
    )

    return output_csv