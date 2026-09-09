"""
Resolve the historically valid calibration bundle for one recorded run.

The calibration assignment is derived from the historical calibration timeline rather than from the currently active calibration pointer.
"""

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CalibrationBundle:
    """
    Calibration identifiers and artifact paths valid for one historical run.

    :attribute effective_from: Timestamp from which the calibration bundle is considered valid.
    :attribute camera_calib_id: Camera-calibration identifier.
    :attribute ball_calib_id: Ball-calibration identifier.
    :attribute rod_calib_id: Rod-calibration identifier.
    :attribute world_scaling_id: World-scaling identifier.
    :attribute camera_dir: Camera-calibration artifact directory.
    :attribute ball_dir: Ball-calibration artifact directory.
    :attribute rod_dir: Rod-calibration artifact directory.
    :attribute world_scaling_dir: World-scaling artifact directory.
    :attribute timeline_path: Path to the historical calibration timeline.
    """

    effective_from: datetime

    camera_calib_id: str
    ball_calib_id: str
    rod_calib_id: str
    world_scaling_id: str

    camera_dir: Path
    ball_dir: Path
    rod_dir: Path
    world_scaling_dir: Path

    timeline_path: Path


def _load_json(
    path: Path,
) -> dict[str, Any]:
    """
    Load a JSON file and validate that its root element is an object.

    :param path: Path to the JSON file.

    :return dict[str, Any]: Parsed JSON object.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data,dict):
        raise ValueError(f"Expected JSON object: {path}")

    return data


def _parse_iso(
    value: str,
    *,
    label: str,
) -> datetime:
    """
    Parse a timezone-aware ISO 8601 timestamp.

    :param value:Timestamp string to parse.
    :param label: Human-readable field label used in validation errors.

    :return datetime: Parsed timezone-aware timestamp.
    """

    timestamp = datetime.fromisoformat(str(value))

    if timestamp.tzinfo is None:
        raise ValueError(f"{label} must contain a timezone: {value}")

    return timestamp


def _validate_bundle(
    bundle: CalibrationBundle,
) -> None:
    """
    Validate the consistency of one historical calibration bundle.

    The currently active calibration pointer is deliberately not used for historical posthoc processing because rod calibrations changed during
    dataset acquisition. For one calibration state, the corresponding world scaling was generated later than the rod calibration. Therefore, the world-scaling creation timestamp is not treated as a validity boundary. Instead, ``effective_from`` in ``calibration_timeline.json`` is defined by the corresponding rod-calibration timestamp.

    :param bundle: Calibration bundle to validate.
    """

    for path in (
        bundle.camera_dir,
        bundle.ball_dir,
        bundle.rod_dir,
        bundle.world_scaling_dir,
    ):
        if not path.is_dir():
            raise FileNotFoundError(f"Calibration artifact directory not found: {path}")

    camera_meta = _load_json(bundle.camera_dir / "metadata.json")
    ball_meta = _load_json(bundle.ball_dir / "metadata.json")
    rod_meta = _load_json(bundle.rod_dir / "metadata.json")
    world_meta = _load_json(bundle.world_scaling_dir / "metadata.json")

    if camera_meta.get("calib_id") != bundle.camera_calib_id:
        raise ValueError(f"Camera calibration ID does not match its metadata.")

    if rod_meta.get("camera_calib_id") != bundle.camera_calib_id:
        raise ValueError(f"Rod calibration {bundle.rod_calib_id} references another camera calibration.")

    if ball_meta.get("camera_calib_id") != bundle.camera_calib_id:
        raise ValueError(f"Ball calibration {bundle.ball_calib_id} references another camera calibration.")

    if world_meta.get("rod_calib_id") != bundle.rod_calib_id:
        raise ValueError(f"World scaling {bundle.world_scaling_id} references another rod calibration.")

    if world_meta.get("ball_calib_id") != bundle.ball_calib_id:
        raise ValueError(f"World scaling {bundle.world_scaling_id} references another ball calibration.")


def resolve_calibration_for_run(
    *,
    repo_root: Path,
    raw_metadata_path: Path,
    timeline_path: Path | None = None,
) -> CalibrationBundle:
    """
    Resolve the most recent calibration timeline entry valid at run start.

    The raw acquisition start timestamp is compared against the historical calibration timeline. The latest entry whose ``effective_from`` timestamp does not exceed the run start is selected and validated.

    :param repo_root: Repository root directory.
    :param raw_metadata_path: Path to the raw acquisition metadata file.
    :param timeline_path: Optional path to the historical calibration timeline. If omitted, the default registry path inside the repository is used.

    :return CalibrationBundle: Historically valid and cross-validated calibration bundle.
    """

    repo_root = Path(repo_root).resolve()
    raw_metadata_path = Path(raw_metadata_path).resolve()

    if timeline_path is None:
        timeline_path = (repo_root / "artifacts" / "registry" / "calibration_timeline.json")

    timeline_path = Path(timeline_path).resolve()

    raw_metadata = _load_json(raw_metadata_path)

    run_started_at = _parse_iso(raw_metadata["processing"]["started_at"],label="RAW processing.started_at")

    timeline = _load_json(timeline_path)

    entries = timeline.get("entries")

    if not isinstance(entries,list) or not entries:
        raise ValueError(f"No calibration entries found in: {timeline_path}")

    valid_entries = []

    for entry in entries:
        if not isinstance(entry,dict):
            raise ValueError(f"Invalid calibration timeline entry: {entry!r}")

        effective_from = _parse_iso(entry["effective_from"],label="calibration effective_from")

        if effective_from <= run_started_at:
            valid_entries.append((effective_from,entry))

    if not valid_entries:
        raise ValueError(f"No historical calibration is valid for run start {run_started_at.isoformat()}.")

    effective_from, selected = max(valid_entries,key=lambda item:item[0])

    camera_id = str(selected["camera_calib_id"])
    ball_id = str(selected["ball_calib_id"])
    rod_id = str(selected["rod_calib_id"])
    world_id = str(selected["world_scaling_id"])

    bundle = CalibrationBundle(effective_from=effective_from,
                               camera_calib_id=camera_id,
                               ball_calib_id=ball_id,
                               rod_calib_id=rod_id,
                               world_scaling_id=world_id,
                               camera_dir=(repo_root / "artifacts" / "calibrations" / camera_id),
                               ball_dir=(repo_root / "artifacts" / "calibrations" / ball_id),
                               rod_dir=(repo_root / "artifacts" / "calibrations" / rod_id),
                               world_scaling_dir=(repo_root / "artifacts" / "world_scaling" / world_id),
                               timeline_path=timeline_path,
    )

    _validate_bundle(bundle)

    return bundle