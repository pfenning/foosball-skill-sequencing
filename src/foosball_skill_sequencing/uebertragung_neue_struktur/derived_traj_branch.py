#!/usr/bin/env python3
"""
Übertragungsskript für TRAJECTORY und FILTERED.

Quelle, beispielhaft:

    3_derived-from-recording/
    └── 1_ss_untrimmed/
        └── session_2026-02-12_untrimmed/
            ├── ss_derivation_v-03/
            │   └── skill_001/
            │       └── <run_id>/
            │           ├── rod_cv_logs/
            │           ├── <run_id>_ball_detection.csv
            │           ├── <run_id>_state_space_EXTENDED_UNFILTERED.csv
            │           └── <run_id>_state_space_FILTERED.csv
            └── metadata_state-space.yaml

Ziel, beispielhaft:

    data-root/
    └── derived/
        └── trajectory/
            └── skill_001/
                └── <run_id>/
                    ├── <run_id>_trajectory.csv
                    ├── <run_id>_filtered.csv
                    ├── <run_id>_trajectory.meta.json
                    ├── <run_id>_filtered.meta.json
                    └── artifacts/
                        ├── state_detection/
                        │   ├── <run_id>_bar_1_b_cv_log.csv
                        │   ├── ...
                        │   └── <run_id>_ball_det.csv
                        └── in_session_qc/
                            └── rod_cv_plots/

Wichtig:
- CSV-Dateien werden ausschließlich kopiert, nicht inhaltlich verändert.
- Die Metadaten werden neu erzeugt.
- Die hierarchy_id wird primär aus documentation/skill_library.json gelesen.
  Der letzte Code wird für die Ebenen ersetzt:
      trajectory: 01_01_004_007_00 -> 01_01_004_007_02
      filtered:   01_01_004_007_00 -> 01_01_004_007_03
- artifacts/in_session_qc/ wird angelegt, bleibt aber leer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# -----------------------------------------------------------------------------
# Projektnahe Konstanten
# -----------------------------------------------------------------------------

DATASET_NAME = "foosball_skill_dataset"
TRAJECTORY_LEVEL = "trajectory"
FILTERED_LEVEL = "filtered"
TRAJECTORY_LEVEL_CODE = "02"
FILTERED_LEVEL_CODE = "03"
DEFAULT_DATASET_INDEX = 1
DEFAULT_SESSION_INDEX = 1

DEFAULT_MARKERS_USED = [
    "pattern_rotation_final_print.svg",
    "pattern_translation_final_print.svg",
]

DEFAULT_BALL_MODEL = "Yolo11n_V3_improved.pt"

DEFAULT_CALIBRATIONS = {
    "frame_calib_id": "calib_2026-02-12T11-07-10Z_homography_manual_legacy",
    "rod_calib_id": "calib_rods_2026-04-18_17-06-31",
    "ball_calib_id": "calib_ball_2026-04-20_11-55-10_camera",
    "world_scaling_id": "world_scaling_2026-04-20_14-43-34",
}

DEFAULT_FILTER_PARAMETERS = {
    "kalman_filter": {
        "eta": 10000.0,
        "var": 1.0,
    },
    "savitzky_golay": {
        "window_length": 17,
        "poly_order": 4,
    },
}


# -----------------------------------------------------------------------------
# Datenstrukturen
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TransferConfig:
    source_root: Path
    target_trajectory_root: Path
    skill_catalog_path: Path | None
    dataset_index: int
    session_index: int
    overwrite: bool
    dry_run: bool
    require_catalog_match: bool

    @property
    def dataset_root(self) -> Path:
        # Erwartet: <data-root>/derived/trajectory
        return self.target_trajectory_root.parents[1]


@dataclass(frozen=True)
class RunDiscovery:
    skill_id: str
    skill_index: int
    run_id: str
    run_index_within_skill: int
    catalog_hierarchy_id: str | None
    run_source: Path
    ss_derivation_source: Path
    session_source: Path
    session_metadata_path: Path | None


@dataclass(frozen=True)
class CsvProfile:
    delimiter: str
    encoding: str
    header: list[str]
    rows: list[list[str]]
    num_rows: int
    num_columns: int
    fields: list[dict[str, Any]]
    missing_by_column: dict[str, int]


# -----------------------------------------------------------------------------
# Allgemeine Hilfsfunktionen
# -----------------------------------------------------------------------------

def resolve_trajectory_root(target: Path) -> Path:
    """
    Erlaubt mehrere Zielvarianten:
    - --target .../derived/trajectory
    - --target .../derived
    - --target .../data-root
    """
    target = target.resolve()
    if target.name == "trajectory":
        return target
    if target.name == "derived":
        return target / "trajectory"
    return target / "derived" / "trajectory"


def extract_first_int(text: str, default: int = 0) -> int:
    match = re.search(r"([0-9]+)", text)
    return int(match.group(1)) if match else default


def is_skill_dir(path: Path) -> bool:
    return path.is_dir() and re.fullmatch(r"skill_[0-9]+", path.name) is not None


def ensure_directory(path: Path, dry_run: bool) -> None:
    if dry_run:
        return
    path.mkdir(parents=True, exist_ok=True)


def metadata_path_for(path: Path, cfg: TransferConfig) -> str:
    rel = path.resolve().relative_to(cfg.dataset_root.resolve())
    return f"{DATASET_NAME}/{rel.as_posix()}"


def artifact_relative_path(path: Path, run_target: Path) -> str:
    return path.resolve().relative_to(run_target.resolve()).as_posix()


def copy_file(src: Path, dst: Path, cfg: TransferConfig) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Quelldatei fehlt: {src}")

    src_size = src.stat().st_size
    if dst.exists():
        dst_size = dst.stat().st_size
        if src_size == dst_size:
            return
        if not cfg.overwrite:
            raise FileExistsError(
                f"Zieldatei existiert bereits und unterscheidet sich in der Größe: {dst}. "
                "Nutze --overwrite, falls sie ersetzt werden soll."
            )

    ensure_directory(dst.parent, cfg.dry_run)
    if cfg.dry_run:
        print(f"[dry-run] copy {src} -> {dst}")
        return
    shutil.copyfile(src, dst)


def copy_directory_flat(src_dir: Path, dst_dir: Path, cfg: TransferConfig) -> list[Path]:
    """Kopiert Dateien aus einem Ordner flach in den Zielordner. Unterordner werden ignoriert."""
    copied: list[Path] = []
    if not src_dir.exists():
        return copied
    ensure_directory(dst_dir, cfg.dry_run)
    for src in sorted([p for p in src_dir.iterdir() if p.is_file()], key=lambda p: p.name):
        dst = dst_dir / src.name
        copy_file(src, dst, cfg)
        copied.append(dst)
    return copied


def write_json(path: Path, data: dict[str, Any], cfg: TransferConfig) -> None:
    if path.exists() and not cfg.overwrite:
        raise FileExistsError(f"Metadatendatei existiert bereits: {path}. Nutze --overwrite zum Ersetzen.")
    ensure_directory(path.parent, cfg.dry_run)
    if cfg.dry_run:
        print(f"[dry-run] write metadata {path}")
        return
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def load_yaml_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}

    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        # Minimaler Fallback: flache key-value-Paare. Für verschachtelte YAML-Dateien
        # sollte PyYAML installiert sein.
        data: dict[str, Any] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*([A-Za-z0-9_.-]+):\s*(.*?)\s*$", line)
            if not match:
                continue
            key, value = match.group(1), match.group(2)
            data[key] = parse_scalar(value)
        return data


def parse_scalar(value: str) -> Any:
    value = value.strip()
    if value in {"", "None", "null", "Null"}:
        return None
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value.strip('"\'')


def deep_find(data: Any, key_candidates: list[str]) -> Any:
    if isinstance(data, dict):
        for key in key_candidates:
            if key in data:
                return data[key]
        for value in data.values():
            found = deep_find(value, key_candidates)
            if found is not None:
                return found
    elif isinstance(data, list):
        for item in data:
            found = deep_find(item, key_candidates)
            if found is not None:
                return found
    return None


def as_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if isinstance(value, float) and not value.is_integer():
            return None
        return int(value)
    except (TypeError, ValueError):
        return None


def as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


# -----------------------------------------------------------------------------
# Skill-Katalog
# -----------------------------------------------------------------------------

def resolve_skill_catalog_path(cfg: TransferConfig) -> Path | None:
    if cfg.skill_catalog_path is not None:
        return cfg.skill_catalog_path.resolve()

    documentation_dir = cfg.dataset_root / "documentation"
    candidates = [
        documentation_dir / "skill_library.json",
        documentation_dir / "skill_catalog.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def load_skill_catalog_lookup(catalog_path: Path | None) -> dict[tuple[str, str], dict[str, Any]]:
    if catalog_path is None:
        return {}

    catalog = load_json_if_exists(catalog_path)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}

    for skill_entry in catalog.get("skill_catalog", []):
        if not isinstance(skill_entry, dict):
            continue
        skill_id = skill_entry.get("id")
        if not isinstance(skill_id, str):
            continue
        for run_entry in skill_entry.get("recorded_runs", []):
            if not isinstance(run_entry, dict):
                continue
            run_id = run_entry.get("run_id")
            if isinstance(run_id, str):
                lookup[(skill_id, run_id)] = run_entry

    return lookup


# -----------------------------------------------------------------------------
# CSV-Profiling
# -----------------------------------------------------------------------------

def detect_csv_dialect(path: Path) -> tuple[str, str]:
    encoding = "utf-8-sig"
    with path.open("r", encoding=encoding, newline="") as f:
        sample = f.read(4096)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        return dialect.delimiter, encoding
    except csv.Error:
        return ",", encoding


def read_csv(path: Path, delimiter: str, encoding: str) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding=encoding, newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        rows = list(reader)
    if not rows:
        return [], []
    return rows[0], rows[1:]


def is_missing(value: str) -> bool:
    stripped = value.strip()
    return stripped == "" or stripped.lower() in {"nan", "none", "null", "na"}


def infer_datatype(values: list[str]) -> str:
    cleaned = [v.strip() for v in values if not is_missing(v)]
    if not cleaned:
        return "string"

    all_int = True
    all_float = True
    for value in cleaned:
        try:
            int(value)
        except ValueError:
            all_int = False
        try:
            float(value)
        except ValueError:
            all_float = False

    if all_int:
        return "integer"
    if all_float:
        return "number"
    return "string"


def infer_unit_from_name(column_name: str) -> str | None:
    name = column_name.lower()
    if name.endswith("_m") or "_m_" in name:
        return "m"
    if name.endswith("_mm") or "_mm_" in name:
        return "mm"
    if name.endswith("_rad") or "_rad_" in name:
        return "rad"
    if name.endswith("_deg") or "_deg_" in name:
        return "deg"
    if name.endswith("_s") or name in {"t", "time"}:
        return "s"
    if name.endswith("_ns"):
        return "ns"
    if "velocity" in name and "rad" in name:
        return "rad/s"
    if "velocity" in name and "m" in name:
        return "m/s"
    if "acceleration" in name and "rad" in name:
        return "rad/s^2"
    if "acceleration" in name and "m" in name:
        return "m/s^2"
    return None


def build_fields(header: list[str], rows: list[list[str]]) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = []
    for idx, column in enumerate(header):
        values = [row[idx] for row in rows if idx < len(row)]
        fields.append(
            {
                "name": column,
                "datatype": infer_datatype(values),
                "unit": infer_unit_from_name(column),
                "description": "",
            }
        )
    return fields


def profile_csv(path: Path) -> CsvProfile:
    delimiter, encoding = detect_csv_dialect(path)
    header, rows = read_csv(path, delimiter, encoding)
    missing_by_column: dict[str, int] = {}

    for idx, column in enumerate(header):
        missing_by_column[column] = sum(
            1
            for row in rows
            if idx >= len(row) or is_missing(row[idx])
        )

    return CsvProfile(
        delimiter=delimiter,
        encoding=encoding,
        header=header,
        rows=rows,
        num_rows=len(rows),
        num_columns=len(header),
        fields=build_fields(header, rows),
        missing_by_column=missing_by_column,
    )


def relevant_state_columns(header: list[str]) -> list[str]:
    excluded_exact = {
        "frame",
        "frame_id",
        "frame_idx",
        "frame_index",
        "index",
        "timestamp",
        "timestamp_s",
        "time",
        "time_s",
        "t",
        "delta_cam_ns",
        "chunk_id",
        "index_in_chunk",
    }
    return [col for col in header if col.lower() not in excluded_exact]


def columns_with_suffix(header: list[str], suffix: str) -> list[str]:
    """Wählt Spalten strikt anhand des datenverarbeitungsbezogenen Suffixes aus."""
    return [col for col in header if col.endswith(suffix)]


def columns_matching(header: list[str], include_terms: list[str], exclude_terms: list[str] | None = None) -> list[str]:
    exclude_terms = exclude_terms or []
    matched: list[str] = []
    for column in header:
        name = column.lower()
        if any(term in name for term in include_terms) and not any(term in name for term in exclude_terms):
            matched.append(column)
    return matched


def count_rows_with_any_missing(profile: CsvProfile, columns: list[str]) -> int | None:
    if not columns:
        return None
    column_indices = [profile.header.index(col) for col in columns if col in profile.header]
    if not column_indices:
        return None
    count = 0
    for row in profile.rows:
        if any(idx >= len(row) or is_missing(row[idx]) for idx in column_indices):
            count += 1
    return count


def count_missing_values(profile: CsvProfile, columns: list[str]) -> int:
    indices = [profile.header.index(col) for col in columns if col in profile.header]
    total = 0
    for row in profile.rows:
        for idx in indices:
            if idx >= len(row) or is_missing(row[idx]):
                total += 1
    return total


# -----------------------------------------------------------------------------
# Source Discovery
# -----------------------------------------------------------------------------

def has_required_run_files(run_dir: Path) -> bool:
    run_id = run_dir.name
    return (
        run_dir.is_dir()
        and (run_dir / f"{run_id}_state_space_EXTENDED_UNFILTERED.csv").is_file()
        and (run_dir / f"{run_id}_state_space_FILTERED.csv").is_file()
    )


def source_has_skill_dirs(path: Path) -> bool:
    return path.is_dir() and any(is_skill_dir(child) for child in path.iterdir())


def resolve_ss_derivation_sources(source_root: Path) -> list[tuple[Path, Path]]:
    """
    Findet ss_derivation_v-xx-Ordner und zugehörige Session-Ordner.

    Erlaubte Eingaben:
    - direkter Pfad auf ss_derivation_v-03
    - Pfad auf session_2026-02-12_untrimmed
    - Pfad auf 1_ss_untrimmed
    - Pfad auf 3_derived-from-recording
    """
    source_root = source_root.resolve()

    if source_has_skill_dirs(source_root) and source_root.name.startswith("ss_derivation"):
        return [(source_root, source_root.parent)]

    sources: list[tuple[Path, Path]] = []

    if source_root.exists():
        for candidate in source_root.rglob("ss_derivation_v-*"):
            if source_has_skill_dirs(candidate):
                sources.append((candidate, candidate.parent))

    return sorted(set(sources), key=lambda pair: pair[0].as_posix())


def find_session_metadata(session_source: Path, ss_derivation_source: Path) -> Path | None:
    candidates = [
        session_source / "metadata_state-space.yaml",
        ss_derivation_source / "metadata_state-space.yaml",
        session_source.parent / "metadata_state-space.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    found = list(session_source.glob("metadata_state-space*.yaml"))
    if found:
        return sorted(found, key=lambda p: p.name)[0]
    return None


def discover_runs(
    source_root: Path,
    catalog_lookup: dict[tuple[str, str], dict[str, Any]],
    require_catalog_match: bool,
) -> list[RunDiscovery]:
    discoveries: list[RunDiscovery] = []
    ss_sources = resolve_ss_derivation_sources(source_root)

    for ss_derivation_source, session_source in ss_sources:
        session_metadata_path = find_session_metadata(session_source, ss_derivation_source)
        skill_dirs = sorted([p for p in ss_derivation_source.iterdir() if is_skill_dir(p)], key=lambda p: p.name)

        for skill_dir in skill_dirs:
            skill_id = skill_dir.name
            skill_index = extract_first_int(skill_id)
            run_dirs = sorted([p for p in skill_dir.iterdir() if has_required_run_files(p)], key=lambda p: p.name)

            for fallback_index, run_dir in enumerate(run_dirs, start=1):
                run_id = run_dir.name
                catalog_entry = catalog_lookup.get((skill_id, run_id), {})

                if require_catalog_match and catalog_lookup and not catalog_entry:
                    print(f"Überspringe nicht im Skill-Katalog gelisteten Run: {skill_id}/{run_id}")
                    continue

                run_index = as_int_or_none(catalog_entry.get("run_index_within_skill"))
                if run_index is None:
                    run_index = fallback_index

                catalog_hierarchy_id = catalog_entry.get("hierarchy_id")
                if not isinstance(catalog_hierarchy_id, str):
                    catalog_hierarchy_id = None

                discoveries.append(
                    RunDiscovery(
                        skill_id=skill_id,
                        skill_index=skill_index,
                        run_id=run_id,
                        run_index_within_skill=run_index,
                        catalog_hierarchy_id=catalog_hierarchy_id,
                        run_source=run_dir,
                        ss_derivation_source=ss_derivation_source,
                        session_source=session_source,
                        session_metadata_path=session_metadata_path,
                    )
                )

    return discoveries


# -----------------------------------------------------------------------------
# Parameter- und Metadatenableitung
# -----------------------------------------------------------------------------

def hierarchy_id_for(discovery: RunDiscovery, cfg: TransferConfig, level_code: str) -> str:
    if discovery.catalog_hierarchy_id:
        parts = discovery.catalog_hierarchy_id.split("_")
        if len(parts) == 5:
            parts[-1] = level_code
            return "_".join(parts)

    return (
        f"{cfg.dataset_index:02d}_"
        f"{cfg.session_index:02d}_"
        f"{discovery.skill_index:03d}_"
        f"{discovery.run_index_within_skill:03d}_"
        f"{level_code}"
    )


def infer_session_id(discovery: RunDiscovery) -> str | None:
    match = re.search(r"session_[0-9]{4}-[0-9]{2}-[0-9]{2}", discovery.session_source.name)
    return match.group(0) if match else None


def get_calibrations(session_metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Dokumentiert die für die State-Space-Erzeugung verwendeten Kalibrierungen.

    Quelle: metadata_state-space.yaml, v-03 / calibration-ids_used.
    Die Werte werden hier explizit gesetzt, damit sie unabhängig von YAML-Sonderzeichen
    oder Schachtelung zuverlässig in trajectory.meta.json geschrieben werden.
    """
    return {
        "frame_calib_id": "calib_2026-02-12T11-07-10Z_homography_manual_legacy",
        "rod_calib_id": "calib_rods_2026-04-18_17-06-31",
        "ball_calib_id": "calib_ball_2026-04-20_11-55-10_camera",
        "world_scaling_id": "world_scaling_2026-04-20_14-43-34",
    }


def get_ball_model(session_metadata: dict[str, Any]) -> str:
    model = deep_find(session_metadata, ["model_used", "ball_model", "yolo_model", "weights", "model_path"])
    if isinstance(model, str) and model:
        return Path(model).name
    return DEFAULT_BALL_MODEL


def get_filter_parameters(session_metadata: dict[str, Any]) -> dict[str, Any]:
    eta = as_float_or_none(deep_find(session_metadata, ["eta", "kalman_eta"]))
    var = as_float_or_none(deep_find(session_metadata, ["var", "variance", "kalman_var"]))
    window_length = as_int_or_none(deep_find(session_metadata, ["window_length", "savgol_window_length", "window"]));
    poly_order = as_int_or_none(deep_find(session_metadata, ["poly_order", "polyorder", "savgol_poly_order", "polynomial_order"]))

    return {
        "kalman_filter": {
            "eta": eta if eta is not None else DEFAULT_FILTER_PARAMETERS["kalman_filter"]["eta"],
            "var": var if var is not None else DEFAULT_FILTER_PARAMETERS["kalman_filter"]["var"],
        },
        "savitzky_golay": {
            "window_length": window_length if window_length is not None else DEFAULT_FILTER_PARAMETERS["savitzky_golay"]["window_length"],
            "poly_order": poly_order if poly_order is not None else DEFAULT_FILTER_PARAMETERS["savitzky_golay"]["poly_order"],
        },
    }


def build_file_entry(csv_path: Path, profile: CsvProfile, cfg: TransferConfig, role: str, description: str) -> dict[str, Any]:
    return {
        "name": csv_path.stem,
        "path": metadata_path_for(csv_path, cfg),
        "file_format": "csv",
        "role": role,
        "description": description,
        "csv_dialect": {
            "delimiter": profile.delimiter,
            "encoding": profile.encoding,
            "header": True,
            "decimal_separator": ".",
        },
        "shape": {
            "rows": profile.num_rows,
            "columns": profile.num_columns,
        },
        "fields": profile.fields,
    }


def build_rod_intermediate_steps(run_id: str, rod_log_targets: list[Path], run_target: Path) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for path in sorted(rod_log_targets, key=lambda p: p.name):
        name = path.name
        bar_match = re.search(r"bar_[0-9]+_[bw]", name)
        bar_label = bar_match.group(0) if bar_match else "rod"
        steps.append(
            {
                "name": name,
                "path": artifact_relative_path(path.parent, run_target) + "/",
                "stored": True,
                "role": "intermediate_detection_log",
                "description": f"Intermediate {bar_label} detection of translation and rotation.",
            }
        )
    return steps


def build_ball_intermediate_step(ball_det_target: Path | None, run_target: Path) -> list[dict[str, Any]]:
    if ball_det_target is None:
        return []
    return [
        {
            "name": ball_det_target.name,
            "path": artifact_relative_path(ball_det_target.parent, run_target) + "/",
            "stored": True,
            "role": "intermediate_detection_log",
            "description": "Intermediate ball-position detection.",
        }
    ]


def build_trajectory_parameters(
    run_id: str,
    run_target: Path,
    rod_log_targets: list[Path],
    ball_det_target: Path | None,
    session_metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "methods_used": [
            {
                "rod_detection": {
                    "markers_used": DEFAULT_MARKERS_USED,
                    "intermediate_steps": build_rod_intermediate_steps(run_id, rod_log_targets, run_target),
                }
            },
            {
                "ball_detection": {
                    "model_used": get_ball_model(session_metadata),
                    "intermediate_steps": build_ball_intermediate_step(ball_det_target, run_target),
                }
            },
        ]
    }


def build_trajectory_quality(profile: CsvProfile) -> dict[str, Any]:
    translation_columns = columns_matching(
        profile.header,
        include_terms=["translation", "trans", "rod"],
        exclude_terms=["velocity", "acceleration", "rot", "rotation"],
    )
    rotation_columns = columns_matching(
        profile.header,
        include_terms=["rotation", "rot", "angle"],
        exclude_terms=["velocity", "acceleration"],
    )
    ball_columns = columns_matching(
        profile.header,
        include_terms=["ball"],
        exclude_terms=["velocity", "acceleration"],
    )

    translation_missed = count_rows_with_any_missing(profile, translation_columns)
    rotation_missed = count_rows_with_any_missing(profile, rotation_columns)
    ball_missed = count_rows_with_any_missing(profile, ball_columns)

    evaluable = any(value is not None for value in [translation_missed, rotation_missed, ball_missed])

    return {
        "status": "passed" if evaluable else "not_evaluated",
        "score": None,
        "metrics": [
            {
                "name": "num_frames_total",
                "value": profile.num_rows,
                "unit": "frames",
                "description": "Total number of frames considered.",
            },
            {
                "name": "num_frames_translation_detection_missed",
                "value": translation_missed,
                "unit": "frames",
                "description": "Number of frames with one or more rod-detections missing.",
            },
            {
                "name": "num_frames_rotation_detection_missed",
                "value": rotation_missed,
                "unit": "1",
                "description": "Number of frames with one or more rod-detections missing.",
            },
            {
                "name": "num_frames_ball_detection_missed",
                "value": ball_missed,
                "unit": "1",
                "description": "Number of frames with no ball detection.",
            },
        ],
        "exclusion_reason": None,
        "notes": None,
    }


def build_filtered_parameters(filtered_profile: CsvProfile, session_metadata: dict[str, Any]) -> dict[str, Any]:
    filter_params = get_filter_parameters(session_metadata)

    # Wichtig: Die Verarbeitungsschritte beziehen sich nicht auf alle Zustandsraumspalten,
    # sondern auf strikt unterschiedliche Suffix-Gruppen.
    kalman_applied_to = columns_with_suffix(filtered_profile.header, "_unfiltered")
    savgol_applied_to = columns_with_suffix(filtered_profile.header, "_kf")
    derivation_applied_to = columns_with_suffix(filtered_profile.header, "_filtered")

    return {
        "methods_used": [
            {
                "kalman_filter": {
                    "parameters": filter_params["kalman_filter"],
                    "applied_to": kalman_applied_to,
                    "function": "Filling in missing detection values using the predictive properties of the Kalman filter. Applied only to columns ending with _unfiltered.",
                }
            },
            {
                "savitzky_golay": {
                    "parameters": filter_params["savitzky_golay"],
                    "applied_to": savgol_applied_to,
                    "function": "Trajectory smoothing to reduce noise and measurement artifacts. Applied only to columns ending with _kf.",
                }
            },
            {
                "time_derivation": {
                    "timebase_used": "delta_cam_ns",
                    "applied_to": derivation_applied_to,
                    "function": "Numerical time derivation applied only to columns ending with _filtered.",
                }
            },
        ],
        "notes": "The ball filtering was cut off as soon as the ball was inside the goal to stop the kalman filter from continuing to predict.",
    }


def build_filtered_quality(input_profile: CsvProfile, output_profile: CsvProfile) -> dict[str, Any]:
    return {
        "status": "passed" if output_profile.num_rows > 0 else "not_evaluated",
        "score": None,
        "metrics": [
            {
                "name": "num_input_samples",
                "value": input_profile.num_rows,
                "unit": "samples",
                "description": "Number of trajectory samples before filtering.",
            },
            {
                "name": "num_output_samples",
                "value": output_profile.num_rows,
                "unit": "samples",
                "description": "Number of trajectory samples after filtering.",
            },
        ],
        "exclusion_reason": None,
        "notes": None,
    }


# -----------------------------------------------------------------------------
# Metadatenbau
# -----------------------------------------------------------------------------

def build_base_metadata(
    discovery: RunDiscovery,
    level: str,
    level_code: str,
    cfg: TransferConfig,
) -> dict[str, Any]:
    return {
        "schema_name": "run_processing_level_metadata",
        "schema_version": "1.0.0",
        "hierarchy_id": hierarchy_id_for(discovery, cfg, level_code),
        "hierarchy": {
            "dataset": DATASET_NAME,
            "session": infer_session_id(discovery),
            "skill": discovery.skill_id,
            "run": discovery.run_id,
            "processing_level": level,
        },
        "status": "available",
    }


def build_trajectory_metadata(
    discovery: RunDiscovery,
    trajectory_csv_target: Path,
    trajectory_profile: CsvProfile,
    rod_log_targets: list[Path],
    ball_det_target: Path | None,
    session_metadata: dict[str, Any],
    cfg: TransferConfig,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    run_target = trajectory_csv_target.parent

    metadata = build_base_metadata(discovery, TRAJECTORY_LEVEL, TRAJECTORY_LEVEL_CODE, cfg)
    metadata.update(
        {
            "files": [
                build_file_entry(
                    trajectory_csv_target,
                    trajectory_profile,
                    cfg,
                    role="Trajectory creation in state space",
                    description=(
                        "Combines rod and ball detection. Converts the detections into the world coordinate system. "
                        "Forms the observable state space of the recording."
                    ),
                )
            ],
            "derived_from": [
                {
                    "relation": "wasDerivedFrom",
                    "processing_level": "raw",
                    "metadata_path": f"{DATASET_NAME}/demonstration/{infer_session_id(discovery)}/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_raw.meta.json",
                    "data_path": f"{DATASET_NAME}/demonstration/{infer_session_id(discovery)}/{discovery.skill_id}/{discovery.run_id}/",
                    "description": "The state-space trajectory was derived from raw frame chunks and frame-level timing information.",
                }
            ],
            "processing": {
                "activity_type": "trajectory_building",
                "stage": "trajectory",
                "started_at": None,
                "ended_at": None,
                "executed_by": {
                    "name": "Inga Pfenning",
                    "role": "data_processor",
                },
                "software": [
                    {
                        "repository": "foosball-skill-sequencing",
                        "commit": None,
                    }
                ],
                "parameters": build_trajectory_parameters(
                    discovery.run_id,
                    run_target,
                    rod_log_targets,
                    ball_det_target,
                    session_metadata,
                ),
            },
            "calibrations_used": get_calibrations(session_metadata),
            "quality": build_trajectory_quality(trajectory_profile),
            "notes": f"Metadata generated during structural transfer from legacy state-space layout. Generated at {created_at}.",
        }
    )
    return metadata


def build_filtered_metadata(
    discovery: RunDiscovery,
    filtered_csv_target: Path,
    trajectory_profile: CsvProfile,
    filtered_profile: CsvProfile,
    session_metadata: dict[str, Any],
    cfg: TransferConfig,
) -> dict[str, Any]:
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    metadata = build_base_metadata(discovery, FILTERED_LEVEL, FILTERED_LEVEL_CODE, cfg)
    metadata.update(
        {
            "files": [
                build_file_entry(
                    filtered_csv_target,
                    filtered_profile,
                    cfg,
                    role="Trajectory smoothing and derivations",
                    description=(
                        "Fills empty detection fields. Smooths the resulting skill trajectory. "
                        "Provides the time derivatives of the rods and the ball."
                    ),
                )
            ],
            "derived_from": [
                {
                    "relation": "wasDerivedFrom",
                    "processing_level": "trajectory",
                    "metadata_path": f"{DATASET_NAME}/derived/trajectory/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_trajectory.meta.json",
                    "data_path": f"{DATASET_NAME}/derived/trajectory/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_trajectory.csv",
                    "description": "The filtered trajectory was derived from the unfiltered state-space trajectory.",
                }
            ],
            "processing": {
                "activity_type": "trajectory_filtering",
                "stage": "filtered",
                "started_at": None,
                "ended_at": None,
                "executed_by": {
                    "name": "Inga Pfenning",
                    "role": "data_processor",
                },
                "software": [
                    {
                        "repository": "foosball-skill-sequencing",
                        "commit": None,
                    }
                ],
                "parameters": build_filtered_parameters(filtered_profile, session_metadata),
            },
            "quality": build_filtered_quality(trajectory_profile, filtered_profile),
            "notes": f"Metadata generated during structural transfer from legacy filtered trajectory layout. Generated at {created_at}.",
        }
    )
    return metadata


# -----------------------------------------------------------------------------
# Transfer
# -----------------------------------------------------------------------------

def transfer_run(discovery: RunDiscovery, cfg: TransferConfig) -> None:
    run_id = discovery.run_id
    run_source = discovery.run_source
    run_target = cfg.target_trajectory_root / discovery.skill_id / run_id

    trajectory_src = run_source / f"{run_id}_state_space_EXTENDED_UNFILTERED.csv"
    filtered_src = run_source / f"{run_id}_state_space_FILTERED.csv"
    ball_det_src = run_source / f"{run_id}_ball_detection.csv"
    rod_logs_src = run_source / "rod_cv_logs"

    trajectory_target = run_target / f"{run_id}_trajectory.csv"
    filtered_target = run_target / f"{run_id}_filtered.csv"
    trajectory_meta_target = run_target / f"{run_id}_trajectory.meta.json"
    filtered_meta_target = run_target / f"{run_id}_filtered.meta.json"

    state_detection_target = run_target / "artifacts" / "state_detection"
    in_session_qc_target = run_target / "artifacts" / "in_session_qc"
    rod_cv_plots_target = in_session_qc_target / "rod_cv_plots"

    # Leere QC-Zielordner explizit anlegen.
    ensure_directory(rod_cv_plots_target, cfg.dry_run)

    # Datenobjekte kopieren, nicht verändern.
    copy_file(trajectory_src, trajectory_target, cfg)
    copy_file(filtered_src, filtered_target, cfg)

    # Artefakte kopieren.
    rod_log_targets = copy_directory_flat(rod_logs_src, state_detection_target, cfg)

    ball_det_target: Path | None = None
    if ball_det_src.exists():
        ball_det_target = state_detection_target / f"{run_id}_ball_det.csv"
        copy_file(ball_det_src, ball_det_target, cfg)

    # Profiling auf den Zielobjekten, damit die Metadaten die übertragenen Dateien beschreiben.
    trajectory_profile = profile_csv(trajectory_target if not cfg.dry_run else trajectory_src)
    filtered_profile = profile_csv(filtered_target if not cfg.dry_run else filtered_src)
    session_metadata = load_yaml_if_exists(discovery.session_metadata_path)

    trajectory_metadata = build_trajectory_metadata(
        discovery=discovery,
        trajectory_csv_target=trajectory_target,
        trajectory_profile=trajectory_profile,
        rod_log_targets=rod_log_targets,
        ball_det_target=ball_det_target,
        session_metadata=session_metadata,
        cfg=cfg,
    )
    filtered_metadata = build_filtered_metadata(
        discovery=discovery,
        filtered_csv_target=filtered_target,
        trajectory_profile=trajectory_profile,
        filtered_profile=filtered_profile,
        session_metadata=session_metadata,
        cfg=cfg,
    )

    write_json(trajectory_meta_target, trajectory_metadata, cfg)
    write_json(filtered_meta_target, filtered_metadata, cfg)


def transfer_all(cfg: TransferConfig) -> None:
    if not cfg.source_root.exists():
        raise FileNotFoundError(f"Quellwurzel existiert nicht: {cfg.source_root}")

    ensure_directory(cfg.target_trajectory_root, cfg.dry_run)

    catalog_path = resolve_skill_catalog_path(cfg)
    if catalog_path is not None:
        print(f"Nutze Skill-Katalog für Run-Indizierung: {catalog_path}")
    else:
        print("Warnung: Kein Skill-Katalog gefunden. Fallback-Indizierung wird verwendet.")

    catalog_lookup = load_skill_catalog_lookup(catalog_path)
    discoveries = discover_runs(cfg.source_root, catalog_lookup, cfg.require_catalog_match)

    # Falls die Quellwurzel mehrere ss_derivation_v-* Treffer enthält, können dieselben
    # gültigen Runs mehrfach gefunden werden. Für die neue Datenstruktur darf jeder
    # skill/run-Schlüssel nur einmal übertragen werden.
    unique_discoveries: list[RunDiscovery] = []
    seen: set[tuple[str, str]] = set()
    for discovery in discoveries:
        key = (discovery.skill_id, discovery.run_id)
        if key in seen:
            print(f"Überspringe doppelt gefundenen Run: {discovery.skill_id}/{discovery.run_id}")
            continue
        seen.add(key)
        unique_discoveries.append(discovery)
    discoveries = unique_discoveries

    if not discoveries:
        print("Keine state-space Runs gefunden.")
        return

    print(f"Gefundene trajectory/filtered Runs: {len(discoveries)}")
    for i, discovery in enumerate(discoveries, start=1):
        print(f"[{i}/{len(discoveries)}] {discovery.skill_id}/{discovery.run_id}")
        transfer_run(discovery, cfg)

    print("Trajectory-/Filtered-Übertragung abgeschlossen.")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kopiert unfiltered trajectory und filtered state-space CSVs in derived/trajectory und erzeugt Metadaten."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help=(
            "Pfad zur Quelle. Erlaubt sind ss_derivation_v-03, session_..._untrimmed, "
            "1_ss_untrimmed oder 3_derived-from-recording."
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        type=Path,
        help=(
            "Zielpfad. Erlaubt sind data-root, data-root/derived oder data-root/derived/trajectory. "
            "Das Skript schreibt in derived/trajectory."
        ),
    )
    parser.add_argument(
        "--skill-catalog",
        type=Path,
        default=None,
        help=(
            "Optionaler Pfad zu documentation/skill_library.json oder documentation/skill_catalog.json. "
            "Wenn nicht gesetzt, sucht das Skript automatisch unter data-root/documentation/."
        ),
    )
    parser.add_argument(
        "--dataset-index",
        type=int,
        default=DEFAULT_DATASET_INDEX,
        help="Numerischer Dataset-Code für hierarchy_id. Standard: 1 -> 01",
    )
    parser.add_argument(
        "--session-index",
        type=int,
        default=DEFAULT_SESSION_INDEX,
        help="Numerischer Session-Code für hierarchy_id. Standard: 1 -> 01",
    )
    parser.add_argument(
        "--include-without-catalog-match",
        action="store_true",
        help=(
            "Überträgt auch Runs, die nicht im Skill-Katalog gelistet sind. "
            "Standardmäßig werden solche Runs übersprungen, sobald ein Katalog verfügbar ist."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ersetzt vorhandene Metadaten. Identische CSV-Dateien werden anhand der Dateigröße übersprungen.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Zeigt Operationen an, ohne Dateien zu schreiben oder zu kopieren.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TransferConfig(
        source_root=args.source.resolve(),
        target_trajectory_root=resolve_trajectory_root(args.target),
        skill_catalog_path=args.skill_catalog,
        dataset_index=args.dataset_index,
        session_index=args.session_index,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        require_catalog_match=not args.include_without_catalog_match,
    )
    transfer_all(cfg)


if __name__ == "__main__":
    main()
