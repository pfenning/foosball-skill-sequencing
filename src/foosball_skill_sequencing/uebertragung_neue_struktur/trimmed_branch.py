#!/usr/bin/env python3
"""
Übertragungsskript für die TRIMMED-Datenebene.

Quelle, beispielhaft:

    3_derived-from-recording/
    └── 2_demo_trimmed/
        └── session_2026-02-12_trimming_v-03/
            └── skill_001/
                ├── <run_id>_trimmed.csv
                └── ...

Ziel, beispielhaft:

    data-root/
    └── derived/
        └── representation/
            └── skill_001/
                └── <run_id>/
                    ├── <run_id>_trimmed.csv
                    └── <run_id>_trimmed.meta.json

Wichtig:
- Die CSV-Daten werden ausschließlich kopiert, nicht verändert.
- Die Metadaten werden neu erzeugt.
- Die hierarchy_id wird primär aus documentation/skill_library.json gelesen.
  Der letzte Code wird für die trimmed-Ebene auf 04 gesetzt:
      01_01_004_007_00 -> 01_01_004_007_04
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
PROCESSING_LEVEL = "trimmed"
PROCESSING_LEVEL_CODE = "04"
DEFAULT_DATASET_INDEX = 1
DEFAULT_SESSION_INDEX = 1

TRIMMING_CRITERION = (
    "As soon as the detected values deviated from the rest position by ±0.1 mm during translation of the rod used, "
    "and by ±1° during rotation, the last or first of the rest position are documented. "
    "The start and end indices define the used limits."
)


# -----------------------------------------------------------------------------
# Datenstrukturen
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TransferConfig:
    source_root: Path
    target_representation_root: Path
    skill_catalog_path: Path | None
    dataset_index: int
    session_index: int
    overwrite: bool
    dry_run: bool
    require_catalog_match: bool

    @property
    def dataset_root(self) -> Path:
        # Erwartet: <data-root>/derived/representation
        return self.target_representation_root.parents[1]


@dataclass(frozen=True)
class TrimmedDiscovery:
    skill_id: str
    skill_index: int
    run_id: str
    run_index_within_skill: int
    catalog_hierarchy_id: str | None
    csv_source: Path
    session_source: Path


@dataclass(frozen=True)
class CsvProfile:
    delimiter: str
    encoding: str
    header: list[str]
    rows: list[list[str]]
    num_rows: int
    num_columns: int
    fields: list[dict[str, Any]]
    start_frame_index: int | None
    end_frame_index: int | None
    start_time_s: float | None
    end_time_s: float | None
    duration_s: float | None


# -----------------------------------------------------------------------------
# Allgemeine Hilfsfunktionen
# -----------------------------------------------------------------------------

def resolve_representation_root(target: Path) -> Path:
    """
    Erlaubt mehrere Aufrufvarianten:
    - --target .../derived/representation
    - --target .../derived
    - --target .../data-root
    """
    target = target.resolve()
    if target.name == "representation":
        return target
    if target.name == "derived":
        return target / "representation"
    return target / "derived" / "representation"


def extract_first_int(text: str, default: int = 0) -> int:
    match = re.search(r"([0-9]+)", text)
    return int(match.group(1)) if match else default


def is_skill_dir(path: Path) -> bool:
    return path.is_dir() and re.fullmatch(r"skill_[0-9]+", path.name) is not None


def canonicalize_run_id_from_trimmed_csv(csv_path: Path) -> str:
    """Entfernt ausschließlich das datenebenenspezifische Suffix _trimmed aus dem Dateinamen."""
    stem = csv_path.stem
    if stem.endswith("_trimmed"):
        return stem[: -len("_trimmed")]
    return stem


def metadata_path_for(path: Path, cfg: TransferConfig) -> str:
    rel = path.resolve().relative_to(cfg.dataset_root.resolve())
    return f"{DATASET_NAME}/{rel.as_posix()}"


def ensure_directory(path: Path, dry_run: bool) -> None:
    if dry_run:
        return
    path.mkdir(parents=True, exist_ok=True)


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
    """Findet den validierten Skill-Katalog, falls kein Pfad explizit übergeben wurde."""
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
    """
    Baut ein Lookup aus dem validierten Skill-Katalog:
    (skill_id, run_id) -> recorded_run.

    Der Katalog ist die maßgebliche Quelle für hierarchy_id und run_index_within_skill,
    weil invalid Runs dort bereits ausgeschlossen sind, die ursprüngliche Nummerierung
    aber erhalten bleibt.
    """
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


def infer_datatype(values: list[str]) -> str:
    cleaned = [v.strip() for v in values if v.strip() != ""]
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
    if name.endswith("_m") or name in {"translation_m", "position_m"}:
        return "m"
    if name.endswith("_mm"):
        return "mm"
    if name.endswith("_rad") or "rotation_rad" in name:
        return "rad"
    if name.endswith("_deg") or "rotation_deg" in name:
        return "deg"
    if name.endswith("_s") or name in {"t", "time"}:
        return "s"
    if name.endswith("_ns"):
        return "ns"
    if "velocity" in name and "m" in name and "s" in name:
        return "m/s"
    if "acceleration" in name and "m" in name and "s" in name:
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


def find_column_index(header: list[str], candidates: list[str]) -> int | None:
    normalized = {name.lower().strip(): i for i, name in enumerate(header)}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    return None


def numeric_column_values(rows: list[list[str]], index: int) -> list[float]:
    values: list[float] = []
    for row in rows:
        if index < len(row):
            value = as_float_or_none(row[index])
            if value is not None:
                values.append(value)
    return values


def profile_trimmed_csv(path: Path) -> CsvProfile:
    delimiter, encoding = detect_csv_dialect(path)
    header, rows = read_csv(path, delimiter, encoding)

    num_rows = len(rows)
    num_columns = len(header)
    fields = build_fields(header, rows)

    frame_idx = find_column_index(
        header,
        [
            "frame_index",
            "frame_idx",
            "frame",
            "index",
            "sample_index",
            "sample",
        ],
    )
    time_idx = find_column_index(
        header,
        [
            "time_s",
            "timestamp_s",
            "t_s",
            "t",
            "time",
            "seconds",
        ],
    )

    start_frame_index = None
    end_frame_index = None
    if frame_idx is not None:
        frame_values = numeric_column_values(rows, frame_idx)
        int_values = [int(v) for v in frame_values if float(v).is_integer()]
        if int_values:
            start_frame_index = int_values[0]
            end_frame_index = int_values[-1]

    start_time_s = None
    end_time_s = None
    duration_s = None
    if time_idx is not None:
        time_values = numeric_column_values(rows, time_idx)
        if time_values:
            start_time_s = time_values[0]
            end_time_s = time_values[-1]
            duration_s = end_time_s - start_time_s if end_time_s >= start_time_s else None

    return CsvProfile(
        delimiter=delimiter,
        encoding=encoding,
        header=header,
        rows=rows,
        num_rows=num_rows,
        num_columns=num_columns,
        fields=fields,
        start_frame_index=start_frame_index,
        end_frame_index=end_frame_index,
        start_time_s=start_time_s,
        end_time_s=end_time_s,
        duration_s=duration_s,
    )


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def source_has_skill_dirs(path: Path) -> bool:
    return path.is_dir() and any(is_skill_dir(child) for child in path.iterdir())


def resolve_trimmed_session_sources(source_root: Path) -> list[Path]:
    """
    Erlaubt mehrere Quellvarianten:
    - direkter Pfad auf session_..._trimming_v-03
    - Pfad auf 2_demo_trimmed
    - Pfad auf 3_derived-from-recording
    """
    source_root = source_root.resolve()

    if source_has_skill_dirs(source_root):
        return [source_root]

    direct_children = [child for child in source_root.iterdir() if child.is_dir()] if source_root.exists() else []
    session_like = [child for child in direct_children if source_has_skill_dirs(child)]
    if session_like:
        return sorted(session_like, key=lambda p: p.name)

    recursive: list[Path] = []
    for candidate in source_root.rglob("session_*trimming*"):
        if source_has_skill_dirs(candidate):
            recursive.append(candidate)

    return sorted(set(recursive), key=lambda p: p.as_posix())


def discover_trimmed_csvs(
    source_root: Path,
    catalog_lookup: dict[tuple[str, str], dict[str, Any]],
    require_catalog_match: bool,
) -> list[TrimmedDiscovery]:
    discoveries: list[TrimmedDiscovery] = []
    session_sources = resolve_trimmed_session_sources(source_root)

    for session_source in session_sources:
        skill_dirs = sorted([p for p in session_source.iterdir() if is_skill_dir(p)], key=lambda p: p.name)
        for skill_dir in skill_dirs:
            skill_id = skill_dir.name
            skill_index = extract_first_int(skill_id)
            csv_files = sorted(skill_dir.glob("*_trimmed.csv"), key=lambda p: p.name)

            for fallback_index, csv_path in enumerate(csv_files, start=1):
                run_id = canonicalize_run_id_from_trimmed_csv(csv_path)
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
                    TrimmedDiscovery(
                        skill_id=skill_id,
                        skill_index=skill_index,
                        run_id=run_id,
                        run_index_within_skill=run_index,
                        catalog_hierarchy_id=catalog_hierarchy_id,
                        csv_source=csv_path,
                        session_source=session_source,
                    )
                )

    return discoveries


# -----------------------------------------------------------------------------
# Metadaten
# -----------------------------------------------------------------------------

def build_hierarchy_id(discovery: TrimmedDiscovery, cfg: TransferConfig) -> str:
    """
    Nutzt primär die hierarchy_id aus dem validierten Skill-Katalog.

    Beispiel:
      01_01_004_007_00 -> 01_01_004_007_04
    """
    if discovery.catalog_hierarchy_id:
        parts = discovery.catalog_hierarchy_id.split("_")
        if len(parts) == 5:
            parts[-1] = PROCESSING_LEVEL_CODE
            return "_".join(parts)

    return (
        f"{cfg.dataset_index:02d}_"
        f"{cfg.session_index:02d}_"
        f"{discovery.skill_index:03d}_"
        f"{discovery.run_index_within_skill:03d}_"
        f"{PROCESSING_LEVEL_CODE}"
    )


def infer_session_id(discovery: TrimmedDiscovery) -> str | None:
    match = re.search(r"session_[0-9]{4}-[0-9]{2}-[0-9]{2}", discovery.session_source.name)
    return match.group(0) if match else None


def build_file_entry(trimmed_csv: Path, profile: CsvProfile, cfg: TransferConfig) -> dict[str, Any]:
    return {
        "name": trimmed_csv.stem,
        "path": metadata_path_for(trimmed_csv, cfg),
        "file_format": "csv",
        "role": "Trajectory segmentation",
        "description": "Manual segmentation of the trajectory into the relevant skill sections.",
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


def build_processing_parameters(profile: CsvProfile) -> dict[str, Any]:
    return {
        "trimming": {
            "mode": "manual",
            "criterion": TRIMMING_CRITERION,
            "start_frame_index": profile.start_frame_index,
            "end_frame_index": profile.end_frame_index,
            "start_time_s": profile.start_time_s,
            "end_time_s": profile.end_time_s,
            "num_samples": profile.num_rows,
        }
    }


def build_quality(profile: CsvProfile) -> dict[str, Any]:
    return {
        "status": "passed" if profile.num_rows > 0 else "not_evaluated",
        "score": None,
        "metrics": [
            {
                "name": "segment_duration",
                "value": profile.duration_s,
                "unit": "s",
                "description": "Duration of the trimmed segment.",
            },
            {
                "name": "num_samples",
                "value": profile.num_rows,
                "unit": "samples",
                "description": "Number of samples in the trimmed segment.",
            },
        ],
        "exclusion_reason": None,
        "notes": None,
    }


def build_trimmed_metadata(
    discovery: TrimmedDiscovery,
    trimmed_csv_target: Path,
    profile: CsvProfile,
    cfg: TransferConfig,
) -> dict[str, Any]:
    session_id = infer_session_id(discovery)
    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    return {
        "schema_name": "run_processing_level_metadata",
        "schema_version": "1.0.0",
        "hierarchy_id": build_hierarchy_id(discovery, cfg),
        "hierarchy": {
            "dataset": DATASET_NAME,
            "session": session_id,
            "skill": discovery.skill_id,
            "run": discovery.run_id,
            "processing_level": PROCESSING_LEVEL,
        },
        "status": "available",
        "files": [
            build_file_entry(trimmed_csv_target, profile, cfg)
        ],
        "derived_from": [
            {
                "relation": "wasDerivedFrom",
                "processing_level": "filtered",
                "metadata_path": f"{DATASET_NAME}/derived/trajectory/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_filtered.meta.json",
                "data_path": f"{DATASET_NAME}/derived/trajectory/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_filtered.csv",
                "description": "The trimmed trajectory segment was manually selected from the filtered trajectory.",
            }
        ],
        "processing": {
            "activity_type": "trajectory_segmentation",
            "stage": "trimmed",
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
            "parameters": build_processing_parameters(profile),
        },
        "quality": build_quality(profile),
        "notes": f"Metadata generated during structural transfer from legacy trimmed trajectory layout. Generated at {created_at}.",
    }


# -----------------------------------------------------------------------------
# Transfer
# -----------------------------------------------------------------------------

def transfer_run(discovery: TrimmedDiscovery, cfg: TransferConfig) -> None:
    run_target = cfg.target_representation_root / discovery.skill_id / discovery.run_id
    trimmed_csv_target = run_target / f"{discovery.run_id}_trimmed.csv"
    metadata_json_target = run_target / f"{discovery.run_id}_trimmed.meta.json"

    copy_file(discovery.csv_source, trimmed_csv_target, cfg)

    # Profiling erfolgt auf der Zieldatei, damit die Metadaten exakt das übertragene Datenobjekt beschreiben.
    profile = profile_trimmed_csv(trimmed_csv_target if not cfg.dry_run else discovery.csv_source)
    metadata = build_trimmed_metadata(discovery, trimmed_csv_target, profile, cfg)
    write_json(metadata_json_target, metadata, cfg)


def transfer_all(cfg: TransferConfig) -> None:
    if not cfg.source_root.exists():
        raise FileNotFoundError(f"Quellwurzel existiert nicht: {cfg.source_root}")

    ensure_directory(cfg.target_representation_root, cfg.dry_run)

    catalog_path = resolve_skill_catalog_path(cfg)
    if catalog_path is not None:
        print(f"Nutze Skill-Katalog für Run-Indizierung: {catalog_path}")
    else:
        print("Warnung: Kein Skill-Katalog gefunden. Fallback-Indizierung wird verwendet.")

    catalog_lookup = load_skill_catalog_lookup(catalog_path)
    discoveries = discover_trimmed_csvs(
        cfg.source_root,
        catalog_lookup,
        cfg.require_catalog_match,
    )

    if not discoveries:
        print("Keine trimmed CSV-Dateien gefunden.")
        return

    print(f"Gefundene trimmed Runs: {len(discoveries)}")
    for i, discovery in enumerate(discoveries, start=1):
        print(f"[{i}/{len(discoveries)}] {discovery.skill_id}/{discovery.run_id}")
        transfer_run(discovery, cfg)

    print("Trimmed-Übertragung abgeschlossen.")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kopiert trimmed CSV-Dateien in die neue representation-Struktur und erzeugt Metadaten."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help=(
            "Pfad zur trimmed-Quelle. Erlaubt sind session_..._trimming_v-03, "
            "2_demo_trimmed oder 3_derived-from-recording."
        ),
    )
    parser.add_argument(
        "--target",
        required=True,
        type=Path,
        help=(
            "Zielpfad. Erlaubt sind data-root, data-root/derived oder data-root/derived/representation. "
            "Das Skript schreibt in derived/representation."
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
            "Überträgt auch CSV-Dateien, die nicht im Skill-Katalog gelistet sind. "
            "Standardmäßig werden solche Dateien übersprungen, sobald ein Katalog verfügbar ist."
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
        target_representation_root=resolve_representation_root(args.target),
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
