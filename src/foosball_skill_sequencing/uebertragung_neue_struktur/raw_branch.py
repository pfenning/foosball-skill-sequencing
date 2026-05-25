#!/usr/bin/env python3
"""
Übertragungsskript für rohe Demonstrationsdaten.

Zweck
-----
Kopiert rohe Frame-Daten aus der alten Struktur

    recording_raw-data/<session_id>/skill_<NNN>/<run_id>/raw_chunks/*.npy
    recording_raw-data/<session_id>/skill_<NNN>/<run_id>/frames.csv

in die neue Struktur

    demonstration/<session_id>/skill_<NNN>/<run_id>/raw_chunks/*.npy
    demonstration/<session_id>/skill_<NNN>/<run_id>/frames.csv
    demonstration/<session_id>/skill_<NNN>/<run_id>/<run_id>_raw.meta.json

Nicht übertragen werden insbesondere:
- session_metadata.json
- README_skills.md
- skill_<NNN>_metadata.yaml
- run-interne metadata/-Ordner
- <run_id>_metadata.yaml

Optional wird invalid_skills_runs/ nach invalid_skills/ kopiert, da dieses Objekt in der neuen
Zielstruktur weiterhin vorgesehen ist.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


# -----------------------------------------------------------------------------
# Projektnahe Konstanten
# -----------------------------------------------------------------------------

DATASET_NAME = "foosball_skill_dataset"
PROCESSING_LEVEL = "raw"
PROCESSING_LEVEL_CODE = "01"

DEFAULT_EXPECTED_FPS = 250.0
DEFAULT_FPS_TOLERANCE_REL = 0.05
DEFAULT_EXPECTED_FRAMES = 1250
DEFAULT_RECORDING_DURATION_S = 5.0
DEFAULT_COLOR_SPACE = "Mono8"

# Falls du session_2026-02-12 zwingend nach session_2026-02_12 umbenennen möchtest,
# setze diesen Wert auf True. Standard: Ordnernamen werden unverändert übernommen.
NORMALIZE_SESSION_IDS = False

# Soll invalid_skills_runs/ in die neue Struktur als invalid_skills/ übernommen werden?
COPY_INVALID_SKILLS = False


# -----------------------------------------------------------------------------
# Datenstrukturen
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class TransferConfig:
    source_root: Path
    target_demonstration_root: Path
    expected_fps: float
    fps_tolerance_rel: float
    expected_frames: int
    default_recording_duration_s: float
    overwrite: bool
    dry_run: bool

    @property
    def expected_dt_s(self) -> float:
        return 1.0 / self.expected_fps

    @property
    def max_allowed_dt_s(self) -> float:
        return self.expected_dt_s * (1.0 + self.fps_tolerance_rel)

    @property
    def min_allowed_dt_s(self) -> float:
        return self.expected_dt_s * (1.0 - self.fps_tolerance_rel)

    @property
    def dataset_root(self) -> Path:
        # Erwartet: <data-root>/demonstration
        return self.target_demonstration_root.parent


@dataclass
class CsvProfile:
    path: Path
    rows: int
    columns: int
    fields: list[dict[str, Any]]
    selected_time_column: str | None
    time_unit: str | None
    duration_s: float | None
    median_dt_s: float | None
    mean_dt_s: float | None
    max_dt_s: float | None
    min_dt_s: float | None
    observed_fps_median: float | None
    observed_fps_mean: float | None
    num_intervals: int
    num_intervals_above_tolerance: int
    num_intervals_outside_tolerance: int
    estimated_dropped_frames: int


@dataclass
class RunDiscovery:
    session_source: Path
    session_id: str
    session_index: int
    skill_source: Path
    skill_id: str
    skill_index: int
    run_source: Path
    run_id: str
    run_index: int


# -----------------------------------------------------------------------------
# Hilfsfunktionen: Pfade, IDs, Kopieren
# -----------------------------------------------------------------------------

def normalize_session_id(session_name: str) -> str:
    """Optionale Normalisierung, falls der neue Datensatz keine Tages-Schreibweise mit zweitem Bindestrich nutzt."""
    if not NORMALIZE_SESSION_IDS:
        return session_name

    # Beispiel: session_2026-02-12 -> session_2026-02_12
    match = re.fullmatch(r"(session_\d{4}-\d{2})-(\d{2})", session_name)
    if match:
        return f"{match.group(1)}_{match.group(2)}"
    return session_name


def extract_first_int(text: str, default: int = 0) -> int:
    match = re.search(r"([0-9]+)", text)
    return int(match.group(1)) if match else default


def read_run_index_within_skill(run_source: Path) -> int:
    """
    Liest run.run_index_within_skill aus der alten <run_id>_metadata.yaml.

    Diese Datei wird nicht übertragen, dient aber als Quelle für die korrekte hierarchy_id.
    Falls PyYAML nicht verfügbar ist, wird robust per Regex gelesen.
    """
    metadata_path = run_source / f"{run_source.name}_metadata.yaml"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Legacy-Run-Metadaten fehlen: {metadata_path}")

    text = metadata_path.read_text(encoding="utf-8")

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return int(data["run"]["run_index_within_skill"])
    except Exception:
        match = re.search(r"run_index_within_skill: *([0-9]+)", text)
        if match:
            return int(match.group(1))
        raise ValueError(f"run_index_within_skill konnte nicht ausgelesen werden: {metadata_path}")


def build_hierarchy_id(session_index: int, skill_index: int, run_index: int) -> str:
    """
    Erzeugt die hierarchy_id nach dem Schema:
    dataset-id_session-id_skill-id_run-nr_processing-level

    Für raw:
    01_01_<skill-id>_<run-nr>_01
    """
    dataset_code = "01"
    session_code = f"{session_index:02d}"
    skill_code = f"{skill_index:03d}"
    run_code = f"{run_index:03d}"
    return f"{dataset_code}_{session_code}_{skill_code}_{run_code}_{PROCESSING_LEVEL_CODE}"

def metadata_path_for(path: Path, cfg: TransferConfig) -> str:
    """Gibt einen stabilen, dataset-relativen Pfad für Metadaten aus."""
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

        # Große Rohdaten werden bei identischer Dateigröße nicht erneut kopiert.
        # Das ist wichtig, weil --overwrite hauptsächlich zum Neuerzeugen der Metadaten
        # benötigt wird und sonst jedes Mal alle .npy-Chunks erneut geschrieben würden.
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

    # copyfile ist für reine Datenkopien etwas schlanker als copy2, weil keine
    # Dateisystem-Metadaten wie Änderungszeiten rekonstruiert werden müssen.
    shutil.copyfile(src, dst)


def copy_tree_filtered(src_dir: Path, dst_dir: Path, cfg: TransferConfig) -> None:
    """Kopiert ein Verzeichnis rekursiv; vorhandene Dateien werden entsprechend copy_file behandelt."""
    if not src_dir.exists():
        return
    for src in src_dir.rglob("*"):
        rel = src.relative_to(src_dir)
        dst = dst_dir / rel
        if src.is_dir():
            ensure_directory(dst, cfg.dry_run)
        else:
            copy_file(src, dst, cfg)


# -----------------------------------------------------------------------------
# Hilfsfunktionen: CSV-Profiling und FPS-Bewertung
# -----------------------------------------------------------------------------

def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
            dialect.delimiter = ","

        reader = csv.reader(f, dialect)
        rows = list(reader)

    if not rows:
        return [], []

    header = rows[0]
    data = rows[1:]
    return header, data


def infer_scalar_type(values: Iterable[str]) -> str:
    non_empty = [v.strip() for v in values if v is not None and str(v).strip() != ""]
    if not non_empty:
        return "string"

    lowered = {v.lower() for v in non_empty}
    if lowered <= {"true", "false", "0", "1"}:
        return "boolean"

    try:
        for v in non_empty:
            int(v)
        return "integer"
    except ValueError:
        pass

    try:
        for v in non_empty:
            float(v.replace(",", "."))
        return "float"
    except ValueError:
        return "string"


def to_float_or_none(value: str) -> float | None:
    try:
        return float(str(value).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None


def infer_time_unit_from_dt(raw_median_dt: float) -> tuple[str, float]:
    """
    Leitet aus der Größenordnung der Zeitdifferenzen die Einheit ab.

    Rückgabe: (Einheit, Faktor zur Umrechnung in Sekunden)
    """
    if not math.isfinite(raw_median_dt) or raw_median_dt <= 0:
        return "unknown", 1.0

    # Typische Differenzen bei 250 fps:
    # Sekunden:      0.004
    # Millisekunden: 4
    # Mikrosekunden: 4000
    # Nanosekunden:  4_000_000
    if raw_median_dt > 100_000:
        return "ns", 1e-9
    if raw_median_dt > 100:
        return "us", 1e-6
    if raw_median_dt > 0.1:
        return "ms", 1e-3
    return "s", 1.0


def score_time_column(column_name: str, raw_values: list[float], expected_dt_s: float) -> tuple[float, dict[str, Any]] | None:
    values = np.asarray(raw_values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None

    diffs_raw = np.diff(values)
    diffs_raw = diffs_raw[np.isfinite(diffs_raw)]
    diffs_raw = diffs_raw[diffs_raw > 0]
    if diffs_raw.size < 2:
        return None

    raw_median = float(np.median(diffs_raw))
    unit, factor = infer_time_unit_from_dt(raw_median)
    diffs_s = diffs_raw * factor
    median_dt_s = float(np.median(diffs_s))

    if not math.isfinite(median_dt_s) or median_dt_s <= 0:
        return None

    closeness = abs(median_dt_s - expected_dt_s) / expected_dt_s
    name_bonus = 0.0
    lowered = column_name.lower()
    if any(key in lowered for key in ["timestamp", "time", "host", "camera", "pc"]):
        name_bonus = -0.25

    monotonic_penalty = 0.0
    all_diffs = np.diff(values)
    if np.any(all_diffs < 0):
        monotonic_penalty = 2.0

    score = closeness + monotonic_penalty + name_bonus
    info = {
        "unit": unit,
        "factor": factor,
        "median_dt_s": median_dt_s,
        "diffs_s": diffs_s,
    }
    return score, info


def profile_frames_csv(path: Path, cfg: TransferConfig) -> CsvProfile:
    header, data = read_csv_rows(path)

    columns = len(header)
    rows = len(data)

    column_values: dict[str, list[str]] = {name: [] for name in header}
    for row in data:
        for idx, name in enumerate(header):
            column_values[name].append(row[idx] if idx < len(row) else "")

    fields: list[dict[str, Any]] = []
    numeric_columns: dict[str, list[float]] = {}
    for name in header:
        values = column_values[name]
        datatype = infer_scalar_type(values)
        fields.append(
            {
                "name": name,
                "datatype": datatype,
                "unit": "",
                "description": "",
            }
        )
        if datatype in {"integer", "float"}:
            numeric = [to_float_or_none(v) for v in values]
            numeric_clean = [v for v in numeric if v is not None]
            if len(numeric_clean) >= 2:
                numeric_columns[name] = numeric_clean

    best_name: str | None = None
    best_info: dict[str, Any] | None = None
    best_score = float("inf")

    for name, values in numeric_columns.items():
        scored = score_time_column(name, values, cfg.expected_dt_s)
        if scored is None:
            continue
        score, info = scored
        if score < best_score:
            best_score = score
            best_name = name
            best_info = info

    if best_name is None or best_info is None:
        return CsvProfile(
            path=path,
            rows=rows,
            columns=columns,
            fields=fields,
            selected_time_column=None,
            time_unit=None,
            duration_s=None,
            median_dt_s=None,
            mean_dt_s=None,
            max_dt_s=None,
            min_dt_s=None,
            observed_fps_median=None,
            observed_fps_mean=None,
            num_intervals=0,
            num_intervals_above_tolerance=0,
            num_intervals_outside_tolerance=0,
            estimated_dropped_frames=0,
        )

    diffs_s = np.asarray(best_info["diffs_s"], dtype=float)
    num_intervals_above = int(np.sum(diffs_s > cfg.max_allowed_dt_s))
    num_intervals_outside = int(np.sum((diffs_s < cfg.min_allowed_dt_s) | (diffs_s > cfg.max_allowed_dt_s)))

    estimated_dropped = 0
    for dt_s in diffs_s:
        # Ein Intervall von ca. 2*expected_dt wird als ein fehlender Frame gewertet.
        estimated_dropped += max(0, int(round(float(dt_s) / cfg.expected_dt_s)) - 1)

    duration_s = float(np.sum(diffs_s)) if diffs_s.size else None
    median_dt_s = float(np.median(diffs_s)) if diffs_s.size else None
    mean_dt_s = float(np.mean(diffs_s)) if diffs_s.size else None
    max_dt_s = float(np.max(diffs_s)) if diffs_s.size else None
    min_dt_s = float(np.min(diffs_s)) if diffs_s.size else None

    return CsvProfile(
        path=path,
        rows=rows,
        columns=columns,
        fields=fields,
        selected_time_column=best_name,
        time_unit=best_info["unit"],
        duration_s=duration_s,
        median_dt_s=median_dt_s,
        mean_dt_s=mean_dt_s,
        max_dt_s=max_dt_s,
        min_dt_s=min_dt_s,
        observed_fps_median=(1.0 / median_dt_s) if median_dt_s and median_dt_s > 0 else None,
        observed_fps_mean=(1.0 / mean_dt_s) if mean_dt_s and mean_dt_s > 0 else None,
        num_intervals=int(diffs_s.size),
        num_intervals_above_tolerance=num_intervals_above,
        num_intervals_outside_tolerance=num_intervals_outside,
        estimated_dropped_frames=estimated_dropped,
    )


# -----------------------------------------------------------------------------
# Hilfsfunktionen: NPY-Profiling und Metadaten
# -----------------------------------------------------------------------------

def inspect_npy_header(path: Path) -> tuple[list[int], str, bool]:
    """
    Liest Shape und Dtype aus regulären und legacy-verkürzten .npy-Headern.

    Unterstützte Fälle:
    1. Standard-.npy-Dateien mit Magic String b'\x93NUMPY'.
    2. Legacy-/defekte Dateien, bei denen die ersten 8 Bytes des .npy-Headers fehlen
       und die Datei direkt mit der Headerlänge beginnt, z. B. b"v\x00{'descr': ...}".

    Rückgabe:
    - shape
    - dtype als String
    - has_object_dtype
    """
    from numpy.lib import format as npy_format

    def parse_header_dict(header_text: str) -> tuple[list[int], str, bool]:
        header_text = header_text.strip()
        header_dict = ast.literal_eval(header_text)
        dtype = np.dtype(header_dict["descr"])
        shape = list(header_dict["shape"])
        return shape, str(dtype), bool(dtype.hasobject)

    with path.open("rb") as f:
        first = f.read(16)
        f.seek(0)

        # Fall 1: reguläres .npy-Format.
        npy_magic = bytes([0x93]) + b"NUMPY"

        # Fall 1: reguläres .npy-Format.
        if first.startswith(npy_magic):
            version = npy_format.read_magic(f)
            if version == (1, 0):
                shape, _fortran_order, dtype = npy_format.read_array_header_1_0(f)
            elif version in {(2, 0), (3, 0)}:
                shape, _fortran_order, dtype = npy_format.read_array_header_2_0(f)
            else:
                raise ValueError(f"Nicht unterstützte .npy-Version {version} in Datei: {path}")
            return list(shape), str(dtype), bool(dtype.hasobject)

        # Fall 2: legacy-/defektes Format: Magic + Version fehlen, Headerlänge steht am Dateianfang.
        # Beispiel für v1.0: Standard wäre b'\x93NUMPY\x01\x00v\x00{...}', vorhanden ist aber b'v\x00{...}'.
        if len(first) >= 3 and first[2:3] == b"{":
            f.seek(0)
            header_len_bytes = f.read(2)
            header_len = int.from_bytes(header_len_bytes, byteorder="little", signed=False)
            header = f.read(header_len)
            header_text = header.decode("latin1")
            return parse_header_dict(header_text)

        # Fall 3: sehr stark verkürzte Variante: Datei beginnt direkt mit dem Header-Dictionary.
        if first.startswith(b"{"):
            f.seek(0)
            raw = f.read(4096)
            end = raw.find(b"\n")
            header_bytes = raw if end == -1 else raw[:end]
            header_text = header_bytes.decode("latin1")
            return parse_header_dict(header_text)

    raise ValueError(f"Datei besitzt keinen lesbaren .npy-Header: {path}")


def npy_file_entry(path: Path, cfg: TransferConfig) -> dict[str, Any]:
    header_warning: str | None = None
    try:
        shape, dtype, has_object_dtype = inspect_npy_header(path)
    except Exception as exc:
        # Kein Abbruch: Die Übertragung soll auch dann vollständig laufen, wenn einzelne
        # Chunk-Dateien nicht dem Standard-.npy-Format entsprechen. Die Datei wird dann
        # zumindest als vorhandenes Datenobjekt mit Dateigröße dokumentiert.
        shape = []
        dtype = "unknown"
        has_object_dtype = False
        header_warning = f"Could not inspect .npy header automatically: {exc}"

    num_frames = int(shape[0]) if shape else None

    if len(shape) == 2:
        axis_order = ["frame", "width_or_flattened_signal"]
    elif len(shape) == 3:
        axis_order = ["frame", "height", "width"]
    elif len(shape) == 4:
        axis_order = ["frame", "height", "width", "channel"]
    else:
        axis_order = [f"axis_{i}" for i in range(len(shape))]

    entry = {
        "name": path.stem,
        "path": metadata_path_for(path, cfg),
        "file_format": "npy",
        "description": "Raw high-resolution frame chunk array for one demonstrated run.",
        "shape": shape,
        "axis_order": axis_order,
        "dtype": dtype,
        "color_space": DEFAULT_COLOR_SPACE,
        "num_frames": num_frames,
        "frame_rate_fps": cfg.expected_fps,
        "allow_pickle": has_object_dtype,
    }

    if has_object_dtype:
        entry["warning"] = (
            "This .npy file has an object dtype and therefore requires pickle for full loading. "
            "For long-term reuse, a numeric dtype such as uint8 is preferable for raw frame chunks."
        )

    if header_warning is not None:
        entry["warning"] = header_warning
        entry["file_size_bytes"] = path.stat().st_size
        entry["npy_header_readable"] = False
    else:
        entry["npy_header_readable"] = True

    return entry


def frames_csv_file_entry(path: Path, profile: CsvProfile, cfg: TransferConfig) -> dict[str, Any]:
    return {
        "name": "frames",
        "path": metadata_path_for(path, cfg),
        "file_format": "csv",
        "role": "timestamp logging",
        "description": (
            "Includes all timestamps generated by the camera and host PC during recording. "
            "Sets the time base of the trajectories."
        ),
        "csv_dialect": {
            "delimiter": ",",
            "encoding": "utf-8-sig",
            "header": True,
            "decimal_separator": ".",
        },
        "shape": {
            "rows": profile.rows,
            "columns": profile.columns,
        },
        "fields": profile.fields,
    }


def quality_from_profiles(total_npy_frames: int, csv_profile: CsvProfile, cfg: TransferConfig) -> dict[str, Any]:
    """
    Qualitätsbewertung ausschließlich auf Basis der Spalte delta_cam_ns.

    Die Struktur der quality-Sektion bleibt exakt auf das definierte Raw-Template reduziert.
    """
    header, data = read_csv_rows(csv_profile.path)

    delta_values_ns: list[float] = []
    if "delta_cam_ns" in header:
        delta_idx = header.index("delta_cam_ns")
        for row in data:
            if delta_idx < len(row):
                value = to_float_or_none(row[delta_idx])
                if value is not None and math.isfinite(value):
                    delta_values_ns.append(value)

    num_frames_total = len(delta_values_ns) if delta_values_ns else csv_profile.rows
    threshold_ns = cfg.expected_dt_s * (1.0 + cfg.fps_tolerance_rel) * 1e9
    num_frames_dropped = int(sum(value > threshold_ns for value in delta_values_ns)) if delta_values_ns else None
    missing_frame_ratio = (
        num_frames_dropped / num_frames_total
        if num_frames_dropped is not None and num_frames_total
        else None
    )

    if num_frames_dropped is None:
        status = "not_evaluated"
    elif num_frames_dropped == 0:
        status = "passed"
    else:
        status = "warning"

    return {
        "status": status,
        "score": None,
        "metrics": [
            {
                "name": "num_frames_total",
                "value": num_frames_total,
                "unit": "frames",
                "description": "Total number of frames considered."
            },
            {
                "name": "num_frames_dropped",
                "value": num_frames_dropped,
                "description": "Number of frames with delta_dt's higher than 0.005 ms."
            },
            {
                "name": "missing_frame_ratio",
                "value": missing_frame_ratio,
                "description": "Fraction of frames without valid trajectory estimates."
            }
        ],
        "exclusion_reason": None,
        "notes": None
    }

def build_raw_metadata(discovery: RunDiscovery, run_target: Path, cfg: TransferConfig) -> dict[str, Any]:
    raw_chunks_dir = run_target / "raw_chunks"
    frames_csv = run_target / "frames.csv"

    chunk_paths = sorted(raw_chunks_dir.glob("*.npy"))
    if not chunk_paths:
        raise FileNotFoundError(f"Keine .npy-Chunks gefunden: {raw_chunks_dir}")
    if not frames_csv.exists():
        raise FileNotFoundError(f"frames.csv fehlt: {frames_csv}")

    npy_entries = [npy_file_entry(path, cfg) for path in chunk_paths]
    total_npy_frames = int(sum(entry.get("num_frames") or 0 for entry in npy_entries))

    csv_profile = profile_frames_csv(frames_csv, cfg)
    csv_entry = frames_csv_file_entry(frames_csv, csv_profile, cfg)

    duration_s = csv_profile.duration_s
    if duration_s is None or duration_s <= 0:
        duration_s = cfg.default_recording_duration_s

    created_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    return {
        "schema_name": "run_processing_level_metadata",
        "schema_version": "1.0.0",
        "hierarchy_id": build_hierarchy_id(
            discovery.session_index,
            discovery.skill_index,
            discovery.run_index,
        ),
        "hierarchy": {
            "dataset": DATASET_NAME,
            "session": discovery.session_id,
            "skill": discovery.skill_id,
            "run": discovery.run_id,
            "processing_level": PROCESSING_LEVEL,
        },
        "status": "available",
        "files": [*npy_entries, csv_entry],
        "derived_from": [],
        "processing": {
            "activity_type": "demonstration_logging",
            "stage": "raw",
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
            "parameters": {
                "recording_duration_s": duration_s,
                "num_expected_frames": cfg.expected_frames,
                "color_space": DEFAULT_COLOR_SPACE,
                "frame_rate_fps": cfg.expected_fps,
                "fps_tolerance_relative": cfg.fps_tolerance_rel,
                "expected_delta_dt_s": cfg.expected_dt_s,
                "max_allowed_delta_dt_s": cfg.max_allowed_dt_s,
            },
        },
        "quality": quality_from_profiles(total_npy_frames, csv_profile, cfg),
        "notes": (
            "Metadata generated during structural transfer from legacy recording_raw-data layout. "
            f"Generated at {created_at}."
        ),
    }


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


# -----------------------------------------------------------------------------
# Discovery und Transfer
# -----------------------------------------------------------------------------

def is_session_dir(path: Path) -> bool:
    return path.is_dir() and path.name.startswith("session_")


def is_skill_dir(path: Path) -> bool:
    return path.is_dir() and re.fullmatch(r"skill_\d+", path.name) is not None


def is_run_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if path.name == "metadata":
        return False
    if path.name == "raw_chunks":
        return False
    return (path / "raw_chunks").is_dir() and (path / "frames.csv").is_file()


def discover_runs(source_root: Path) -> list[RunDiscovery]:
    sessions = sorted([p for p in source_root.iterdir() if is_session_dir(p)], key=lambda p: p.name)
    discoveries: list[RunDiscovery] = []

    for session_idx, session_source in enumerate(sessions, start=1):
        session_id = normalize_session_id(session_source.name)
        skill_dirs = sorted([p for p in session_source.iterdir() if is_skill_dir(p)], key=lambda p: p.name)

        for skill_source in skill_dirs:
            skill_id = skill_source.name
            skill_index = extract_first_int(skill_id)
            run_dirs = sorted([p for p in skill_source.iterdir() if is_run_dir(p)], key=lambda p: p.name)

            for run_source in run_dirs:
                run_id = run_source.name
                run_index = read_run_index_within_skill(run_source)
                discoveries.append(
                    RunDiscovery(
                        session_source=session_source,
                        session_id=session_id,
                        session_index=session_idx,
                        skill_source=skill_source,
                        skill_id=skill_id,
                        skill_index=skill_index,
                        run_source=run_source,
                        run_id=run_id,
                        run_index=run_index,
                    )
                )

    return discoveries


def transfer_invalid_skills(session_source: Path, session_target: Path, cfg: TransferConfig) -> None:
    if not COPY_INVALID_SKILLS:
        return
    src = session_source / "invalid_skills_runs"
    if not src.exists():
        return
    dst = session_target / "invalid_skills"
    print(f"Übertrage invalid_skills_runs: {src} -> {dst}")
    copy_tree_filtered(src, dst, cfg)


def transfer_run(discovery: RunDiscovery, cfg: TransferConfig) -> None:
    run_target = (
        cfg.target_demonstration_root
        / discovery.session_id
        / discovery.skill_id
        / discovery.run_id
    )

    raw_src = discovery.run_source / "raw_chunks"
    raw_dst = run_target / "raw_chunks"
    frames_src = discovery.run_source / "frames.csv"
    frames_dst = run_target / "frames.csv"

    ensure_directory(raw_dst, cfg.dry_run)

    for chunk in sorted(raw_src.glob("*.npy")):
        copy_file(chunk, raw_dst / chunk.name, cfg)

    copy_file(frames_src, frames_dst, cfg)

    metadata = build_raw_metadata(discovery, run_target, cfg)
    metadata_path = run_target / f"{discovery.run_id}_raw.meta.json"
    write_json(metadata_path, metadata, cfg)


def transfer_all(cfg: TransferConfig) -> None:
    if not cfg.source_root.exists():
        raise FileNotFoundError(f"Quellwurzel existiert nicht: {cfg.source_root}")

    ensure_directory(cfg.target_demonstration_root, cfg.dry_run)

    discoveries = discover_runs(cfg.source_root)
    if not discoveries:
        print("Keine Runs gefunden. Erwartet werden run-Ordner mit raw_chunks/ und frames.csv.")
        return

    # invalid_skills_runs pro Session einmal übertragen.
    seen_sessions: set[Path] = set()
    for discovery in discoveries:
        if discovery.session_source not in seen_sessions:
            session_target = cfg.target_demonstration_root / discovery.session_id
            ensure_directory(session_target, cfg.dry_run)
            transfer_invalid_skills(discovery.session_source, session_target, cfg)
            seen_sessions.add(discovery.session_source)

    print(f"Gefundene gültige Runs: {len(discoveries)}")
    for i, discovery in enumerate(discoveries, start=1):
        print(
            f"[{i}/{len(discoveries)}] {discovery.session_source.name}/"
            f"{discovery.skill_id}/{discovery.run_id} -> "
            f"{discovery.session_id}/{discovery.skill_id}/{discovery.run_id}"
        )
        transfer_run(discovery, cfg)

    print("Übertragung abgeschlossen.")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kopiert rohe Frame-Daten aus recording_raw-data in die neue demonstration-Struktur und erzeugt raw-Metadaten."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Pfad zur alten Struktur, z. B. /path/to/recording_raw-data",
    )
    parser.add_argument(
        "--target",
        required=True,
        type=Path,
        help="Pfad zur neuen demonstration-Wurzel, z. B. /path/to/data-root/demonstration",
    )
    parser.add_argument(
        "--expected-fps",
        type=float,
        default=DEFAULT_EXPECTED_FPS,
        help="Erwartete Bildrate. Standard: 250",
    )
    parser.add_argument(
        "--fps-tolerance",
        type=float,
        default=DEFAULT_FPS_TOLERANCE_REL,
        help="Relative Toleranz der Bildrate bzw. Frame-Intervalle. 0.05 entspricht 5 Prozent.",
    )
    parser.add_argument(
        "--expected-frames",
        type=int,
        default=DEFAULT_EXPECTED_FRAMES,
        help="Erwartete Gesamtzahl an Frames pro Run. Standard: 1250",
    )
    parser.add_argument(
        "--recording-duration-s",
        type=float,
        default=DEFAULT_RECORDING_DURATION_S,
        help="Fallback-Aufnahmedauer, falls sie nicht aus frames.csv abgeleitet werden kann. Standard: 5.0",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ersetzt vorhandene Ziel- und Metadatendateien.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Zeigt Operationen an, ohne Dateien zu schreiben oder zu kopieren.",
    )
    parser.add_argument(
        "--copy-invalid-skills",
        action="store_true",
        help="Kopiert zusätzlich invalid_skills_runs/ nach invalid_skills/. Standardmäßig deaktiviert, da dieser Ordner sehr groß sein kann.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TransferConfig(
        source_root=args.source.resolve(),
        target_demonstration_root=args.target.resolve(),
        expected_fps=args.expected_fps,
        fps_tolerance_rel=args.fps_tolerance,
        expected_frames=args.expected_frames,
        default_recording_duration_s=args.recording_duration_s,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    global COPY_INVALID_SKILLS
    COPY_INVALID_SKILLS = bool(args.copy_invalid_skills)
    transfer_all(cfg)


if __name__ == "__main__":
    main()
