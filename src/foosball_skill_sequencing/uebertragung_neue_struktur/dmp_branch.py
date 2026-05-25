#!/usr/bin/env python3
"""
Übertragungsskript für die DMP-Datenebene.

Quelle, beispielhaft:

    4_modeling_application/
    └── DMP-fit_v-04_final/
        ├── final_dmp_dataset_summary.yaml
        └── skill_001/
            └── <run_id>/
                ├── dmp_rollout.csv
                ├── dmp_rollout.png
                ├── metadata.yaml
                ├── theta_rotation_dmp.npz
                └── theta_translation_dmp.npz

Ziel, beispielhaft:

    data-root/
    └── derived/
        └── representation/
            └── skill_001/
                └── <run_id>/
                    ├── <run_id>_dmp.npz
                    ├── <run_id>_dmp.meta.json
                    └── artifacts/
                        └── dmp/
                            ├── dmp_rollout.csv
                            ├── dmp_rollout.png
                            ├── metadata.yaml
                            ├── theta_rotation.npz
                            └── theta_translation.npz

Wichtig:
- Quelldateien werden niemals verändert.
- Die beiden Quell-NPZ-Dateien werden zusätzlich unverändert in artifacts/dmp/ kopiert.
- Das finale Datenobjekt <run_id>_dmp.npz wird neu erzeugt und enthält die Arrays aus
  theta_translation_dmp.npz und theta_rotation_dmp.npz ohne numerische Transformation.
  Die Keys werden zur eindeutigen Herkunft mit translation_ bzw. rotation_ präfixiert.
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

import numpy as np


# -----------------------------------------------------------------------------
# Projektnahe Konstanten
# -----------------------------------------------------------------------------

DATASET_NAME = "foosball_skill_dataset"
PROCESSING_LEVEL = "dmp"
PROCESSING_LEVEL_CODE = "05"
DEFAULT_DATASET_INDEX = 1
DEFAULT_SESSION_INDEX = 1
DEFAULT_EXPECTED_DT_SOURCE = "delta_cam_ns"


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

    @property
    def dataset_root(self) -> Path:
        # Erwartet: <data-root>/derived/representation
        return self.target_representation_root.parents[1]


@dataclass(frozen=True)
class DmpRunDiscovery:
    skill_id: str
    skill_index: int
    run_id: str
    run_index_within_skill: int
    catalog_hierarchy_id: str | None
    run_source: Path
    source_metadata: dict[str, Any]


@dataclass(frozen=True)
class NpzProfile:
    keys: list[str]
    shapes: dict[str, list[int]]
    dtypes: dict[str, str]
    allow_pickle_required: bool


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


def canonicalize_run_id(run_dir_name: str) -> str:
    """
    Entfernt datenebenenbezogene Suffixe aus Quellordnernamen.

    Hintergrund:
    Falls DMP-Quellordner aus der trimmed-Ebene stammen und z. B.
    <run_id>_trimmed heißen, darf daraus im Ziel nicht
    <run_id>_trimmed_dmp.npz entstehen. Das finale DMP-Datenobjekt muss
    <run_id>_dmp.npz heißen.
    """
    run_id = run_dir_name
    for suffix in ["_trimmed", "-trimmed", "_dmp", "-dmp"]:
        if run_id.endswith(suffix):
            run_id = run_id[: -len(suffix)]
    return run_id


def is_skill_dir(path: Path) -> bool:
    return path.is_dir() and re.fullmatch(r"skill_[0-9]+", path.name) is not None


def load_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def load_yaml_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    text = path.read_text(encoding="utf-8")

    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        # Minimaler Fallback: flache key-value-Paare und häufige verschachtelte Werte.
        data: dict[str, Any] = {}
        for line in text.splitlines():
            match = re.match(r"^\s*([A-Za-z0-9_.-]+):\s*(.*?)\s*$", line)
            if match:
                key, value = match.group(1), match.group(2)
                if value in {"", "None", "null"}:
                    parsed: Any = None
                elif value.lower() == "true":
                    parsed = True
                elif value.lower() == "false":
                    parsed = False
                else:
                    try:
                        parsed = int(value)
                    except ValueError:
                        try:
                            parsed = float(value)
                        except ValueError:
                            parsed = value
                data[key] = parsed
        return data


def deep_find(data: Any, key_candidates: list[str]) -> Any:
    """Sucht rekursiv nach dem ersten passenden Key in verschachtelten dict/list-Strukturen."""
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


def as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        f = float(value)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def as_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def metadata_path_for(path: Path, cfg: TransferConfig) -> str:
    rel = path.resolve().relative_to(cfg.dataset_root.resolve())
    return f"{DATASET_NAME}/{rel.as_posix()}"


def artifact_relative_path(path: Path, run_target: Path) -> str:
    return path.resolve().relative_to(run_target.resolve()).as_posix()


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


# -----------------------------------------------------------------------------
# CSV- und NPZ-Profiling
# -----------------------------------------------------------------------------

def read_csv_rows(path: Path) -> tuple[list[str], list[list[str]]]:
    if not path.exists():
        return [], []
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
    return rows[0], rows[1:]


def infer_rollout_profile(path: Path, source_metadata: dict[str, Any]) -> tuple[int | None, float | None]:
    """Leitet n_samples und duration_s bevorzugt aus Metadaten, sonst aus dmp_rollout.csv ab."""
    n_samples = as_int_or_none(deep_find(source_metadata, ["n_samples", "num_samples", "samples"]))
    duration_s = as_float_or_none(deep_find(source_metadata, ["duration_s", "duration", "trajectory_duration_s"]))

    header, rows = read_csv_rows(path)
    if n_samples is None and rows:
        n_samples = len(rows)

    if duration_s is None and header and rows:
        # Bevorzugt eine explizite Zeitspalte, falls vorhanden.
        time_candidates = ["t", "time", "time_s", "timestamp_s", "seconds"]
        for candidate in time_candidates:
            if candidate in header:
                idx = header.index(candidate)
                values: list[float] = []
                for row in rows:
                    if idx < len(row):
                        try:
                            values.append(float(row[idx]))
                        except ValueError:
                            pass
                if len(values) >= 2:
                    duration_s = max(values) - min(values)
                    break

    return n_samples, duration_s


def profile_npz(path: Path) -> NpzProfile:
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = list(data.files)
            shapes = {key: list(data[key].shape) for key in keys}
            dtypes = {key: str(data[key].dtype) for key in keys}
            return NpzProfile(keys=keys, shapes=shapes, dtypes=dtypes, allow_pickle_required=False)
    except ValueError:
        with np.load(path, allow_pickle=True) as data:
            keys = list(data.files)
            shapes = {key: list(data[key].shape) for key in keys}
            dtypes = {key: str(data[key].dtype) for key in keys}
            allow_pickle_required = any(data[key].dtype.hasobject for key in keys)
            return NpzProfile(keys=keys, shapes=shapes, dtypes=dtypes, allow_pickle_required=allow_pickle_required)


def infer_num_rbfs(profile: NpzProfile) -> int | None:
    for shape in profile.shapes.values():
        if len(shape) >= 1:
            last_dim = shape[-1]
            if isinstance(last_dim, int) and last_dim > 1:
                return int(last_dim)
    return None


def combine_npz_files(translation_src: Path, rotation_src: Path, combined_dst: Path, cfg: TransferConfig) -> NpzProfile:
    """
    Erzeugt das finale kombinierte DMP-Datenobjekt.

    Es findet keine Einheitentransformation, Filterung oder numerische Änderung statt.
    Die Arrays werden aus den Quell-NPZ-Dateien gelesen und unter präfixierten Keys
    in eine neue NPZ-Datei geschrieben.
    """
    if combined_dst.exists() and not cfg.overwrite:
        return profile_npz(combined_dst)

    if cfg.dry_run:
        print(f"[dry-run] create combined npz {combined_dst}")
        return NpzProfile(keys=[], shapes={}, dtypes={}, allow_pickle_required=False)

    ensure_directory(combined_dst.parent, cfg.dry_run)

    arrays: dict[str, np.ndarray] = {}
    allow_pickle_required = False

    for prefix, src in [("translation", translation_src), ("rotation", rotation_src)]:
        try:
            loaded = np.load(src, allow_pickle=False)
        except ValueError:
            loaded = np.load(src, allow_pickle=True)
            allow_pickle_required = True

        with loaded as data:
            for key in data.files:
                target_key = f"{prefix}_{key}"
                arrays[target_key] = np.array(data[key], copy=True)
                if arrays[target_key].dtype.hasobject:
                    allow_pickle_required = True

    np.savez(combined_dst, **arrays)
    profile = profile_npz(combined_dst)
    if allow_pickle_required:
        return NpzProfile(
            keys=profile.keys,
            shapes=profile.shapes,
            dtypes=profile.dtypes,
            allow_pickle_required=True,
        )
    return profile


# -----------------------------------------------------------------------------
# Discovery
# -----------------------------------------------------------------------------

def run_has_required_dmp_files(run_dir: Path) -> bool:
    return (
        run_dir.is_dir()
        and (run_dir / "theta_rotation_dmp.npz").is_file()
        and (run_dir / "theta_translation_dmp.npz").is_file()
    )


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


def discover_runs(source_root: Path, catalog_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[DmpRunDiscovery]:
    discoveries: list[DmpRunDiscovery] = []

    for skill_dir in sorted([p for p in source_root.iterdir() if is_skill_dir(p)], key=lambda p: p.name):
        skill_id = skill_dir.name
        skill_index = extract_first_int(skill_id)
        run_dirs = sorted([p for p in skill_dir.iterdir() if run_has_required_dmp_files(p)], key=lambda p: p.name)

        for fallback_run_index, run_dir in enumerate(run_dirs, start=1):
            run_id = canonicalize_run_id(run_dir.name)
            run_metadata = load_yaml_if_exists(run_dir / "metadata.yaml")

            # Manche Pipelines legen summary-Dateien auf Run- oder Skill-Ebene ab.
            run_summary = load_yaml_if_exists(run_dir / "final_skill_summary.yaml")
            skill_summary = load_yaml_if_exists(skill_dir / "final_skill_summary.yaml")
            source_metadata = {
                "metadata_yaml": run_metadata,
                "run_summary": run_summary,
                "skill_summary": skill_summary,
            }

            catalog_entry = catalog_lookup.get((skill_id, run_id), {})
            run_index = as_int_or_none(catalog_entry.get("run_index_within_skill"))
            if run_index is None:
                run_index = as_int_or_none(
                    deep_find(source_metadata, ["run_index_within_skill", "run_index", "run_number"])
                )
            if run_index is None:
                run_index = fallback_run_index

            catalog_hierarchy_id = catalog_entry.get("hierarchy_id")
            if not isinstance(catalog_hierarchy_id, str):
                catalog_hierarchy_id = None

            discoveries.append(
                DmpRunDiscovery(
                    skill_id=skill_id,
                    skill_index=skill_index,
                    run_id=run_id,
                    run_index_within_skill=run_index,
                    catalog_hierarchy_id=catalog_hierarchy_id,
                    run_source=run_dir,
                    source_metadata=source_metadata,
                )
            )

    return discoveries


# -----------------------------------------------------------------------------
# Metadaten
# -----------------------------------------------------------------------------

def build_hierarchy_id(discovery: DmpRunDiscovery, cfg: TransferConfig) -> str:
    """
    Nutzt primär die hierarchy_id aus dem validierten Skill-Katalog.

    Der Katalog verwendet als letzten Code häufig 00 als katalog-/objektübergreifenden
    Platzhalter. Für die DMP-Ebene wird ausschließlich der letzte Code durch 05 ersetzt.
    Beispiel:
      01_01_004_007_00 -> 01_01_004_007_05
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


def infer_session_id(discovery: DmpRunDiscovery) -> str | None:
    found = deep_find(discovery.source_metadata, ["session_id", "session"])
    if isinstance(found, str) and found.startswith("session_"):
        return found
    return None


def build_rotation_offset(source_metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        "applied": True,
        "reference_front_pin_deg": as_float_or_none(
            deep_find(source_metadata, ["reference_front_pin_deg", "front_pin_reference_deg"])
        ) or 44.0,
        "raw_first_rotation_deg": as_float_or_none(
            deep_find(source_metadata, ["raw_first_rotation_deg", "first_rotation_raw_deg"])
        ),
        "offset_deg": as_float_or_none(deep_find(source_metadata, ["offset_deg", "rotation_offset_deg"])) or 0.0,
        "first_rotation_after_offset_deg": as_float_or_none(
            deep_find(source_metadata, ["first_rotation_after_offset_deg", "first_rotation_corrected_deg"])
        ),
        "description": (
            "The offset was subtracted before conversion to radians and before DMP fitting. "
            "Pushing the rod through results in negative rotational velocities. These contradict the idealized skill execution, "
            "as mechanical elasticities are neglected in the state space."
        ),
    }


def build_parameters(
    source_metadata: dict[str, Any],
    combined_profile: NpzProfile,
    translation_profile: NpzProfile,
    rollout_csv: Path,
) -> dict[str, Any]:
    n_samples, duration_s = infer_rollout_profile(rollout_csv, source_metadata)
    num_rbfs = as_int_or_none(deep_find(source_metadata, ["num_rbfs", "n_rbfs", "rbfs"]))
    if num_rbfs is None:
        num_rbfs = infer_num_rbfs(translation_profile)

    gain_scale = as_float_or_none(deep_find(source_metadata, ["gain_scale", "scale"]))

    return {
        "rotation_offset": build_rotation_offset(source_metadata),
        "unit_conversion": {
            "translation": "mm -> m",
            "translation_velocity": "mm/s -> m/s",
            "translation_acceleration": "mm/s^2 -> m/s^2",
            "rotation": "deg -> rad",
            "rotation_velocity": "deg/s -> rad/s",
            "rotation_acceleration": "deg/s^2 -> rad/s^2",
            "note": (
                "Unit conversion is necessary for the application of the DMP in simulation. "
                "Therefore, the trajectories must be adjusted to the coordinate system used before being adapted."
            ),
        },
        "coordinate_transformation": {
            "applied": True,
            "translation_sign": -1.0,
            "rotation_sign": -1.0,
            "note": "Sign reversal during the coordinate system adjustment was applied after offset and unit transformation, but before DMP fit.",
        },
        "dmp.params": {
            "dt": DEFAULT_EXPECTED_DT_SOURCE,
            "rbfs": {
                "num_rbfs": num_rbfs,
                "kernel": "gaussian",
            },
            "gains": {
                "scale": gain_scale,
                "fixed": True,
            },
            "tau": {
                "scale": 1.0,
                "fixed": True,
            },
            "weight_scale": 1.0,
        },
        "n_samples": n_samples,
        "duration_s": duration_s,
    }


def build_file_entry(combined_npz: Path, combined_profile: NpzProfile, cfg: TransferConfig) -> dict[str, Any]:
    translation_keys = [key for key in combined_profile.keys if key.startswith("translation_")]
    rotation_keys = [key for key in combined_profile.keys if key.startswith("rotation_")]

    return {
        "name": combined_npz.stem,
        "path": metadata_path_for(combined_npz, cfg),
        "file_format": "npz",
        "description": (
            "Combined DMP parameter archive for one demonstrated run. "
            "The file contains translation and rotation DMP arrays copied without numerical modification from the source NPZ files."
        ),
        "contains": ["translation_dmp", "rotation_dmp"],
        "source_archives": ["artifacts/dmp/theta_translation.npz", "artifacts/dmp/theta_rotation.npz"],
        "shape": [
            [combined_profile.shapes[key] for key in translation_keys],
            [combined_profile.shapes[key] for key in rotation_keys],
        ],
        "axis_order": [translation_keys, rotation_keys],
        "dtype": {
            key: combined_profile.dtypes[key]
            for key in combined_profile.keys
        },
        "num_frames": None,
        "allow_pickle": combined_profile.allow_pickle_required,
    }


def build_intermediate_steps(
    run_target: Path,
    theta_rotation_target: Path,
    theta_translation_target: Path,
) -> list[dict[str, Any]]:
    return [
        {
            "name": "theta_rotation.npz",
            "path": artifact_relative_path(theta_rotation_target, run_target),
            "stored": True,
            "role": "intermediate_fit",
            "description": "Fitted DMP values for the rod rotation.",
        },
        {
            "name": "theta_translation.npz",
            "path": artifact_relative_path(theta_translation_target, run_target),
            "stored": True,
            "role": "intermediate_fit",
            "description": "Fitted DMP values for the rod translation.",
        },
    ]


def build_quality_template(source_metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Füllt die DMP-Qualitätssektion aus metadata.yaml.

    Erwartete Quelle, typischerweise in metadata.yaml:
    metrics:
      score_mean_nrmse: ...
      translation:
        rmse: ...
        mae: ...
        nrmse: ...
      rotation:
        rmse: ...
        mae: ...
        nrmse: ...

    RMSE und MAE werden als komponentenweise Werte gespeichert, da Translation und
    Rotation verschiedene Einheiten besitzen. Der numerische score verwendet den
    mittleren NRMSE-Wert aus score_mean_nrmse.
    """
    metadata_yaml = source_metadata.get("metadata_yaml", {}) if isinstance(source_metadata, dict) else {}
    metrics = metadata_yaml.get("metrics", {}) if isinstance(metadata_yaml, dict) else {}

    translation = metrics.get("translation", {}) if isinstance(metrics, dict) else {}
    rotation = metrics.get("rotation", {}) if isinstance(metrics, dict) else {}

    translation_rmse = as_float_or_none(translation.get("rmse")) if isinstance(translation, dict) else None
    rotation_rmse = as_float_or_none(rotation.get("rmse")) if isinstance(rotation, dict) else None
    translation_mae = as_float_or_none(translation.get("mae")) if isinstance(translation, dict) else None
    rotation_mae = as_float_or_none(rotation.get("mae")) if isinstance(rotation, dict) else None
    translation_nrmse = as_float_or_none(translation.get("nrmse")) if isinstance(translation, dict) else None
    rotation_nrmse = as_float_or_none(rotation.get("nrmse")) if isinstance(rotation, dict) else None
    score_mean_nrmse = as_float_or_none(metrics.get("score_mean_nrmse")) if isinstance(metrics, dict) else None

    fit_successful = all(
        value is not None
        for value in [translation_rmse, rotation_rmse, translation_mae, rotation_mae]
    )

    status = "passed" if fit_successful else "not_evaluated"

    notes = None
    if translation_nrmse is not None or rotation_nrmse is not None:
        notes = {
            "reconstruction_nrmse": {
                "translation": translation_nrmse,
                "rotation": rotation_nrmse,
                "unit": "1"
            }
        }

    return {
        "status": status,
        "score": score_mean_nrmse,
        "metrics": [
            {
                "name": "reconstruction_rmse",
                "value": {
                    "translation": translation_rmse,
                    "rotation": rotation_rmse
                },
                "unit": {
                    "translation": "m",
                    "rotation": "rad"
                },
                "description": "Root mean squared reconstruction error between trimmed and reconstructed trajectory."
            },
            {
                "name": "reconstruction_mae",
                "value": {
                    "translation": translation_mae,
                    "rotation": rotation_mae
                },
                "unit": {
                    "translation": "m",
                    "rotation": "rad"
                },
                "description": "Maximum absolute reconstruction error."
            },
            {
                "name": "fit_successful",
                "value": fit_successful,
                "unit": None,
                "description": "Indicates whether DMP fitting completed successfully."
            }
        ],
        "exclusion_reason": None,
        "notes": notes
    }

def build_dmp_metadata(
    discovery: DmpRunDiscovery,
    run_target: Path,
    combined_npz: Path,
    combined_profile: NpzProfile,
    translation_profile: NpzProfile,
    theta_rotation_target: Path,
    theta_translation_target: Path,
    rollout_csv_target: Path,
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
            build_file_entry(combined_npz, combined_profile, cfg)
        ],
        "derived_from": [
            {
                "relation": "wasDerivedFrom",
                "processing_level": "trimmed",
                "metadata_path": f"{DATASET_NAME}/derived/representation/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_trimmed.meta.json",
                "data_path": f"{DATASET_NAME}/derived/representation/{discovery.skill_id}/{discovery.run_id}/{discovery.run_id}_trimmed.csv",
                "description": "DMP parameters were fitted from the trimmed trajectory.",
            }
        ],
        "processing": {
            "activity_type": "dmp_fitting",
            "stage": "dmp",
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
            "parameters": build_parameters(
                discovery.source_metadata,
                combined_profile,
                translation_profile,
                rollout_csv_target,
            ),
        },
        "intermediate_steps": build_intermediate_steps(
            run_target,
            theta_rotation_target,
            theta_translation_target,
        ),
        "quality": build_quality_template(discovery.source_metadata),
        "notes": f"Metadata generated during structural transfer from legacy DMP fit layout. Generated at {created_at}.",
    }


# -----------------------------------------------------------------------------
# Transfer
# -----------------------------------------------------------------------------

def transfer_run(discovery: DmpRunDiscovery, cfg: TransferConfig) -> None:
    run_target = cfg.target_representation_root / discovery.skill_id / discovery.run_id
    artifacts_dmp = run_target / "artifacts" / "dmp"

    combined_npz = run_target / f"{discovery.run_id}_dmp.npz"
    metadata_json = run_target / f"{discovery.run_id}_dmp.meta.json"

    theta_rotation_src = discovery.run_source / "theta_rotation_dmp.npz"
    theta_translation_src = discovery.run_source / "theta_translation_dmp.npz"
    rollout_csv_src = discovery.run_source / "dmp_rollout.csv"
    rollout_png_src = discovery.run_source / "dmp_rollout.png"
    metadata_yaml_src = discovery.run_source / "metadata.yaml"

    theta_rotation_target = artifacts_dmp / "theta_rotation.npz"
    theta_translation_target = artifacts_dmp / "theta_translation.npz"
    rollout_csv_target = artifacts_dmp / "dmp_rollout.csv"
    rollout_png_target = artifacts_dmp / "dmp_rollout.png"
    metadata_yaml_target = artifacts_dmp / "metadata.yaml"

    # Artefakte unverändert kopieren, inklusive Umbenennung der theta-Dateien.
    copy_file(theta_rotation_src, theta_rotation_target, cfg)
    copy_file(theta_translation_src, theta_translation_target, cfg)

    if rollout_csv_src.exists():
        copy_file(rollout_csv_src, rollout_csv_target, cfg)
    if rollout_png_src.exists():
        copy_file(rollout_png_src, rollout_png_target, cfg)
    if metadata_yaml_src.exists():
        copy_file(metadata_yaml_src, metadata_yaml_target, cfg)

    # Finales Datenobjekt erzeugen: reine Zusammenführung ohne numerische Transformation.
    combined_profile = combine_npz_files(theta_translation_src, theta_rotation_src, combined_npz, cfg)
    translation_profile = profile_npz(theta_translation_src)

    metadata = build_dmp_metadata(
        discovery=discovery,
        run_target=run_target,
        combined_npz=combined_npz,
        combined_profile=combined_profile,
        translation_profile=translation_profile,
        theta_rotation_target=theta_rotation_target,
        theta_translation_target=theta_translation_target,
        rollout_csv_target=rollout_csv_target,
        cfg=cfg,
    )
    write_json(metadata_json, metadata, cfg)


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

    discoveries = discover_runs(cfg.source_root, catalog_lookup)
    if not discoveries:
        print("Keine DMP-Runs gefunden. Erwartet werden theta_rotation_dmp.npz und theta_translation_dmp.npz pro Run.")
        return

    print(f"Gefundene DMP-Runs: {len(discoveries)}")
    for i, discovery in enumerate(discoveries, start=1):
        print(
            f"[{i}/{len(discoveries)}] {discovery.skill_id}/{discovery.run_id} -> "
            f"{discovery.skill_id}/{discovery.run_id}"
        )
        transfer_run(discovery, cfg)

    print("DMP-Übertragung abgeschlossen.")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kopiert DMP-Artefakte in die neue representation-Struktur und erzeugt ein kombiniertes <run_id>_dmp.npz mit Metadaten."
    )
    parser.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Pfad zu DMP-fit_v-04_final",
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
        "--overwrite",
        action="store_true",
        help="Ersetzt vorhandene Metadaten und kombinierte NPZ-Dateien. Identische kopierte Artefakte werden anhand der Dateigröße übersprungen.",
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
    )
    transfer_all(cfg)


if __name__ == "__main__":
    main()
