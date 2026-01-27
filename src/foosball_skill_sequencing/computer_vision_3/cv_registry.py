import json
from pathlib import Path
from typing import Dict, Any


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def local_run_root(artifacts_root: Path, run_id: str) -> Path:
    return artifacts_root / "cv" / f"cv_{run_id}"

def write_active_cv_pointer(artifacts_root: Path, run_id: str) -> Path:
    reg = ensure_dir(artifacts_root / "cv" / "registry")
    pointer_path = reg / "active_cv_pointer.json"
    pointer_path.write_text(json.dumps({"run_id": run_id}, indent=2, ensure_ascii=False), encoding="utf-8")
    return pointer_path


def append_cv_index(artifacts_root: Path, entry: Dict[str, Any]) -> Path:
    reg = ensure_dir(artifacts_root / "cv" / "registry")
    idx = reg / "cv_runs_index.jsonl"
    with idx.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return idx


# def write_local_run_metadata(artifacts_root: Path, run_id: str, payload: Dict[str, Any]) -> Path:
#     run_dir = ensure_dir(artifacts_root / "cv" / f"cv_{run_id}")
#     path = run_dir / "metadata_cv_local.json"
#     path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
#     return path

def write_local_json_artifact(artifacts_root: Path, run_id: str, name: str, payload: Dict[str, Any]) -> Path:
    run_dir = ensure_dir(local_run_root(artifacts_root, run_id))
    json_dir = ensure_dir(run_dir / "json")
    path = json_dir / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

def ensure_local_subdirs(artifacts_root: Path, run_id: str) -> Dict[str, Path]:
    run_dir = ensure_dir(local_run_root(artifacts_root, run_id))
    return {
        "run_dir": run_dir,
        "arrays": ensure_dir(run_dir / "arrays"),
        "images": ensure_dir(run_dir / "images"),
        "json": ensure_dir(run_dir / "json"),
    }