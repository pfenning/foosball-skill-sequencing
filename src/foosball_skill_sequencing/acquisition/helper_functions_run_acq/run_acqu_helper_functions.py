
from datetime import datetime

import yaml
from pathlib import Path
import sys
import subprocess
import os


def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
    data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
    network_root = Path(data["network_dataset_path"]["raw_data_root"])
    local_root = Path(data["local_dataset_path"]["data_root"])
    return local_root, network_root


def open_file(path: Path):
    path = Path(path)
    if not path.exists():
        return

    if sys.platform.startswith("win"):
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


def resolve_run_dir_from_user_path(p: Path) -> Path:
    """
    Akzeptiert:
      - run_dir (enthält raw_chunks/ oder raw_frames_png/)
      - raw_chunks/ (direkt)
      - raw_frames_png/ (direkt)
    Gibt immer run_dir zurück.

    Validiert minimal die erwartete Struktur für offline CV.
    """
    p = p.expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"--process-existing path does not exist: {p}")

    if p.is_dir() and p.name == "raw_chunks":
        run_dir = p.parent
    elif p.is_dir() and p.name == "raw_frames_png":
        run_dir = p.parent
    else:
        run_dir = p

    # Wenn User auf derived/.../<run-id> zeigt: mappe zurück auf raw/.../<run-id>
    try:
        layout = infer_layout_from_run_dir(run_dir)
        candidate_raw = layout.raw.run_dir
        if candidate_raw != run_dir and (candidate_raw / "raw_chunks").exists():
            run_dir = candidate_raw
    except Exception:
        pass

    raw_chunks_dir = run_dir / "raw_chunks"
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(
            "Could not find raw_chunks in resolved run_dir.\n"
            f"  given: {p}\n"
            f"  resolved run_dir: {run_dir}\n"
            f"  expected: {raw_chunks_dir}"
        )
    return run_dir


def _yaml_load(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _yaml_dump(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _set_if_missing(d: dict, key: str, value) -> None:
    if key not in d or d[key] in ("", None):
        d[key] = value

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")



# ----------------
# metadata
#------------------

def update_skill_metadata_once(
    *,
    skill_meta_path: Path,
    session_id: str,
    skill_id: str,
    skill_index: int,
    skill_duration: int,
) -> None:
    """
    Ergänzt nur machine-written Header in der Skill-Metadaten-Datei.
    Wird idealerweise nur beim Anlegen eines neuen Skills aufgerufen.
    Überschreibt keine manuellen Felder.
    """
    skill_dict = _yaml_load(skill_meta_path)

    skill_dict.setdefault("session", {})
    _set_if_missing(skill_dict["session"], "session_id", session_id)

    skill_dict.setdefault("skill", {})
    _set_if_missing(skill_dict["skill"], "skill_id", skill_id)
    _set_if_missing(skill_dict["skill"], "skill_index", int(skill_index))
    _set_if_missing(skill_dict["skill"], "created_at", datetime.now(_TZ).isoformat())
    _set_if_missing(skill_dict["skill"], "duration-s", skill_duration)

    _yaml_dump(skill_meta_path, skill_dict)  # TODO: muss zu .json werden!!! (an skill_logging_file.json anpassen)




def update_run_metadata_header(
    *,
    run_meta_path: Path,
    session_id: str,
    skill_id: str,
    skill_index: int,
    run_id: str,
    run_index_session: int,
    run_index_within_skill: int,
) -> dict:
    """
    Ergänzt run-level Header (session/skill/run). Manuelle Notizen bleiben unangetastet.
    Gibt das geladene+aktualisierte dict zurück (für spätere Erweiterungen wie posthoc_cv).
    """
    meta = _yaml_load(run_meta_path)

    meta.setdefault("session", {})
    _set_if_missing(meta["session"], "session_id", session_id)

    meta.setdefault("skill", {})
    _set_if_missing(meta["skill"], "skill_id", skill_id)
    _set_if_missing(meta["skill"], "skill_index", int(skill_index))

    meta.setdefault("run", {})
    _set_if_missing(meta["run"], "run_id", run_id)
    _set_if_missing(meta["run"], "run_index_session", int(run_index_session))
    _set_if_missing(meta["run"], "run_index_within_skill", int(run_index_within_skill))

    _yaml_dump(run_meta_path, meta)
    return meta

#
# def write_posthoc_cv_block(
#     *,
#     run_meta_path: Path,
#     meta_dict: dict,
#     cv_total_runtime_s: float,
#     n_frames_processed: int,
#     started_at_iso: str,
#     finished_at_iso: str,
# ) -> None:
#     """
#     Schreibt/aktualisiert den posthoc_cv Block. Das ist explizit auto-generated und darf überschrieben werden.
#     """
#     meta_dict["posthoc_cv"] = {
#         "total_runtime_s": float(round(cv_total_runtime_s, 6)),
#         "n_frames_processed": int(n_frames_processed),
#         "mean_time_per_frame_s": float(round(cv_total_runtime_s / max(int(n_frames_processed), 1), 9)),
#         "started_at": started_at_iso,
#         "finished_at": finished_at_iso,
#     }
#     _yaml_dump(run_meta_path, meta_dict)
