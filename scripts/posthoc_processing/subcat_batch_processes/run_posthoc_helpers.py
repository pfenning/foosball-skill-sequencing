


from pathlib import Path

PIPELINE_ORDER = [
    "cv_acquisition",
    "ball_detection",
    "state_space_creation",
    "filtering",
]

def find_run_dirs(root: Path) -> list[Path]:
    """
    Unterstützt zwei Eingabestrukturen:

    1) Session-/Batch-Root:
       <root>/
           skill_001/
               <run_id>/
           skill_002/
               <run_id>/

    2) Direkter Run-Ordner:
       <root>/frames.csv
       <root>/raw_chunks/
    """
    run_dirs: list[Path] = []

    if not root.exists():
        raise FileNotFoundError(f"Root path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root}")

    # Direkter Run
    if (root / "frames.csv").exists() and (root / "raw_chunks").is_dir():
        return [root]

    # Batch-Root
    for skill_dir in sorted(root.glob("skill_*")):
        if not skill_dir.is_dir():
            continue
        skill_run_dirs = sorted(p for p in skill_dir.iterdir() if p.is_dir())
        run_dirs.extend(skill_run_dirs)

    return run_dirs


def _resolve_target_run_dir(*, input_root: Path, output_root: Path, run_dir: Path) -> Path:
    """
    Wenn input_root direkt ein Run ist, dann ist output_root selbst das Zielverzeichnis.
    Sonst wird die relative skill/run-Struktur unter output_root gespiegelt.
    """
    if input_root == run_dir:
        return output_root

    rel = run_dir.relative_to(input_root)
    return output_root / rel


def _get_steps_to_run(start_at: str) -> list[str]:
    start_idx = PIPELINE_ORDER.index(start_at)
    return PIPELINE_ORDER[start_idx:]

