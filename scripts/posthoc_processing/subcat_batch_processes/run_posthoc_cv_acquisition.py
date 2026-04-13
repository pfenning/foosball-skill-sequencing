from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def run_cv_acquisition_for_run(
    *,
    repo_root: Path,
    run_dir: Path,
    target_run_dir: Path,
    run_script: Path,
    no_plots: bool = False,
) -> Path:
    """
    Führt den bestehenden CV-Acquisition-Schritt für einen einzelnen Run aus.

    Erwartetes Verhalten des externen Skripts:
    - verarbeitet einen vorhandenen Run via --process-existing
    - schreibt Ergebnisse nach --output-dir

    Rückgabe:
        target_run_dir
    """
    repo_root = Path(repo_root).expanduser().resolve()
    run_dir = Path(run_dir).expanduser().resolve()
    target_run_dir = Path(target_run_dir).expanduser().resolve()
    run_script = Path(run_script).expanduser().resolve()

    if not repo_root.exists():
        raise FileNotFoundError(f"repo_root not found: {repo_root}")
    if not run_dir.exists():
        raise FileNotFoundError(f"run_dir not found: {run_dir}")
    if not run_script.exists():
        raise FileNotFoundError(f"run_script not found: {run_script}")

    target_run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(run_script),
        "--process-existing",
        str(run_dir),
        "--output-dir",
        str(target_run_dir),
    ]

    if no_plots:
        cmd.append("--no-plot")

    result = subprocess.run(cmd, cwd=str(repo_root))
    if result.returncode != 0:
        raise RuntimeError(f"CV acquisition failed with return code {result.returncode}")

    return target_run_dir