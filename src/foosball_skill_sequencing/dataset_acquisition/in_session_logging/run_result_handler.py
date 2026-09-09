"""
Finalize in-session quality-control artifacts after manual run validation.
"""

from pathlib import Path
import shutil


def finalize_in_session_qc(
    *,
    valid: bool,
    qc_dir: Path,
    derived_run_dir: Path,
    invalid_run_dir: Path | None = None,
) -> None:
    """
    Finalize in-session quality-control artifacts after run validation.
    For valid runs, the QC artifacts remain in the regular derived run directory.
    For invalid runs, the QC artifacts are moved to the corresponding invalid raw run directory. The temporary derived run directory is removed afterwards.

    :param valid: Whether the acquisition run was classified as valid.
    :param qc_dir: Directory containing the in-session QC artifacts.
    :param derived_run_dir: Derived run directory created during acquisition.
    :param invalid_run_dir: Final raw-data directory of the invalid run. Required only if ``valid`` is False.
    """

    qc_dir = Path(qc_dir)
    derived_run_dir = Path(derived_run_dir)

    # Valid-run QC artifacts remain permanently in the regular derived dataset.
    if valid: return

    # Invalid runs require a target directory in the invalid-data structure.
    if invalid_run_dir is None:
        raise ValueError("invalid_run_dir is required for an invalid run.")

    invalid_run_dir = Path(invalid_run_dir)

    # If no QC artifacts were generated, remove any remaining temporary derived run directory.
    if not qc_dir.exists():
        if derived_run_dir.exists(): shutil.rmtree(derived_run_dir)
        return

    # Move the QC artifacts next to the raw data of the invalid run.
    target_qc_dir = (invalid_run_dir / "in_session_qc")

    if target_qc_dir.exists():
        raise FileExistsError(f"Invalid-run QC target already exists: {target_qc_dir}")

    shutil.move(str(qc_dir),str(target_qc_dir))

    # Remove the remaining derived structure so that invalid runs do not appear in the regular derived dataset.
    if derived_run_dir.exists(): shutil.rmtree(derived_run_dir)