"""
Handle in-session QC artifacts after manual run validation.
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
    Finalize in-session QC data after run validation.

    Valid run
    ---------
    The QC data remain in the regular derived directory.

    Invalid run
    -----------
    The QC data are moved into the invalid RAW run directory.
    The temporary derived run directory is removed afterwards.
    """

    qc_dir = Path(
        qc_dir
    )

    derived_run_dir = Path(
        derived_run_dir
    )

    # -------------------------------------------------------------------------
    # Valid run
    #
    # QC belongs permanently to the derived dataset.
    # Nothing has to be moved or deleted.
    # -------------------------------------------------------------------------

    if valid:
        return

    # -------------------------------------------------------------------------
    # Invalid run
    # -------------------------------------------------------------------------

    if invalid_run_dir is None:
        raise ValueError(
            "invalid_run_dir is required "
            "for an invalid run."
        )

    invalid_run_dir = Path(
        invalid_run_dir
    )

    # If no QC data were generated, simply clean up a potentially
    # empty derived run directory.
    if not qc_dir.exists():

        if derived_run_dir.exists():
            shutil.rmtree(
                derived_run_dir
            )

        return

    # -------------------------------------------------------------------------
    # Move QC next to the invalid RAW data.
    # -------------------------------------------------------------------------

    target_qc_dir = (
        invalid_run_dir
        / "in_session_qc"
    )

    if target_qc_dir.exists():
        raise FileExistsError(
            "Invalid-run QC target "
            f"already exists: {target_qc_dir}"
        )

    shutil.move(
        str(qc_dir),
        str(target_qc_dir),
    )

    # -------------------------------------------------------------------------
    # Remove remaining derived structure.
    #
    # An invalid run must not appear in the regular derived dataset.
    # -------------------------------------------------------------------------

    if derived_run_dir.exists():
        shutil.rmtree(
            derived_run_dir
        )