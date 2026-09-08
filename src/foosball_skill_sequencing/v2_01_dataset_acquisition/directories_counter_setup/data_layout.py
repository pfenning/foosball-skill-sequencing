"""
Dataset path definitions for acquisition and derived data.

This module only defines and creates paths.
It contains no camera or counter logic.
"""

from dataclasses import dataclass
from pathlib import Path

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.directories_counter_setup.utilities.data_paths import (
    ensure_directory,
)


@dataclass(frozen=True)
class SessionLayout:
    """Paths belonging to one acquisition session."""

    session_dir: Path
    invalid_skills_dir: Path
    in_session_logging_dir: Path

    def create_directories(self) -> None:
        """Create all session-level directories."""
        for path in (
            self.session_dir,
            self.invalid_skills_dir,
            self.in_session_logging_dir,
        ):
            ensure_directory(path)


@dataclass(frozen=True)
class RawPaths:
    """Raw acquisition paths belonging to one run."""

    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path


@dataclass(frozen=True)
class DerivedPaths:
    """Derived-data and quality-control paths belonging to one run."""

    run_dir: Path
    state_detection_dir: Path
    qc_dir: Path
    rod_cv_plots_dir: Path


@dataclass(frozen=True)
class MetadataPaths:
    """Metadata paths associated with one run and its skill."""

    run_json: Path
    skill_logging_json: Path


@dataclass(frozen=True)
class RunLayout:
    """Collection of all dataset paths belonging to one run."""

    raw: RawPaths
    derived: DerivedPaths
    metadata: MetadataPaths

    def create_directories(self) -> None:
        """Create all directories required for one run."""
        for path in (
            self.raw.run_dir,
            self.raw.raw_chunks_dir,
            self.derived.run_dir,
            self.derived.state_detection_dir,
            self.derived.rod_cv_plots_dir,
            self.metadata.skill_logging_json.parent,
        ):
            ensure_directory(path)

    def create_raw_directories(
            self,
    ) -> None:
        """Create only the RAW directories of a valid run."""

        ensure_directory(
            self.raw.run_dir
        )

        ensure_directory(
            self.raw.raw_chunks_dir
        )


@dataclass(frozen=True)
class InvalidRunLayout:
    """Paths belonging to one invalid acquisition run."""

    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path
    run_json: Path

    def create_directories(
        self,
    ) -> None:
        """Create directories required for an invalid run."""

        ensure_directory(
            self.run_dir
        )

        ensure_directory(
            self.raw_chunks_dir
        )


def build_session_layout(
    data_root: Path,
    session_id: str,
) -> SessionLayout:
    """Construct all paths belonging to one acquisition session."""
    session_dir = data_root / "demonstration" / session_id

    return SessionLayout(
        session_dir=session_dir,
        invalid_skills_dir=session_dir / "invalid_skills",
        in_session_logging_dir=session_dir / "in_session_logging",
    )


def build_run_layout(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> RunLayout:
    """
    Construct all paths belonging to one acquisition run.

    This function only constructs paths and does not create directories.
    """
    session = build_session_layout(data_root, session_id)

    run_dir = session.session_dir / skill_id / run_id

    raw = RawPaths(
        run_dir=run_dir,
        raw_chunks_dir=run_dir / "raw_chunks",
        # frames_csv=run_dir / "frames.csv",
        frames_csv=run_dir /  f"{run_id}_frames.csv",
    )

    derived_run_dir = data_root / "derived" / session_id/ "trajectory" / skill_id / run_id
    artifacts_dir = derived_run_dir / "artifacts"
    qc_dir = artifacts_dir / "in_session_qc"

    derived = DerivedPaths(
        run_dir=derived_run_dir,
        state_detection_dir=artifacts_dir / "state_detection",
        qc_dir=qc_dir,
        rod_cv_plots_dir=qc_dir / "rod_cv_plots",
    )

    metadata = MetadataPaths(
        run_json=run_dir / f"{run_id}_raw.meta.json",
        skill_logging_json=(
            session.in_session_logging_dir
            / f"{skill_id}_logging_file.json"
        ),
    )

    return RunLayout(
        raw=raw,
        derived=derived,
        metadata=metadata,
    )


def build_invalid_run_layout(
    *,
    session_layout: SessionLayout,
    skill_id: str,
    run_id: str,
    frames_filename: str,
    metadata_filename: str,
) -> InvalidRunLayout:
    """
    Construct the final location of an invalid run.

    File names are taken from the regular run layout so that
    valid and invalid runs use exactly the same naming convention.
    """

    run_dir = (
        session_layout.invalid_skills_dir
        / skill_id
        / run_id
    )

    return InvalidRunLayout(
        run_dir=run_dir,

        raw_chunks_dir=(
            run_dir
            / "raw_chunks"
        ),

        frames_csv=(
            run_dir
            / frames_filename
        ),

        run_json=(
            run_dir
            / metadata_filename
        ),
    )

# =============================================================================
# Posthoc processing layout
# =============================================================================

POSTHOC_LEVELS = (
    "trajectory",
    "filtered",
    "segmented",
    "representation",
)

POSTHOC_LEVEL_DIRS = {
    "trajectory": "02_trajectory",
    "filtered": "03_filtered",
    "segmented": "04_segmented",
    "representation": "05_representation",
}


@dataclass(frozen=True)
class ProcessingLevelPaths:
    """
    Paths belonging to one run at one posthoc processing level.

    Uniform structure:

        derived/<session>/<processing_level>/<skill>/<run>/

    Only the trajectory level contains persistent artifacts because
    computer-vision intermediate results belong to that level.
    """

    run_dir: Path
    data_file: Path | None
    metadata_file: Path

    artifacts_dir: Path | None = None
    state_detection_dir: Path | None = None
    qc_dir: Path | None = None

    def create_directories(
        self,
    ) -> None:
        """
        Create only directories required by the posthoc pipeline.

        Important:
        in_session_qc is NOT created or used here. It belongs to the
        acquisition/QC workflow and must remain independent from posthoc
        processing.
        """

        ensure_directory(
            self.run_dir
        )

        if self.state_detection_dir is not None:
            ensure_directory(
                self.state_detection_dir
            )


def build_processing_level_paths(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    processing_level: str,
) -> ProcessingLevelPaths:
    """
    Construct paths for one posthoc processing level.

    Structure:

        derived/
        └── <session>/
            └── <processing_level>/
                └── <skill>/
                    └── <run>/

    The trajectory level retains the existing artifact structure:

        artifacts/
        ├── state_detection/
        └── in_session_qc/

    This function only defines paths. It does not perform processing.
    """

    if processing_level not in POSTHOC_LEVELS:
        raise ValueError(
            f"Unknown processing level '{processing_level}'. "
            f"Expected one of {POSTHOC_LEVELS}."
        )

    processing_dir = POSTHOC_LEVEL_DIRS[
        processing_level
    ]

    run_dir = (
        Path(data_root)
        / "derived"
        / session_id
        / processing_dir
        / skill_id
        / run_id
    )

    # trajectory, filtered and segmented each have one canonical CSV.
    # representation may contain several files for one DMP parameterization.
    if processing_level == "representation":
        data_file = None
    else:
        data_file = (
            run_dir
            / f"{run_id}_{processing_level}.csv"
        )

    metadata_file = (
        run_dir
        / f"{run_id}_{processing_level}.meta.json"
    )

    if processing_level == "trajectory":

        artifacts_dir = (
            run_dir
            / "artifacts"
        )

        state_detection_dir = (
            artifacts_dir
            / "state_detection"
        )

        # This path may already exist because QC was performed
        # during acquisition. Posthoc processing must never use
        # it as an input.
        qc_dir = (
            artifacts_dir
            / "in_session_qc"
        )

    else:

        artifacts_dir = None
        state_detection_dir = None
        qc_dir = None

    return ProcessingLevelPaths(
        run_dir=run_dir,
        data_file=data_file,
        metadata_file=metadata_file,
        artifacts_dir=artifacts_dir,
        state_detection_dir=state_detection_dir,
        qc_dir=qc_dir,
    )