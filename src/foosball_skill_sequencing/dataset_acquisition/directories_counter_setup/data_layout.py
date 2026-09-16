"""
Dataset path definitions for acquisition and posthoc processing.
This module defines dataset paths and directory layouts only. It contains no camera, acquisition-state, or counter logic.
"""

from dataclasses import dataclass
from pathlib import Path

from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.utilities.data_paths import (
    ensure_directory,
)


@dataclass(frozen=True)
class SessionLayout:
    """
    Paths associated with one acquisition session.

    :attribute session_dir: Root directory of the acquisition session.
    :attribute invalid_skills_dir: Directory containing invalid runs grouped by skill.
    :attribute in_session_logging_dir: Directory containing session-level skill logging files.
    """

    session_dir: Path
    invalid_skills_dir: Path
    in_session_logging_dir: Path

    def create_directories(self) -> None:
        """
        Create all directories required at session level.
        """
        for path in (
            self.session_dir,
            self.invalid_skills_dir,
            self.in_session_logging_dir,
        ):
            ensure_directory(path)


@dataclass(frozen=True)
class RawPaths:
    """
    Raw acquisition paths associated with one run.

    :attribute run_dir: Root directory of the raw run.
    :attribute raw_chunks_dir: Directory containing the recorded NumPy frame chunks.
    :attribute frames_csv: Frame-timestamp CSV associated with the run.
    """

    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path


@dataclass(frozen=True)
class DerivedPaths:
    """
    Derived-data and acquisition-QC paths associated with one run.

    :attribute run_dir: Root directory of the derived trajectory data.
    :attribute state_detection_dir: Directory containing state-detection artifacts.
    :attribute qc_dir: Directory containing in-session quality-control artifacts.
    :attribute rod_cv_plots_dir: Directory containing rod computer-vision QC plots.
    """

    run_dir: Path
    state_detection_dir: Path
    qc_dir: Path
    rod_cv_plots_dir: Path


@dataclass(frozen=True)
class MetadataPaths:
    """
    Metadata paths associated with one run and its skill.

    :attribute run_json: Run-specific raw-data metadata file.
    :attribute skill_logging_json: Session-level logging file of the corresponding skill.
    """

    run_json: Path
    skill_logging_json: Path


@dataclass(frozen=True)
class RunLayout:
    """
    Collection of all dataset paths associated with one acquisition run.
    """

    raw: RawPaths
    derived: DerivedPaths
    metadata: MetadataPaths

    def create_directories(self) -> None:
        """
        Create all directories required for one acquisition run.
        """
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
        """
        Create only the raw-data directories of a valid acquisition run.
        """

        ensure_directory(self.raw.run_dir)
        ensure_directory(self.raw.raw_chunks_dir)


@dataclass(frozen=True)
class InvalidRunLayout:
    """
    Paths associated with one invalid acquisition run.

    :attribute run_dir: Root directory of the invalid run.
    :attribute raw_chunks_dir: Directory containing the recorded NumPy frame chunks.
    :attribute frames_csv: Frame-timestamp CSV associated with the invalid run.
    :attribute run_json: Run-specific raw-data metadata file.
    """

    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path
    run_json: Path

    def create_directories(
        self,
    ) -> None:
        """
        Create the directories required for an invalid acquisition run.
        """

        ensure_directory(self.run_dir)
        ensure_directory(self.raw_chunks_dir)


def build_session_layout(
    data_root: Path,
    session_id: str,
) -> SessionLayout:
    """
    Construct all paths associated with one acquisition session.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.

    :return SessionLayout: Session-level directory layout.
    """
    session_dir = data_root / "demonstration" / session_id

    return SessionLayout(session_dir=session_dir,
                         invalid_skills_dir=session_dir / "invalid_skills",
                         in_session_logging_dir=session_dir / "in_session_logging"
                         )


def build_run_layout(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
) -> RunLayout:
    """
    Construct all acquisition and derived paths associated with one run.
    This function only constructs paths and does not create directories.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.

    :return RunLayout: Complete path layout of the acquisition run.
    """
    session = build_session_layout(data_root, session_id)
    run_dir = session.session_dir / skill_id / run_id

    raw = RawPaths(
        run_dir=run_dir,
        raw_chunks_dir=run_dir / "raw_chunks",
        # Alternative legacy naming without the run ID prefix.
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
        skill_logging_json=(session.in_session_logging_dir/ f"{skill_id}_logging_file.json"))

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
    Construct the final path layout of an invalid acquisition run.

    File names are inherited from the regular run layout so that valid and invalid runs follow the same naming convention.

    :param session_layout: Path layout of the associated acquisition session.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.
    :param frames_filename: File name of the frame-timestamp CSV.
    :param metadata_filename: File name of the run-specific metadata file.

    :return InvalidRunLayout: Path layout of the invalid run.
    """

    run_dir = session_layout.invalid_skills_dir/ skill_id / run_id

    return InvalidRunLayout(run_dir=run_dir,
                            raw_chunks_dir=run_dir / "raw_chunks",
                            frames_csv=run_dir/ frames_filename,
                            run_json=run_dir/ metadata_filename,
                            )


# Posthoc processing levels and their numbered directory names.

POSTHOC_LEVELS = (
    "trajectory",
    "filtered",
    "segmented",
    "representation",
)

POSTHOC_LEVEL_DIRS = {
    "trajectory": "trajectory",
    "filtered": "filtered",
    "segmented": "segmented",
    "representation": "representation",
}

# POSTHOC_LEVEL_DIRS = {
#     "trajectory": "02_trajectory",
#     "filtered": "03_filtered",
#     "segmented": "04_segmented",
#     "representation": "05_representation",
# }


@dataclass(frozen=True)
class ProcessingLevelPaths:
    """
    Paths associated with one run at one posthoc processing level.

    The general directory structure is
        derived/<session>/<processing_level>/<skill>/<run>/
    Persistent computer-vision artifacts are associated only with the trajectory level.

    :attribute run_dir: Root directory of the processing result for the run.
    :attribute data_file: Canonical data file of the processing level, if applicable.
    :attribute metadata_file: Metadata file associated with the processing result.
    :attribute artifacts_dir: Optional artifact directory of the processing level.
    :attribute state_detection_dir: Optional directory containing state-detection artifacts.
    :attribute qc_dir: Optional path of the acquisition-time QC directory.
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
        Create only directories required by the posthoc processing pipeline.

        The ``in_session_qc`` directory is not created or used during posthoc processing because it belongs exclusively to the acquisition and in-session quality-control workflow.
        """

        ensure_directory(self.run_dir)
        if self.state_detection_dir is not None: ensure_directory(self.state_detection_dir)


def build_processing_level_paths(
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    processing_level: str,
) -> ProcessingLevelPaths:
    """
    Construct paths for one posthoc processing level.
    The general directory structure is
        derived/
        └── <session>/
            └── <processing_level>/
                └── <skill>/
                    └── <run>/

    The trajectory level additionally retains the artifact structure
        artifacts/
        ├── state_detection/
        └── in_session_qc/

    This function only defines paths and performs no processing.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param skill_id: Skill identifier.
    :param run_id: Run identifier.
    :param processing_level: Posthoc processing level.

    :return ProcessingLevelPaths: Path layout of the requested processing level.
    """

    if processing_level not in POSTHOC_LEVELS:
        raise ValueError(f"Unknown processing level '{processing_level}'. Expected one of {POSTHOC_LEVELS}.")

    processing_dir = POSTHOC_LEVEL_DIRS[processing_level]

    run_dir = (Path(data_root) / "derived" / session_id / processing_dir / skill_id / run_id)

    # Trajectory, filtered, and segmented levels contain one canonical CSV.
    # Representation may contain multiple files for one DMP parameterization.
    if processing_level == "representation": data_file = None
    else: data_file = (run_dir / f"{run_id}_{processing_level}.csv")

    metadata_file = (run_dir / f"{run_id}_{processing_level}.meta.json")

    if processing_level == "trajectory":
        artifacts_dir = (run_dir / "artifacts")
        state_detection_dir = (artifacts_dir / "state_detection")

        # This path may already exist because QC can be performed during acquisition. Posthoc processing must not use it as an input.
        qc_dir = (artifacts_dir / "in_session_qc")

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