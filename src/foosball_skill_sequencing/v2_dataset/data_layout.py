# wo liegt was im Datensatz?
#   kennt nur Pfade, aber keinen Kameracode und keine Counter




from dataclasses import dataclass
from pathlib import Path

from src.foosball_skill_sequencing.v2_dataset.utilities.data_paths import (ensure_directory)


@dataclass(frozen=True)
class SessionLayout:
    """
    Paths belongig to one acquisition session
    """
    session_dir: Path
    invalid_skills_dir: Path
    in_session_logging_dir: Path

    def create_directories(self) -> None:
        """
        creates the session-level directories
        :return:
        """
        ensure_directory(self.session_dir)
        ensure_directory(self.invalid_skills_dir)
        ensure_directory(self.in_session_logging_dir)


@dataclass(frozen=True)
class RawPaths:
    """
    Raw acquisition files belongig to one run
    """
    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path


@dataclass(frozen=True)
class DerivedPaths:
    """
    Derived data and quality-control artifacts belongig to one run
    """
    run_dir: Path
    state_detection_dir: Path
    qc_dir: Path
    rod_cv_plots_dir: Path
    qc_results_dir: Path


@dataclass(frozen=True)
class MetadataPaths:
    """
    metadata files associated with one run and its skill
    """
    run_json: Path
    skill_logging_json: Path


@dataclass(frozen=True)
class RunLayout:
    """
    collection of all dataset paths belongig to one run
    """

    raw: RawPaths
    derived: DerivedPaths
    metadata: MetadataPaths

    def create_directories(self):
        """
        create all directories required for this run
        """
        ensure_directory(self.raw.run_dir)
        ensure_directory(self.raw.raw_chunks_dir)

        ensure_directory(self.derived.run_dir)
        ensure_directory(self.derived.state_detection_dir)
        ensure_directory(self.derived.qc_results_dir)
        ensure_directory(self.derived.rod_cv_plots_dir)

        ensure_directory(self.metadata.skill_logging_json)




def build_session_layout(
        data_root: Path,
        session_id: str,
) -> SessionLayout:
    """
    constructs the directory layot of the acquisition session
    :param data_root:
    :param session_id:
    :return:
    """

    session_dir = data_root / "demonstration" / session_id

    return SessionLayout(
        session_dir=session_dir,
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
    constructs all paths related to the acquisition run.
    BE AWARE: this only constructs paths and DOES NOT create directories
    :param data_root:
    :param session_id:
    :param skill_id:
    :param run_id:
    :return:
    """

    session_layout = build_session_layout(data_root, session_id)

    # raw acquisition data
    run_dir = session_layout.session_dir / skill_id / run_id

    raw = RawPaths(
        run_dir=run_dir,
        raw_chunks_dir=run_dir / "raw_chunks",  # hier kommen chunks rein
        frames_csv=run_dir / "frames.csv",
    )

    # derived data
    derived_run_dir = data_root / "derived" / "trajectory" / skill_id / run_id
    qc_dir = derived_run_dir / "artifacts" / "in_session_qc"

    derived = DerivedPaths(
        run_dir=derived_run_dir,
        state_detection_dir=derived_run_dir / "artifacts" / "state_detection",
        qc_dir=qc_dir,
        rod_cv_plots_dir=qc_dir / "rod_cv_plots",
        qc_results_dir=qc_dir / "qc_results_for_plotting.csv",  # TODO: das ist ein file...also hier eig nicht rein?!
    )

    metadata = MetadataPaths(
        run_json=run_dir / f"{run_id}_raw.meta.json",
        skill_logging_json=session_layout.in_session_logging_dir / f"{skill_id}_logging_file.json",
    )

    return RunLayout(
        raw=raw,
        derived=derived,
        metadata=metadata,
    )



