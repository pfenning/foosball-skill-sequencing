"""
Internal state management for acquisition sessions, skills, and runs.
The state of each acquisition session is stored in ``demonstration/<session_id>/.run_counter.json``.
"""

from datetime import datetime
from zoneinfo import ZoneInfo

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

from src.foosball_skill_sequencing.dataset_acquisition.directories_counter_setup.data_layout import (
    build_session_layout,
)
from .data_paths import (
    ensure_directory,
)



def _format_skill_id(index_1based: int) -> str:
    """
    Format a one-based skill index as ``skill_XXX``.

    :param index_1based: One-based numerical skill index.
    :return str: Formatted skill identifier.
    """
    return f"skill_{index_1based:03d}"


def _run_counter_path(data_root: Path, session_id: str) -> Path:
    """
    Return the path of the internal counter file for an acquisition session.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.

    :return Path: Path to the session-specific ``.run_counter.json`` file.
    """
    session = build_session_layout(data_root, session_id)
    return session.session_dir / ".run_counter.json"


def _read_json(path: Path) -> dict[str, Any] | None:
    """
    Read a JSON file.

    :param path: Path to the JSON file.

    :return dict[str, Any] | None: Parsed JSON content, or ``None`` if the file does not exist.
    """
    if not path.exists():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """
    Write JSON atomically by replacing the target with a temporary file.

    :param path: Target JSON file.
    :param payload: JSON-serializable content to write.
    """
    ensure_directory(path.parent)

    data = json.dumps(payload,indent=2,sort_keys=True)

    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False,) as temp_file:
        temp_path = Path(temp_file.name)
        temp_file.write(data)
        temp_file.flush()

    temp_path.replace(path)


@dataclass
class RunCounter:
    """
    Store session-wide and active-skill acquisition counters.
    The counter also records the currently active skill of the acquisition session.
    """

    # Session-wide run counters.
    total_run_count: int = 0
    total_valid_run_count: int = 0
    total_invalid_run_count: int = 0

    # Run counters of the currently active skill.
    active_skill_run_count: int = 0
    active_skill_valid_run_count: int = 0
    active_skill_invalid_run_count: int = 0

    # Skill state of the current session.
    total_skill_count: int = 0
    active_skill_id: str = ""


    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "RunCounter":
        """
        Create a counter from stored session-state data.
        Missing fields are initialized with their default value to maintain compatibility with older counter files.

        :param data: Stored counter data.
        :return RunCounter: Reconstructed acquisition counter.
        """

        return cls(total_run_count=int(data.get("total_run_count",0)),
                   total_valid_run_count=int(data.get("total_valid_run_count",0)),
                   total_invalid_run_count=int(data.get("total_invalid_run_count",0)),
                   active_skill_run_count=int(data.get("active_skill_run_count",0)),
                   active_skill_valid_run_count=int(data.get("active_skill_valid_run_count",0)),
                   active_skill_invalid_run_count=int(data.get("active_skill_invalid_run_count",0)),
                   total_skill_count=int(data.get("total_skill_count",0)),
                   active_skill_id=str(data.get("active_skill_id",""))
                   )


    def to_dict(
        self,
    ) -> dict[str, Any]:
        """
        Convert the acquisition counter to a JSON-compatible dictionary.

        :return dict[str, Any]: Serialized counter state.
        """

        return asdict(self)


def load_run_counter(
    data_root: Path,
    session_id: str,
) -> RunCounter:
    """
    Load the acquisition counter of a session.
    A new empty counter is returned if no counter file exists yet.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.

    :return RunCounter: Current session counter.
    """
    data = _read_json(_run_counter_path(data_root, session_id))

    return RunCounter() if data is None else RunCounter.from_dict(data)


def save_run_counter(
    data_root: Path,
    session_id: str,
    counter: RunCounter,
) -> None:
    """
    Store the current acquisition counter of a session.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param counter: Counter state to store.
    """
    _atomic_write_json(_run_counter_path(data_root, session_id),counter.to_dict())


def register_run_result(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    valid: bool,

    skill_run_count: int,
    skill_valid_run_count: int,
    skill_invalid_run_count: int,
) -> RunCounter:
    """
    Register one successfully stored acquisition run.

    Session-wide counters are incremented according to the run validity. Active-skill counters are synchronized with the corresponding skill logging file.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param skill_id: Skill identifier associated with the run.
    :param valid: Validity state of the recorded run.
    :param skill_run_count: Total number of runs recorded for the active skill.
    :param skill_valid_run_count: Number of valid runs recorded for the active skill.
    :param skill_invalid_run_count: Number of invalid runs recorded for the active skill.

    :return RunCounter: Updated acquisition counter.
    """

    counter = load_run_counter(data_root,session_id)
    counter.total_run_count += 1

    if valid:
        counter.total_valid_run_count += 1
    else:
        counter.total_invalid_run_count += 1

    counter.active_skill_id = skill_id
    counter.active_skill_run_count = int(skill_run_count)
    counter.active_skill_valid_run_count = int(skill_valid_run_count)
    counter.active_skill_invalid_run_count = int(skill_invalid_run_count)

    save_run_counter(data_root,session_id,counter)

    return counter


def select_skill_context(
    *,
    data_root: Path,
    session_id: str,
    new_skill: bool = False,
    explicit_skill_id: str | None = None,
) -> tuple[str, bool]:
    """
    Determine the active skill for an acquisition session.

    An explicitly provided skill is selected directly. If ``new_skill`` is requested, the next available sequential skill identifier is created. A new session without an active skill is initialized with ``skill_001``.

    :param data_root: Dataset root directory.
    :param session_id: Acquisition session identifier.
    :param new_skill: Whether to create and activate a new skill.
    :param explicit_skill_id: Optional identifier of an existing skill to activate.

    :return tuple[str, bool]: Active skill identifier and a flag indicating whether a new skill identifier was created.
    """
    session = build_session_layout(data_root, session_id)
    counter = load_run_counter(data_root, session_id)

    # Select an explicitly specified existing skill.
    if explicit_skill_id is not None:
        counter.active_skill_id = str(explicit_skill_id)
        save_run_counter(data_root,session_id,counter)

        return counter.active_skill_id, False

    # Create and activate the next available sequential skill.
    if new_skill:
        next_index = counter.total_skill_count + 1
        new_skill_id = _format_skill_id(next_index)

        while (session.session_dir / new_skill_id).exists():
            next_index += 1
            new_skill_id = _format_skill_id(next_index)

        counter.total_skill_count = next_index
        counter.active_skill_id = new_skill_id
        counter.active_skill_run_count = 0
        counter.active_skill_valid_run_count = 0
        counter.active_skill_invalid_run_count = 0

        save_run_counter(data_root,session_id,counter)

        return counter.active_skill_id, True

    # Initialize the first skill when no active skill exists yet.
    if not counter.active_skill_id:
        counter.total_skill_count = max(counter.total_skill_count,1)

        counter.active_skill_id = _format_skill_id(1)
        counter.active_skill_run_count = 0

        save_run_counter(data_root,session_id,counter)

        return counter.active_skill_id, True

    # Continue acquisition using the currently active skill.
    return counter.active_skill_id, False


def get_latest_session_id(
    data_root: Path,
) -> str | None:
    """
    Return the acquisition session with the highest sequential session number.

    :param data_root: Dataset root directory.

    :return str | None: Most recently numbered session identifier, or ``None`` if no session directory exists.
    """
    demonstration_dir = data_root / "demonstration"

    if not demonstration_dir.exists():
        return None

    sessions = []

    for path in demonstration_dir.iterdir():
        if not path.is_dir():
            continue

        try:
            session_prefix = path.name.split("_", maxsplit=1)[0]
            session_number = int(session_prefix.removeprefix("session-"))
        except ValueError:
            continue

        sessions.append((session_number, path.name))

    if not sessions:
        return None

    return max(sessions)[1]


def create_session_id(
    data_root: Path,
) -> str:
    """
    Create the next sequential acquisition session identifier.

    The identifier combines the next available session number with the current date in the Europe/Berlin timezone.

    :param data_root: Dataset root directory.

    :return str: Session identifier in the format ``session-XX_YYYY-MM-DD``.
    """
    demonstration_dir = data_root / "demonstration"
    session_numbers = []

    if demonstration_dir.exists():
        for path in demonstration_dir.iterdir():
            if not path.is_dir():
                continue

            try:
                session_prefix = path.name.split("_", maxsplit=1)[0]
                session_number = int(session_prefix.removeprefix("session-"))
                session_numbers.append(session_number)

            except ValueError:
                continue

    next_session_number = max(session_numbers,default=0) + 1

    current_date = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%d")

    return f"session-{next_session_number:02d}_{current_date}"


def create_run_id(
    session_id: str,
) -> str:
    """
    Create a run identifier from the session number and acquisition time.

    :param session_id: Session identifier in the format ``session-XX_YYYY-MM-DD``.

    :return str: Run identifier in the format ``se-XX_run_HH-MM-SS``.

    Example: ``session-01_2026-08-12`` becomes ``se-01_run_16-03-25``.
    """
    session_prefix = session_id.split("_", maxsplit=1)[0]

    if not session_prefix.startswith("session-"):
        raise ValueError(f"Invalid session ID. Expected format 'session-XX_YYYY-MM-DD', got '{session_id}'.")

    session_number = session_prefix.removeprefix("session-")

    current_time = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H-%M-%S")

    return f"se-{session_number}_run_{current_time}"