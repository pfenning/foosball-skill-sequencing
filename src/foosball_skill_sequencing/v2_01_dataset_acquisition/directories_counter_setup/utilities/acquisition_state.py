"""
Internal state and counter logic for acquisition sessions, skills, and runs.

The complete state of one acquisition session is stored in
.demonstration/<session_id>/.run_counter.json.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
from typing import Any

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.directories_counter_setup.data_layout import (
    build_session_layout,
)
from .data_paths import (
    ensure_directory,
)


# =============================================================================
# Helper
# =============================================================================

def _format_skill_id(index_1based: int) -> str:
    """Format a one-based skill index as ``skill_XXX``."""
    return f"skill_{index_1based:03d}"


def _run_counter_path(data_root: Path, session_id: str) -> Path:
    """Return the internal counter file of an acquisition session."""
    session = build_session_layout(data_root, session_id)
    return session.session_dir / ".run_counter.json"


# =============================================================================
# JSON I/O
# =============================================================================

def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON file or return ``None`` if it does not exist."""
    if not path.exists():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Write JSON through a temporary file before replacing the target file."""
    ensure_directory(path.parent)

    data = json.dumps(
        payload,
        indent=2,
        sort_keys=True,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)
        temp_file.write(data)
        temp_file.flush()

    temp_path.replace(path)


# =============================================================================
# Run counter / session state
# =============================================================================

@dataclass
class RunCounter:
    """Counters of one acquisition session."""

    # Session-wide
    total_run_count: int = 0
    total_valid_run_count: int = 0
    total_invalid_run_count: int = 0

    # Currently active skill
    active_skill_run_count: int = 0
    active_skill_valid_run_count: int = 0
    active_skill_invalid_run_count: int = 0

    # Skills
    total_skill_count: int = 0
    active_skill_id: str = ""


    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "RunCounter":
        """
        Load current and older counter files.

        Missing fields are initialized with zero.
        """

        return cls(
            total_run_count=int(
                data.get(
                    "total_run_count",
                    0,
                )
            ),

            total_valid_run_count=int(
                data.get(
                    "total_valid_run_count",
                    0,
                )
            ),

            total_invalid_run_count=int(
                data.get(
                    "total_invalid_run_count",
                    0,
                )
            ),

            active_skill_run_count=int(
                data.get(
                    "active_skill_run_count",
                    0,
                )
            ),

            active_skill_valid_run_count=int(
                data.get(
                    "active_skill_valid_run_count",
                    0,
                )
            ),

            active_skill_invalid_run_count=int(
                data.get(
                    "active_skill_invalid_run_count",
                    0,
                )
            ),

            total_skill_count=int(
                data.get(
                    "total_skill_count",
                    0,
                )
            ),

            active_skill_id=str(
                data.get(
                    "active_skill_id",
                    "",
                )
            ),
        )


    def to_dict(
        self,
    ) -> dict[str, Any]:
        """Convert counter to JSON-compatible dictionary."""

        return asdict(
            self
        )


# =============================================================================
# Load / save counter
# =============================================================================

def load_run_counter(
    data_root: Path,
    session_id: str,
) -> RunCounter:
    """
    Load the counter of an acquisition session.

    Returns an empty counter if no counter file exists yet.
    """
    data = _read_json(
        _run_counter_path(data_root, session_id)
    )

    return RunCounter() if data is None else RunCounter.from_dict(data)


def save_run_counter(
    data_root: Path,
    session_id: str,
    counter: RunCounter,
) -> None:
    """Save the current acquisition counter."""
    _atomic_write_json(
        _run_counter_path(data_root, session_id),
        counter.to_dict(),
    )


# =============================================================================
# Counter updates
# =============================================================================

# def bump_counter_on_new_skill(
#     data_root: Path,
#     session_id: str,
# ) -> RunCounter:
#     """
#     Reset the run counter of the active skill.
#
#     ``total_skill_count`` is already updated by ``select_skill_context()``.
#     """
#     counter = load_run_counter(data_root, session_id)
#     counter.active_skill_run_count = 0
#
#     save_run_counter(data_root, session_id, counter)
#
#     return counter



# def bump_counter_on_new_run(
#     data_root: Path,
#     session_id: str,
# ) -> RunCounter:
#     """Increment the session-wide and active-skill run counters."""
#     counter = load_run_counter(data_root, session_id)
#
#     counter.total_run_count += 1
#     counter.active_skill_run_count += 1
#
#     save_run_counter(data_root, session_id, counter)
#
#     return counter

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

    Session-wide counters are incremented.
    Active-skill counters are synchronized with the skill logging file.
    """

    counter = load_run_counter(
        data_root,
        session_id,
    )

    counter.total_run_count += 1

    if valid:
        counter.total_valid_run_count += 1
    else:
        counter.total_invalid_run_count += 1

    counter.active_skill_id = (
        skill_id
    )

    counter.active_skill_run_count = (
        int(
            skill_run_count
        )
    )

    counter.active_skill_valid_run_count = (
        int(
            skill_valid_run_count
        )
    )

    counter.active_skill_invalid_run_count = (
        int(
            skill_invalid_run_count
        )
    )

    save_run_counter(
        data_root,
        session_id,
        counter,
    )

    return counter


# =============================================================================
# Skill selection
# =============================================================================

def select_skill_context(
    *,
    data_root: Path,
    session_id: str,
    new_skill: bool = False,
    explicit_skill_id: str | None = None,
) -> tuple[str, bool]:
    """
    Determine the active skill of an acquisition session.

    Returns
    -------
    skill_id:
        Active skill ID.

    created_new_skill:
        True if a new skill ID was generated.
    """
    session = build_session_layout(data_root, session_id)
    counter = load_run_counter(data_root, session_id)

    # Explicitly select an existing skill.
    if explicit_skill_id is not None:
        counter.active_skill_id = str(explicit_skill_id)

        save_run_counter(
            data_root,
            session_id,
            counter,
        )

        return counter.active_skill_id, False

    # Create the next available skill.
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

        save_run_counter(
            data_root,
            session_id,
            counter,
        )

        return counter.active_skill_id, True

    # Initialize skill_001 for a new session.
    if not counter.active_skill_id:
        counter.total_skill_count = max(
            counter.total_skill_count,
            1,
        )

        counter.active_skill_id = _format_skill_id(1)
        counter.active_skill_run_count = 0

        save_run_counter(
            data_root,
            session_id,
            counter,
        )

        return counter.active_skill_id, True

    # Continue with the currently active skill.
    return counter.active_skill_id, False


def get_latest_session_id(
    data_root: Path,
) -> str | None:
    """Return the most recently numbered acquisition session."""
    demonstration_dir = data_root / "demonstration"

    if not demonstration_dir.exists():
        return None

    sessions = []

    for path in demonstration_dir.iterdir():
        if not path.is_dir():
            continue

        try:
            session_prefix = path.name.split("_", maxsplit=1)[0]
            session_number = int(
                session_prefix.removeprefix("session-")
            )
        except ValueError:
            continue

        sessions.append(
            (session_number, path.name)
        )

    if not sessions:
        return None

    return max(sessions)[1]


def create_session_id(
    data_root: Path,
) -> str:
    """Create the next sequential acquisition session ID."""
    demonstration_dir = data_root / "demonstration"
    session_numbers = []

    if demonstration_dir.exists():
        for path in demonstration_dir.iterdir():
            if not path.is_dir():
                continue

            try:
                session_prefix = path.name.split("_", maxsplit=1)[0]
                session_number = int(
                    session_prefix.removeprefix("session-")
                )
                session_numbers.append(session_number)

            except ValueError:
                continue

    next_session_number = max(
        session_numbers,
        default=0,
    ) + 1

    current_date = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime("%Y-%m-%d")

    return (
        f"session-{next_session_number:02d}_"
        f"{current_date}"
    )


def create_run_id(
    session_id: str,
) -> str:
    """
    Create a run ID containing session number and acquisition time.

    Example:
        session-01_2026-08-12
        -> se-01_16-03-25
    """
    session_prefix = session_id.split("_", maxsplit=1)[0]

    if not session_prefix.startswith("session-"):
        raise ValueError(
            "Invalid session ID. Expected format "
            f"'session-XX_YYYY-MM-DD', got '{session_id}'."
        )

    session_number = session_prefix.removeprefix("session-")

    current_time = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime("%H-%M-%S")

    return f"se-{session_number}_run_{current_time}"