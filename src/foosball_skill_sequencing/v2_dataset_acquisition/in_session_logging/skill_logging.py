"""
Interactive logging of skill information and run validity.

One logging file is maintained per skill:

<session>/in_session_logging/<skill_id>_logging_file.json
"""

from dataclasses import dataclass
import json
from pathlib import Path

from src.foosball_skill_sequencing.v2_meta_templates.metadata_utils import (
    atomic_write_json,
)


# =============================================================================
# Run counts
# =============================================================================

@dataclass(frozen=True)
class SkillRunCounts:
    """Run statistics stored in one skill logging file."""

    total: int
    valid: int
    invalid: int


# =============================================================================
# Terminal input
# =============================================================================

def _ask_required(
    label: str,
) -> str:
    """Request a non-empty terminal input."""

    while True:
        value = input(
            f"{label}: "
        ).strip()

        if value:
            return value

        print(
            "Input must not be empty."
        )


def _ask_experts() -> list[str]:
    """
    Request one or more expert IDs.

    Input example:
        E001, E002
    """

    while True:

        raw_value = input(
            "Experts used [comma separated]: "
        ).strip()

        experts = [
            value.strip()
            for value in raw_value.split(",")
            if value.strip()
        ]

        if experts:
            return experts

        print(
            "At least one expert must be provided."
        )


# =============================================================================
# Skill logging file
# =============================================================================

def create_skill_logging_file(
    *,
    path: Path,
    session_id: str,
    skill_id: str,
) -> dict:
    """
    Interactively create the logging file of a new skill.

    Existing files are never overwritten.
    """

    path = Path(path)

    if path.exists():
        raise FileExistsError(
            f"Skill logging file already exists: {path}"
        )

    print()
    print("=" * 60)
    print(f"NEW SKILL: {skill_id}")
    print("=" * 60)

    skill_data = {
        "type":
            _ask_required(
                "Type"
            ),

        "ball_position":
            _ask_required(
                "Ball position"
            ),

        "skill_name":
            _ask_required(
                "Skill name"
            ),

        "goal_direction":
            _ask_required(
                "Goal direction"
            ),

        "mode":
            _ask_required(
                "Mode"
            ),

        "bar_used":
            _ask_required(
                "Bar used"
            ),

        "experts_used":
            _ask_experts(),

        "notes":
            input(
                "Skill notes [optional]: "
            ).strip(),
    }

    payload = {
        "session_id":
            session_id,

        "skill_id":
            skill_id,

        "skill":
            skill_data,

        "runs":
            [],
    }

    atomic_write_json(
        path,
        payload,
    )

    print(
        f"[LOG] Skill logging created: {path}"
    )

    return payload


def load_skill_logging(
    path: Path,
) -> dict:
    """Load one existing skill logging file."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Skill logging file not found: {path}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid skill logging file: {path}"
        )

    return data


# =============================================================================
# Run statistics
# =============================================================================

def get_skill_run_counts(
    path: Path,
) -> SkillRunCounts:
    """Count total, valid and invalid runs of one skill."""

    data = load_skill_logging(
        path
    )

    runs = data.get(
        "runs",
        [],
    )

    valid_count = sum(
        1
        for run in runs
        if run.get("valid") is True
    )

    invalid_count = sum(
        1
        for run in runs
        if run.get("valid") is False
    )

    return SkillRunCounts(
        total=len(runs),
        valid=valid_count,
        invalid=invalid_count,
    )


# =============================================================================
# Run result
# =============================================================================

def append_run_result(
    *,
    path: Path,
    run_id: str,
    valid: bool,
    note: str,
    validated_at: str,
    qc_summary: str | None,
) -> SkillRunCounts:
    """
    Append the validation result of one completed run.

    A run ID may occur only once.
    """

    data = load_skill_logging(
        path
    )

    runs = data.setdefault(
        "runs",
        [],
    )

    if any(
        run.get("run_id") == run_id
        for run in runs
    ):
        raise ValueError(
            f"Run already logged: {run_id}"
        )

    runs.append(
        {
            "run_id":
                run_id,

            "valid":
                bool(valid),

            "note":
                note,

            "validated_at":
                validated_at,

            "qc_summary":
                qc_summary,
        }
    )

    atomic_write_json(
        path,
        data,
    )

    return get_skill_run_counts(
        path
    )