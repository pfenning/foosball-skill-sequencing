"""
Interactive validation of a newly recorded run.
"""

from dataclasses import dataclass
from datetime import datetime
import json
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class RunValidation:
    """Manual validation result of one acquisition run."""

    valid: bool
    note: str
    validated_at: str
    qc_summary: str | None


def _format_qc_summary(
    qc_result: Any,
) -> str | None:
    """Convert an optional QC result into readable text."""

    if qc_result is None:
        return None

    if isinstance(
        qc_result,
        str,
    ):
        return qc_result

    try:
        return json.dumps(
            qc_result,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    except TypeError:
        return str(
            qc_result
        )


def ask_run_validation(
    *,
    run_id: str,
    qc_result: Any = None,
) -> RunValidation:
    """
    Ask whether a recorded run is valid.

    Accepted keys
    -------------
    y:
        valid

    n:
        invalid; an explanatory note is required
    """

    qc_summary = _format_qc_summary(
        qc_result
    )

    print()
    print("=" * 60)
    print(f"RUN VALIDATION: {run_id}")
    print("=" * 60)

    if qc_summary is not None:
        print()
        print("[IN-SESSION QC]")
        print(qc_summary)

    while True:

        answer = input(
            "\nIs this run valid? [y/n]: "
        ).strip().lower()

        if answer in {
            "y",
            "n",
        }:
            break

        print(
            "Please enter 'y' or 'n'."
        )

    if answer == "y":

        valid = True
        note = ""

    else:

        valid = False

        while True:

            note = input(
                "Why is the run invalid?: "
            ).strip()

            if note:
                break

            print(
                "An invalid run requires a note."
            )

    validated_at = datetime.now(
        ZoneInfo(
            "Europe/Berlin"
        )
    ).isoformat()

    return RunValidation(
        valid=valid,
        note=note,
        validated_at=validated_at,
        qc_summary=qc_summary,
    )