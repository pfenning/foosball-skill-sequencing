"""
Interactive validation of newly recorded acquisition runs.
"""

from dataclasses import dataclass
from datetime import datetime
import json
from typing import Any
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class RunValidation:
    """
    Manual validation result of one acquisition run.

    :attribute valid: Whether the recorded run was classified as valid.
    :attribute note: Optional validation note. Required for invalid runs.
    :attribute validated_at: Timestamp of the manual validation.
    :attribute qc_summary: Optional text representation of the in-session QC result.
    """

    valid: bool
    note: str
    validated_at: str
    qc_summary: str | None


def _format_qc_summary(
    qc_result: Any,
) -> str | None:
    """
    Convert an optional QC result into a readable text representation.

    :param qc_result: Optional QC result in arbitrary serializable form.

    :return str | None: Human-readable QC summary, or ``None`` if no QC result is available.
    """

    if qc_result is None: return None

    if isinstance(qc_result,str): return qc_result

    try:
        return json.dumps(qc_result,indent=2,ensure_ascii=False,default=str,)

    except TypeError: return str(qc_result)


def ask_run_validation(
    *,
    run_id: str,
    qc_result: Any = None,
) -> RunValidation:
    """
    Interactively request manual validation of a recorded acquisition run.
    The optional in-session QC result is displayed before validation.

    Accepted input:
    y: Classify the run as valid.
    n: Classify the run as invalid. An explanatory note is required.

    :param run_id: Identifier of the run to validate.
    :param qc_result: Optional in-session QC result to display.

    :return RunValidation: Manual validation result including validity, note, timestamp and optional QC summary.
    """

    qc_summary = _format_qc_summary(qc_result)

    print()
    print("=" * 60)
    print(f"RUN VALIDATION: {run_id}")
    print("=" * 60)

    if qc_summary is not None:
        print()
        print("[IN-SESSION QC]")
        print(qc_summary)

    while True:
        answer = input("\nIs this run valid? [y/n]: ").strip().lower()
        if answer in {"y","n",}:
            break
        print("Please enter 'y' or 'n'.")

    if answer == "y":
        valid = True
        note = ""

    else:
        valid = False
        while True:
            note = input("Why is the run invalid?: ").strip()
            if note:
                break
            print("An invalid run requires a note.")

    validated_at = datetime.now(ZoneInfo("Europe/Berlin")).isoformat()

    return RunValidation(
        valid=valid,
        note=note,
        validated_at=validated_at,
        qc_summary=qc_summary,
    )