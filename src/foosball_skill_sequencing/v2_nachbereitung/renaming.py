from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any


# =============================================================================
# MIGRATION CONFIGURATION
# =============================================================================

# OLD_SESSION_ID = "session-01_2026-08-24"
# NEW_SESSION_ID = "session-02_2026-08-24"
#
# OLD_RUN_PREFIX = "se-01_run_"
# NEW_RUN_PREFIX = "se-02_run_"
#
# OLD_HIERARCHY_SESSION = "01"
# NEW_HIERARCHY_SESSION = "02"

OLD_SESSION_ID = "session-02_2026-08-24"
NEW_SESSION_ID = "session-01_2026-08-24"

OLD_RUN_PREFIX = "se-02_run_"
NEW_RUN_PREFIX = "se-01_run_"

OLD_HIERARCHY_SESSION = "02"
NEW_HIERARCHY_SESSION = "01"


HASH_BUFFER_SIZE = 32 * 1024 * 1024


# Files whose contents may contain session IDs / run IDs.
TEXT_EXTENSIONS = {
    ".json",
    ".csv",
    ".yaml",
    ".yml",
    ".txt",
    ".md",
    ".jsonl",
}


# =============================================================================
# REGEX
# =============================================================================

# Canonical run ID:
#
#   se-01_run_15-57-28
#
# CANONICAL_RUN_PATTERN = re.compile(
#     r"(?<![A-Za-z0-9])"
#     r"se-01_run_"
#     r"(\d{2}-\d{2}-\d{2})"
# )
#
# CANONICAL_RUN_PATTERN_BYTES = re.compile(
#     rb"(?<![A-Za-z0-9])"
#     rb"se-01_run_"
#     rb"(\d{2}-\d{2}-\d{2})"
# )


# Unexpected / non-canonical form:
#
#   se-01_15-48-37
#
# This SHOULD NOT exist.
#
# NONCANONICAL_RUN_PATTERN = re.compile(
#     r"(?<![A-Za-z0-9])"
#     r"se-01_"
#     r"(\d{2}-\d{2}-\d{2})"
# )
#
# NONCANONICAL_RUN_PATTERN_BYTES = re.compile(
#     rb"(?<![A-Za-z0-9])"
#     rb"se-01_"
#     rb"(\d{2}-\d{2}-\d{2})"
# )

CANONICAL_RUN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"se-02_run_"
    r"(\d{2}-\d{2}-\d{2})"
)

CANONICAL_RUN_PATTERN_BYTES = re.compile(
    rb"(?<![A-Za-z0-9])"
    rb"se-02_run_"
    rb"(\d{2}-\d{2}-\d{2})"
)

NONCANONICAL_RUN_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"se-02_"
    r"(\d{2}-\d{2}-\d{2})"
)

NONCANONICAL_RUN_PATTERN_BYTES = re.compile(
    rb"(?<![A-Za-z0-9])"
    rb"se-02_"
    rb"(\d{2}-\d{2}-\d{2})"
)


# hierarchy_id JSON entry, for example:
#
#   "hierarchy_id": "01_01_001_021_01"
#
HIERARCHY_PATTERN_BYTES = re.compile(
    rb'("hierarchy_id"\s*:\s*")([^"]+)(")'
)


# =============================================================================
# GENERAL UTILITIES
# =============================================================================


def now_iso() -> str:
    return (
        datetime.now()
        .astimezone()
        .isoformat(timespec="seconds")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(HASH_BUFFER_SIZE)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def atomic_write_bytes(
    path: Path,
    data: bytes,
) -> None:
    temp_path = path.with_name(
        path.name + ".migration_tmp"
    )

    with temp_path.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temp_path,
        path,
    )


def atomic_write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    temp_path = path.with_name(
        path.name + ".migration_tmp"
    )

    with temp_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
        )

        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temp_path,
        path,
    )


def load_json(
    path: Path,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def is_text_file(
    path: Path,
) -> bool:
    return (
        path.is_file()
        and path.suffix.lower()
        in TEXT_EXTENSIONS
    )


# =============================================================================
# SESSION / RUN REPLACEMENT
# =============================================================================


def replace_run_ids_in_text(
    text: str,
) -> str:
    """
    Replace ONLY canonical run IDs:

        se-01_run_HH-MM-SS
        ->
        se-02_run_HH-MM-SS
    """

    return CANONICAL_RUN_PATTERN.sub(
        lambda match:
            NEW_RUN_PREFIX
            + match.group(1),
        text,
    )


def replace_run_ids_in_bytes(
    data: bytes,
) -> bytes:
    return CANONICAL_RUN_PATTERN_BYTES.sub(
        lambda match:
            NEW_RUN_PREFIX.encode("ascii")
            + match.group(1),
        data,
    )


def migrate_hierarchy_ids_bytes(
    data: bytes,
) -> bytes:
    """
    Change only the SECOND hierarchy component.

    Example:

        01_01_001_021_01
        ->
        01_02_001_021_01

    No other hierarchy component is touched.
    """

    def replacement(
        match: re.Match[bytes],
    ) -> bytes:

        prefix = match.group(1)
        value = (
            match.group(2)
            .decode("utf-8")
        )
        suffix = match.group(3)

        parts = value.split("_")

        if len(parts) < 2:
            raise RuntimeError(
                "Invalid hierarchy_id encountered: "
                f"{value}"
            )

        # Idempotent:
        # already migrated -> leave unchanged.
        if (
            parts[1]
            == NEW_HIERARCHY_SESSION
        ):
            return match.group(0)

        if (
            parts[1]
            != OLD_HIERARCHY_SESSION
        ):
            raise RuntimeError(
                "Unexpected session component "
                "in hierarchy_id:\n"
                f"{value}"
            )

        parts[1] = (
            NEW_HIERARCHY_SESSION
        )

        new_value = "_".join(parts)

        return (
            prefix
            + new_value.encode("utf-8")
            + suffix
        )

    return HIERARCHY_PATTERN_BYTES.sub(
        replacement,
        data,
    )


def migrate_text_content(
    path: Path,
) -> tuple[bytes, bytes]:
    """
    Return:
        original bytes
        migrated bytes
    """

    original = path.read_bytes()

    modified = original.replace(
        OLD_SESSION_ID.encode("utf-8"),
        NEW_SESSION_ID.encode("utf-8"),
    )

    modified = (
        replace_run_ids_in_bytes(
            modified
        )
    )

    if (
        path.suffix.lower()
        == ".json"
    ):
        modified = (
            migrate_hierarchy_ids_bytes(
                modified
            )
        )

    return (
        original,
        modified,
    )


def migrate_name(
    name: str,
) -> str:
    """
    Migrate one filename/directory name.
    """

    result = name.replace(
        OLD_SESSION_ID,
        NEW_SESSION_ID,
    )

    result = replace_run_ids_in_text(
        result
    )

    return result


# =============================================================================
# FIND TARGET SESSION AREAS
# =============================================================================


def find_old_scope_roots(
    data_root: Path,
) -> list[Path]:
    """
    Find ONLY directories belonging to:

        session-01_2026-08-24

    under:
        demonstration/
        derived/
    """

    roots: list[Path] = []

    # -------------------------------------------------------------------------
    # demonstration/session-01_2026-08-24
    # -------------------------------------------------------------------------

    demonstration_session = (
        data_root
        / "demonstration"
        / OLD_SESSION_ID
    )

    if demonstration_session.is_dir():
        roots.append(
            demonstration_session
        )

    # -------------------------------------------------------------------------
    # derived/**/session-01_2026-08-24
    #
    # Usually:
    # derived/session-01_2026-08-24/...
    #
    # but this also handles deeper nesting.
    # -------------------------------------------------------------------------

    derived_root = (
        data_root
        / "derived"
    )

    if derived_root.exists():
        for candidate in (
            derived_root.rglob(
                OLD_SESSION_ID
            )
        ):
            if candidate.is_dir():
                roots.append(candidate)

    roots = list(
        dict.fromkeys(roots)
    )

    if not roots:
        raise RuntimeError(
            "No target directories found for "
            f"{OLD_SESSION_ID}."
        )

    return roots


def find_new_scope_roots(
    data_root: Path,
) -> list[Path]:
    roots: list[Path] = []

    demonstration_session = (
        data_root
        / "demonstration"
        / NEW_SESSION_ID
    )

    if demonstration_session.is_dir():
        roots.append(
            demonstration_session
        )

    derived_root = (
        data_root
        / "derived"
    )

    if derived_root.exists():
        for candidate in (
            derived_root.rglob(
                NEW_SESSION_ID
            )
        ):
            if candidate.is_dir():
                roots.append(candidate)

    return list(
        dict.fromkeys(roots)
    )


def collect_all_paths(
    roots: list[Path],
) -> list[Path]:
    paths: set[Path] = set()

    for root in roots:
        paths.add(root)

        for path in root.rglob("*"):
            paths.add(path)

    return sorted(paths)


# =============================================================================
# PRE-FLIGHT: FIND BAD "se-01_HH-MM-SS" IDS
# =============================================================================


def find_noncanonical_run_ids(
    scope_roots: list[Path],
) -> list[str]:
    """
    Detect forms like:

        se-01_15-48-37

    They are NOT automatically modified because
    they should not exist according to the dataset schema.
    """

    findings: list[str] = []

    all_paths = collect_all_paths(
        scope_roots
    )

    for path in all_paths:

        # ---------------------------------------------------------------------
        # Filename / directory name
        # ---------------------------------------------------------------------

        matches = (
            NONCANONICAL_RUN_PATTERN
            .findall(path.name)
        )

        for match in matches:
            findings.append(
                f"PATH: {path} "
                f"-> se-01_{match}"
            )

        # ---------------------------------------------------------------------
        # File contents
        # ---------------------------------------------------------------------

        if is_text_file(path):
            data = path.read_bytes()

            matches_bytes = (
                NONCANONICAL_RUN_PATTERN_BYTES
                .findall(data)
            )

            for match in matches_bytes:
                findings.append(
                    f"CONTENT: {path} "
                    f"-> se-01_{match.decode('ascii')}"
                )

    return findings


# =============================================================================
# BUILD MIGRATION PLAN
# =============================================================================


def build_migration_plan(
    scope_roots: list[Path],
) -> dict[str, Any]:

    all_paths = (
        collect_all_paths(
            scope_roots
        )
    )

    content_changes = []
    path_changes = []

    # -------------------------------------------------------------------------
    # Content changes
    # -------------------------------------------------------------------------

    for path in all_paths:

        if not is_text_file(path):
            continue

        original, modified = (
            migrate_text_content(
                path
            )
        )

        if modified != original:

            content_changes.append(
                path
            )

    # -------------------------------------------------------------------------
    # Path changes
    # -------------------------------------------------------------------------

    for path in all_paths:

        new_name = migrate_name(
            path.name
        )

        if new_name == path.name:
            continue

        destination = path.with_name(
            new_name
        )

        path_changes.append(
            {
                "old": path,
                "new": destination,
            }
        )

    # -------------------------------------------------------------------------
    # Collision check BEFORE anything is changed
    # -------------------------------------------------------------------------

    for change in path_changes:

        old_path = change["old"]
        new_path = change["new"]

        if (
            new_path.exists()
            and new_path != old_path
        ):
            raise RuntimeError(
                "\nTarget already exists.\n"
                "Migration aborted before changes.\n\n"
                f"OLD: {old_path}\n"
                f"NEW: {new_path}"
            )

    return {
        "content_changes":
            content_changes,

        "path_changes":
            path_changes,
    }


# =============================================================================
# DRY RUN OUTPUT
# =============================================================================


def print_plan(
    data_root: Path,
    scope_roots: list[Path],
    plan: dict[str, Any],
) -> None:

    print()
    print("=" * 80)
    print("SESSION MIGRATION DRY RUN")
    print("=" * 80)

    print(
        f"Dataset root : {data_root}"
    )

    print(
        f"Session      : "
        f"{OLD_SESSION_ID}"
        f" -> "
        f"{NEW_SESSION_ID}"
    )

    print(
        f"Run prefix   : "
        f"{OLD_RUN_PREFIX}"
        f" -> "
        f"{NEW_RUN_PREFIX}"
    )

    print(
        "Hierarchy    : "
        "second component "
        "01 -> 02"
    )

    print()

    print("Scope roots:")

    for root in scope_roots:
        print(
            f"  {root}"
        )

    print()

    print(
        "Text files whose content "
        "will change:",
        len(
            plan[
                "content_changes"
            ]
        ),
    )

    print(
        "Files/directories to rename:",
        len(
            plan[
                "path_changes"
            ]
        ),
    )

    print()

    print("Examples: changed contents")

    for path in (
        plan[
            "content_changes"
        ][:20]
    ):
        print(
            f"  {path}"
        )

    print()
    print("Examples: renamed paths")

    for change in (
        plan[
            "path_changes"
        ][:20]
    ):
        print(
            f"  {change['old']}"
        )
        print(
            f"    -> {change['new'].name}"
        )

    print()
    print("=" * 80)


# =============================================================================
# APPLY CONTENT CHANGES
# =============================================================================


def apply_content_changes(
    paths: list[Path],
) -> None:

    print()
    print(
        "PASS 1/4: "
        "Changing file contents..."
    )

    total = len(paths)

    for index, path in enumerate(
        paths,
        start=1,
    ):

        original, modified = (
            migrate_text_content(
                path
            )
        )

        if original == modified:
            continue

        atomic_write_bytes(
            path,
            modified,
        )

        print(
            f"  [{index}/{total}] "
            f"{path}"
        )


# =============================================================================
# APPLY PATH RENAMES
# =============================================================================


def apply_path_changes(
    path_changes: list[
        dict[str, Path]
    ],
) -> None:

    print()
    print(
        "PASS 2/4: "
        "Renaming files and directories..."
    )

    # IMPORTANT:
    # deepest path first
    #
    # Rename:
    #   run file
    #   run directory
    #   skill children
    #   session directory
    #
    # in that order.
    path_changes = sorted(
        path_changes,
        key=lambda item:
            len(
                item[
                    "old"
                ].parts
            ),
        reverse=True,
    )

    total = len(
        path_changes
    )

    for index, change in enumerate(
        path_changes,
        start=1,
    ):

        old_path = change[
            "old"
        ]

        new_path = change[
            "new"
        ]

        if not old_path.exists():
            raise RuntimeError(
                "Expected path disappeared "
                "during migration:\n"
                f"{old_path}"
            )

        if new_path.exists():
            raise RuntimeError(
                "Target unexpectedly exists:\n"
                f"{new_path}"
            )

        old_path.rename(
            new_path
        )

        print(
            f"  [{index}/{total}] "
            f"{old_path.name}"
            f" -> "
            f"{new_path.name}"
        )


# =============================================================================
# INTEGRITY / SHA-256 UPDATE
# =============================================================================


def resolve_integrity_path(
    data_root: Path,
    meta_path: Path,
    stored_path: str,
) -> Path:
    """
    Resolve an integrity path.

    Supported:
        raw_chunks/chunk_0000.npy
        se-02_run_..._frames.csv

    Also supports dataset-relative paths:
        demonstration/...
        derived/...
    """

    candidate = Path(
        stored_path
    )

    # Dataset-relative path
    if (
        candidate.parts
        and candidate.parts[0]
        in {
            "demonstration",
            "derived",
            "documentation",
        }
    ):
        return (
            data_root
            / candidate
        )

    # Run-relative path
    return (
        meta_path.parent
        / candidate
    )


def update_integrity_metadata(
    data_root: Path,
    scope_roots: list[Path],
) -> tuple[int, int]:
    """
    Update integrity metadata after migration.

    IMPORTANT PERFORMANCE DECISION:

    .npy files were NOT modified.
    Their existing SHA-256 therefore remains valid.

    Text files such as frames.csv may have changed
    internally and are re-hashed.

    Binary files are only re-hashed if no valid
    SHA-256 value existed previously.
    """

    print()
    print(
        "PASS 3/4: "
        "Updating integrity metadata..."
    )

    meta_files: set[Path] = set()

    for root in scope_roots:
        for path in root.rglob(
            "*.meta.json"
        ):
            if path.is_file():
                meta_files.add(path)

    updated_meta_count = 0
    rehashed_file_count = 0

    for meta_path in sorted(
        meta_files
    ):

        metadata = load_json(
            meta_path
        )

        integrity = metadata.get(
            "integrity"
        )

        if not isinstance(
            integrity,
            dict,
        ):
            continue

        entries = integrity.get(
            "files"
        )

        if not isinstance(
            entries,
            list,
        ):
            continue

        changed = False

        for entry in entries:

            if not isinstance(
                entry,
                dict,
            ):
                continue

            stored_path = entry.get(
                "path"
            )

            if not isinstance(
                stored_path,
                str,
            ):
                continue

            target_file = (
                resolve_integrity_path(
                    data_root,
                    meta_path,
                    stored_path,
                )
            )

            if not target_file.is_file():

                raise RuntimeError(
                    "\nIntegrity file not found:\n"
                    f"META: {meta_path}\n"
                    f"PATH: {stored_path}\n"
                    f"RESOLVED: {target_file}"
                )

            actual_size = int(
                target_file.stat().st_size
            )

            if (
                entry.get(
                    "size_bytes"
                )
                != actual_size
            ):
                entry[
                    "size_bytes"
                ] = actual_size

                changed = True

            suffix = (
                target_file
                .suffix
                .lower()
            )

            existing_hash = entry.get(
                "sha256"
            )

            has_valid_existing_hash = (
                isinstance(
                    existing_hash,
                    str,
                )
                and bool(
                    re.fullmatch(
                        r"[0-9a-fA-F]{64}",
                        existing_hash,
                    )
                )
            )

            # -----------------------------------------------------------------
            # Text files:
            # Content may have changed -> RE-HASH.
            # -----------------------------------------------------------------

            if (
                suffix
                in TEXT_EXTENSIONS
            ):

                new_hash = sha256_file(
                    target_file
                )

                rehashed_file_count += 1

                if (
                    new_hash
                    != existing_hash
                ):
                    entry[
                        "sha256"
                    ] = new_hash

                    changed = True

            # -----------------------------------------------------------------
            # Binary RAW files:
            #
            # Names/paths may have changed,
            # but bytes were untouched.
            #
            # Preserve verified transfer hash.
            #
            # Only calculate hash if it was missing.
            # -----------------------------------------------------------------

            elif not has_valid_existing_hash:

                new_hash = sha256_file(
                    target_file
                )

                entry[
                    "sha256"
                ] = new_hash

                rehashed_file_count += 1
                changed = True

        if changed:

            integrity[
                "generated_at"
            ] = now_iso()

            metadata[
                "integrity"
            ] = integrity

            atomic_write_json(
                meta_path,
                metadata,
            )

            updated_meta_count += 1

            print(
                f"  updated: {meta_path}"
            )

    return (
        updated_meta_count,
        rehashed_file_count,
    )


# =============================================================================
# FINAL VERIFICATION
# =============================================================================


def verify_migration(
    data_root: Path,
    new_scope_roots: list[Path],
) -> None:

    print()
    print(
        "PASS 4/4: "
        "Final consistency verification..."
    )

    problems: list[str] = []

    # =========================================================================
    # A. The exact OLD SESSION ID must not exist anywhere
    #    under demonstration or derived.
    #
    # This is safe to search globally because the date
    # makes the session ID unique.
    # =========================================================================

    global_roots = [
        data_root
        / "demonstration",

        data_root
        / "derived",
    ]

    old_session_bytes = (
        OLD_SESSION_ID.encode(
            "utf-8"
        )
    )

    for root in global_roots:

        if not root.exists():
            continue

        for path in root.rglob("*"):

            if (
                OLD_SESSION_ID
                in path.name
            ):
                problems.append(
                    f"OLD SESSION IN PATH: "
                    f"{path}"
                )

            if is_text_file(
                path
            ):

                data = path.read_bytes()

                if (
                    old_session_bytes
                    in data
                ):
                    problems.append(
                        "OLD SESSION IN CONTENT: "
                        f"{path}"
                    )

    # =========================================================================
    # B. Inside NEW session, no old canonical run IDs may remain.
    # =========================================================================

    for root in new_scope_roots:

        for path in root.rglob("*"):

            if (
                CANONICAL_RUN_PATTERN
                .search(path.name)
            ):
                problems.append(
                    "OLD RUN ID IN PATH: "
                    f"{path}"
                )

            if (
                NONCANONICAL_RUN_PATTERN
                .search(path.name)
            ):
                problems.append(
                    "NONCANONICAL RUN ID IN PATH: "
                    f"{path}"
                )

            if is_text_file(
                path
            ):

                data = path.read_bytes()

                if (
                    CANONICAL_RUN_PATTERN_BYTES
                    .search(data)
                ):
                    problems.append(
                        "OLD RUN ID IN CONTENT: "
                        f"{path}"
                    )

                if (
                    NONCANONICAL_RUN_PATTERN_BYTES
                    .search(data)
                ):
                    problems.append(
                        "NONCANONICAL RUN ID "
                        "IN CONTENT: "
                        f"{path}"
                    )

    # =========================================================================
    # C. hierarchy_id session component must be 02
    # =========================================================================

    for root in new_scope_roots:

        for path in root.rglob(
            "*.json"
        ):

            if not path.is_file():
                continue

            data = path.read_bytes()

            for match in (
                HIERARCHY_PATTERN_BYTES
                .finditer(data)
            ):

                hierarchy_id = (
                    match.group(2)
                    .decode("utf-8")
                )

                parts = (
                    hierarchy_id
                    .split("_")
                )

                if (
                    len(parts) >= 2
                    and parts[1]
                    != NEW_HIERARCHY_SESSION
                ):
                    problems.append(
                        "WRONG hierarchy_id "
                        "SESSION COMPONENT: "
                        f"{path}: "
                        f"{hierarchy_id}"
                    )

    # =========================================================================
    # D. Every integrity entry must point to an existing file.
    #
    # Text-file SHA values are verified again here.
    #
    # Binary .npy files are NOT read again to avoid an unnecessary
    # second full pass over hundreds of GB.
    # =========================================================================

    for root in new_scope_roots:

        for meta_path in root.rglob(
            "*.meta.json"
        ):

            if not meta_path.is_file():
                continue

            metadata = load_json(
                meta_path
            )

            integrity = metadata.get(
                "integrity"
            )

            if not isinstance(
                integrity,
                dict,
            ):
                continue

            entries = integrity.get(
                "files"
            )

            if not isinstance(
                entries,
                list,
            ):
                continue

            for entry in entries:

                if not isinstance(
                    entry,
                    dict,
                ):
                    continue

                stored_path = entry.get(
                    "path"
                )

                if not isinstance(
                    stored_path,
                    str,
                ):
                    continue

                target = (
                    resolve_integrity_path(
                        data_root,
                        meta_path,
                        stored_path,
                    )
                )

                if not target.is_file():

                    problems.append(
                        "INTEGRITY TARGET MISSING: "
                        f"{meta_path} -> "
                        f"{stored_path}"
                    )

                    continue

                expected_size = (
                    entry.get(
                        "size_bytes"
                    )
                )

                actual_size = (
                    target.stat().st_size
                )

                if (
                    expected_size
                    != actual_size
                ):

                    problems.append(
                        "INTEGRITY SIZE MISMATCH: "
                        f"{target}"
                    )

                # Text files were modified/rehashed,
                # therefore verify their SHA now.
                if (
                    target.suffix.lower()
                    in TEXT_EXTENSIONS
                ):

                    expected_hash = (
                        entry.get(
                            "sha256"
                        )
                    )

                    actual_hash = (
                        sha256_file(
                            target
                        )
                    )

                    if (
                        expected_hash
                        != actual_hash
                    ):

                        problems.append(
                            "INTEGRITY SHA256 "
                            "MISMATCH: "
                            f"{target}"
                        )

    # =========================================================================
    # RESULT
    # =========================================================================

    if problems:

        print()
        print(
            "VERIFICATION FAILED"
        )

        print("-" * 80)

        for problem in problems[:200]:
            print(
                f"  {problem}"
            )

        raise RuntimeError(
            f"{len(problems)} migration "
            "problem(s) found."
        )

    print()
    print(
        "Verification successful."
    )

    print(
        "No old session references found."
    )

    print(
        "No old run IDs found in session 02."
    )

    print(
        "No non-canonical run IDs found."
    )

    print(
        "All hierarchy IDs use session component 02."
    )

    print(
        "Integrity metadata is consistent."
    )


# =============================================================================
# SAVE MIGRATION REPORT
# =============================================================================


def save_migration_report(
    data_root: Path,
    plan: dict[str, Any],
    updated_meta_count: int,
    rehashed_file_count: int,
) -> Path:

    report_dir = (
        data_root
        / ".migration_reports"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = (
        datetime.now()
        .strftime(
            "%Y%m%d_%H%M%S"
        )
    )

    report_path = (
        report_dir
        / (
            "session_2026-08-24_"
            "01_to_02_"
            f"{timestamp}.json"
        )
    )

    report = {
        "migration":
            "session_01_to_session_02",

        "date":
            "2026-08-24",

        "old_session_id":
            OLD_SESSION_ID,

        "new_session_id":
            NEW_SESSION_ID,

        "old_run_prefix":
            OLD_RUN_PREFIX,

        "new_run_prefix":
            NEW_RUN_PREFIX,

        "hierarchy_session_component":
            {
                "old":
                    OLD_HIERARCHY_SESSION,

                "new":
                    NEW_HIERARCHY_SESSION,
            },

        "applied_at":
            now_iso(),

        "changed_text_files":
            len(
                plan[
                    "content_changes"
                ]
            ),

        "renamed_paths":
            len(
                plan[
                    "path_changes"
                ]
            ),

        "updated_meta_files":
            updated_meta_count,

        "rehashed_integrity_files":
            rehashed_file_count,
    }

    atomic_write_json(
        report_path,
        report,
    )

    return report_path


# =============================================================================
# MAIN
# =============================================================================


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Migrate the foosball dataset "
            "recorded on 2026-08-24 from "
            "session 01 / se-01 run IDs "
            "to session 02 / se-02 run IDs."
        )
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help=(
            "Dataset root containing "
            "demonstration/ and derived/."
        ),
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help=(
            "Actually perform migration. "
            "Without --apply only a dry-run "
            "is performed."
        ),
    )

    args = parser.parse_args()

    data_root = (
        args.data_root
        .resolve()
    )

    if not data_root.is_dir():

        raise FileNotFoundError(
            f"Dataset root does not exist: "
            f"{data_root}"
        )

    # =========================================================================
    # Locate old Session 01 / 2026-08-24 data
    # =========================================================================

    scope_roots = (
        find_old_scope_roots(
            data_root
        )
    )

    # =========================================================================
    # VERY IMPORTANT:
    # Detect unexpected se-01_HH-MM-SS IDs first.
    # =========================================================================

    noncanonical = (
        find_noncanonical_run_ids(
            scope_roots
        )
    )

    if noncanonical:

        print()
        print("=" * 80)
        print(
            "ABORT: NON-CANONICAL RUN IDs FOUND"
        )
        print("=" * 80)

        print(
            "The following IDs have the form:"
        )

        print(
            "    se-01_HH-MM-SS"
        )

        print(
            "instead of:"
        )

        print(
            "    se-01_run_HH-MM-SS"
        )

        print()

        for finding in noncanonical[:200]:
            print(
                f"  {finding}"
            )

        print()
        print(
            "Nothing has been changed."
        )

        raise RuntimeError(
            f"{len(noncanonical)} "
            "non-canonical run-ID "
            "occurrence(s) found."
        )

    # =========================================================================
    # Build migration plan
    # =========================================================================

    plan = build_migration_plan(
        scope_roots
    )

    print_plan(
        data_root,
        scope_roots,
        plan,
    )

    # =========================================================================
    # DRY RUN
    # =========================================================================

    if not args.apply:

        print()
        print(
            "DRY RUN COMPLETE."
        )

        print(
            "NOTHING HAS BEEN CHANGED."
        )

        print()
        print(
            "If this looks correct, "
            "run the same command again "
            "with:"
        )

        print()
        print(
            "    --apply"
        )

        return 0

    # =========================================================================
    # APPLY MIGRATION
    # =========================================================================

    print()
    print("=" * 80)
    print(
        "APPLYING MIGRATION"
    )
    print("=" * 80)

    apply_content_changes(
        plan[
            "content_changes"
        ]
    )

    apply_path_changes(
        plan[
            "path_changes"
        ]
    )

    # =========================================================================
    # Find the renamed session roots.
    # =========================================================================

    new_scope_roots = (
        find_new_scope_roots(
            data_root
        )
    )

    if not new_scope_roots:

        raise RuntimeError(
            "Migration renamed paths, "
            "but no new session roots "
            "could be found."
        )

    # =========================================================================
    # Update SHA-256 metadata.
    # =========================================================================

    (
        updated_meta_count,
        rehashed_file_count,
    ) = update_integrity_metadata(
        data_root,
        new_scope_roots,
    )

    # =========================================================================
    # Final verification.
    # =========================================================================

    verify_migration(
        data_root,
        new_scope_roots,
    )

    # =========================================================================
    # Migration report.
    # =========================================================================

    report_path = (
        save_migration_report(
            data_root,
            plan,
            updated_meta_count,
            rehashed_file_count,
        )
    )

    print()
    print("=" * 80)
    print(
        "MIGRATION SUCCESSFULLY COMPLETED"
    )
    print("=" * 80)

    print(
        f"{OLD_SESSION_ID}"
    )

    print(
        "    ->"
    )

    print(
        f"{NEW_SESSION_ID}"
    )

    print()

    print(
        f"{OLD_RUN_PREFIX}HH-MM-SS"
    )

    print(
        "    ->"
    )

    print(
        f"{NEW_RUN_PREFIX}HH-MM-SS"
    )

    print()

    print(
        "hierarchy_id:"
    )

    print(
        "    xx_01_xxx_xxx_xx"
    )

    print(
        "    ->"
    )

    print(
        "    xx_02_xxx_xxx_xx"
    )

    print()

    print(
        "Migration report:"
    )

    print(
        f"    {report_path}"
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )