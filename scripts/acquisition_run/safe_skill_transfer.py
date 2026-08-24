"""
Safe parallel transfer daemon for completed foosball skills.

Safety principle
----------------
A completed skill is NEVER moved directly.

Instead:

    SSD source
        |
        | ONE source read
        | + SHA-256 calculation
        |
        +--------------------+
        |                    |
        v                    v
      HDD 1                HDD 2
    .partial              .partial
        |                    |
        | independent         | independent
        | SHA-256 read-back   | SHA-256 read-back
        |                    |
        +---------+----------+
                  |
                  v
          BOTH VERIFIED
                  |
                  v
       final SSD verification
                  |
                  v
       delete completed skill
           data from SSD

Important
---------
The SSD source is deleted ONLY if:

    1. HDD 1 is complete and bit-identical.
    2. HDD 2 is complete and bit-identical.
    3. The SSD source still matches the original manifest
       immediately before deletion.

If ANY step fails:
    - transfer aborts
    - SSD data remains untouched

Skill logging files remain on the SSD.

The daemon reacts only to explicit marker files:

    demonstration/<session_id>/.transfer_ready/<skill_id>.ready
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


HASH_ALGORITHM = "sha256"

# Large sequential files benefit from a larger buffer.
COPY_BUFFER_SIZE = (
    32
    * 1024
    * 1024
)


# =============================================================================
# General utilities
# =============================================================================


def now_iso() -> str:
    return (
        datetime.now()
        .astimezone()
        .isoformat(
            timespec="seconds"
        )
    )


def atomic_write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    """
    Write JSON atomically.

    The final file only appears after the temporary
    file has been written and flushed successfully.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = (
        path.with_name(
            path.name
            + ".tmp"
        )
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

        os.fsync(
            file.fileno()
        )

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

        return json.load(
            file
        )


def sha256_file(
    path: Path,
) -> str:
    """
    Calculate SHA-256 without loading
    the complete file into RAM.
    """

    digest = (
        hashlib.sha256()
    )

    with path.open(
        "rb"
    ) as file:

        while True:

            block = file.read(
                COPY_BUFFER_SIZE
            )

            if not block:
                break

            digest.update(
                block
            )

    return (
        digest.hexdigest()
    )


def _write_block(
    file_obj,
    block: bytes,
) -> int:
    """
    Write one complete block.
    """

    written = file_obj.write(
        block
    )

    if written != len(
        block
    ):
        raise IOError(
            "Incomplete block write."
        )

    return int(
        written
    )


def _flush_and_sync(
    file_obj,
) -> None:
    """
    Flush Python and OS buffers.
    """

    file_obj.flush()

    os.fsync(
        file_obj.fileno()
    )


# =============================================================================
# Configuration
# =============================================================================


def load_transfer_config(
    path: Path,
) -> dict[str, Any]:

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = (
            yaml.safe_load(
                file
            )
        )

    transfer = (
        config.get(
            "transfer"
        )
    )

    if not isinstance(
        transfer,
        dict,
    ):
        raise KeyError(
            "Missing 'transfer:' block "
            "in paths_local.yaml."
        )

    required = (
        "source_root",
        "hdd_root_1",
        "hdd_root_2",
    )

    for key in required:

        if not transfer.get(
            key
        ):
            raise KeyError(
                f"Missing transfer.{key} "
                "in paths config."
            )

    source_root = Path(
        transfer[
            "source_root"
        ]
    )

    hdd_root_1 = Path(
        transfer[
            "hdd_root_1"
        ]
    )

    hdd_root_2 = Path(
        transfer[
            "hdd_root_2"
        ]
    )

    result = {
        "source_root":
            source_root,

        "hdd_root_1":
            hdd_root_1,

        "hdd_root_2":
            hdd_root_2,

        "poll_interval_s":
            float(
                transfer.get(
                    "poll_interval_s",
                    2.0,
                )
            ),
    }

    roots = [
        str(
            root.absolute()
        ).lower()

        for root in (
            source_root,
            hdd_root_1,
            hdd_root_2,
        )
    ]

    if len(
        set(
            roots
        )
    ) != 3:
        raise ValueError(
            "Source, HDD 1 and HDD 2 "
            "must be different locations."
        )

    # On Windows, require different drive letters
    # for the two HDD targets.
    if (
        hdd_root_1.drive
        and hdd_root_2.drive
        and hdd_root_1.drive.lower()
        == hdd_root_2.drive.lower()
    ):
        raise ValueError(
            "HDD 1 and HDD 2 use the same "
            "drive letter. Two physically separate "
            "backup drives are required."
        )

    return result


# =============================================================================
# Logging
# =============================================================================


def configure_logging(
    source_root: Path,
) -> logging.Logger:

    state_dir = (
        source_root
        / ".transfer_state"
    )

    state_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = logging.getLogger(
        "safe_skill_transfer"
    )

    logger.setLevel(
        logging.INFO
    )

    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(message)s"
    )

    console_handler = (
        logging.StreamHandler(
            sys.stdout
        )
    )

    console_handler.setFormatter(
        formatter
    )

    file_handler = (
        logging.FileHandler(
            state_dir
            / "transfer_daemon.log",
            encoding="utf-8",
        )
    )

    file_handler.setFormatter(
        formatter
    )

    logger.addHandler(
        console_handler
    )

    logger.addHandler(
        file_handler
    )

    return logger


# =============================================================================
# Transfer marker
# =============================================================================


def find_ready_markers(
    source_root: Path,
) -> list[Path]:

    demonstration_root = (
        source_root
        / "demonstration"
    )

    if not demonstration_root.exists():
        return []

    return sorted(
        demonstration_root.glob(
            "session-*/"
            ".transfer_ready/"
            "skill_*.ready"
        )
    )


def parse_marker(
    marker: Path,
) -> tuple[str, str]:

    session_id = (
        marker
        .parent
        .parent
        .name
    )

    skill_id = (
        marker.stem
    )

    return (
        session_id,
        skill_id,
    )


# =============================================================================
# Dataset discovery
# =============================================================================


def find_skill_directories(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> tuple[
    list[Path],
    list[Path],
]:
    """
    Find all heavy directories belonging
    to one completed skill.

    Includes:
        - valid demonstration runs
        - invalid demonstration runs
        - derived data

    These directories may be deleted from SSD
    after BOTH HDD copies were verified.
    """

    demonstration_session = (
        source_root
        / "demonstration"
        / session_id
    )

    deletable_dirs: list[
        Path
    ] = []

    # -------------------------------------------------------------------------
    # Valid runs
    # -------------------------------------------------------------------------

    valid_skill_dir = (
        demonstration_session
        / skill_id
    )

    if valid_skill_dir.exists():

        deletable_dirs.append(
            valid_skill_dir
        )

    # -------------------------------------------------------------------------
    # Invalid runs
    # -------------------------------------------------------------------------

    invalid_skill_dir = (
        demonstration_session
        / "invalid_skills"
        / skill_id
    )

    if invalid_skill_dir.exists():

        deletable_dirs.append(
            invalid_skill_dir
        )

    # -------------------------------------------------------------------------
    # Derived data
    # -------------------------------------------------------------------------

    derived_root = (
        source_root
        / "derived"
    )

    derived_dirs: list[
        Path
    ] = []

    if derived_root.exists():

        for candidate in (
            derived_root.rglob(
                skill_id
            )
        ):

            if not candidate.is_dir():
                continue

            if session_id not in (
                candidate.parts
            ):
                continue

            derived_dirs.append(
                candidate
            )

    derived_dirs = list(
        dict.fromkeys(
            derived_dirs
        )
    )

    deletable_dirs.extend(
        derived_dirs
    )

    return (
        deletable_dirs,
        derived_dirs,
    )


def find_skill_logging_files(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> list[Path]:
    """
    Skill logging files are backed up,
    but intentionally remain on SSD.
    """

    logging_dir = (
        source_root
        / "demonstration"
        / session_id
        / "in_session_logging"
    )

    if not logging_dir.exists():
        return []

    return sorted(
        path

        for path
        in logging_dir.glob(
            f"{skill_id}*"
        )

        if path.is_file()
    )


def assert_no_prevalidation_data(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> None:
    """
    Refuse to transfer a skill if unfinished
    pre-validation data still exists.
    """

    candidate = (
        source_root
        / "demonstration"
        / session_id
        / ".pre_validation"
        / skill_id
    )

    if (
        candidate.exists()
        and any(
            candidate.rglob(
                "*"
            )
        )
    ):
        raise RuntimeError(
            "Unfinished .pre_validation data "
            "exists for "
            f"{session_id}/{skill_id}. "
            "Transfer aborted."
        )


def collect_skill_files(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> tuple[
    list[Path],
    list[Path],
]:
    """
    Return:
        1. all files that must be backed up
        2. heavy directories that may later
           be deleted from SSD
    """

    (
        deletable_dirs,
        _,
    ) = find_skill_directories(
        source_root,
        session_id,
        skill_id,
    )

    files: list[
        Path
    ] = []

    for directory in (
        deletable_dirs
    ):

        files.extend(
            path

            for path
            in directory.rglob(
                "*"
            )

            if path.is_file()
        )

    # Skill logging is backed up
    # but remains on SSD.
    files.extend(
        find_skill_logging_files(
            source_root,
            session_id,
            skill_id,
        )
    )

    files = sorted(
        set(
            files
        )
    )

    return (
        files,
        deletable_dirs,
    )


# =============================================================================
# RAW metadata
# =============================================================================


def raw_files_for_metadata(
    raw_meta_path: Path,
) -> list[Path]:
    """
    Return RAW files belonging to one run:

        raw_chunks/*
        *_frames.csv
    """

    run_dir = (
        raw_meta_path.parent
    )

    result: list[
        Path
    ] = []

    raw_chunks_dir = (
        run_dir
        / "raw_chunks"
    )

    if raw_chunks_dir.exists():

        result.extend(
            sorted(
                path

                for path
                in raw_chunks_dir.rglob(
                    "*"
                )

                if path.is_file()
            )
        )

    result.extend(
        sorted(
            path

            for path
            in run_dir.glob(
                "*_frames.csv"
            )

            if path.is_file()
        )
    )

    return result


def update_raw_metadata_from_entries(
    *,
    source_root: Path,
    raw_meta_path: Path,
    entry_map: dict[
        str,
        dict[str, Any],
    ],
) -> None:
    """
    Add SHA-256 information to existing
    *_raw.meta.json using hashes that were
    already calculated DURING the HDD transfer.

    No RAW chunk is read again here.
    """

    metadata = load_json(
        raw_meta_path
    )

    integrity_entries = []

    raw_files = (
        raw_files_for_metadata(
            raw_meta_path
        )
    )

    for raw_file in raw_files:

        relative_to_dataset = (
            raw_file
            .relative_to(
                source_root
            )
            .as_posix()
        )

        transfer_entry = (
            entry_map.get(
                relative_to_dataset
            )
        )

        if transfer_entry is None:

            raise RuntimeError(
                "No transfer hash available "
                "for RAW file: "
                f"{raw_file}"
            )

        integrity_entries.append(
            {
                "path":
                    raw_file
                    .relative_to(
                        raw_meta_path.parent
                    )
                    .as_posix(),

                "size_bytes":
                    int(
                        transfer_entry[
                            "size_bytes"
                        ]
                    ),

                "sha256":
                    str(
                        transfer_entry[
                            "sha256"
                        ]
                    ),
            }
        )

    metadata[
        "integrity"
    ] = {
        "algorithm":
            HASH_ALGORITHM,

        "generated_at":
            now_iso(),

        "scope":
            "raw_acquisition_files",

        "files":
            integrity_entries,
    }

    atomic_write_json(
        raw_meta_path,
        metadata,
    )


# =============================================================================
# Manifest / transfer state
# =============================================================================


def manifest_path(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> Path:

    return (
        source_root
        / ".transfer_state"
        / session_id
        / skill_id
        / "transfer_manifest.json"
    )


def state_path(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> Path:

    return (
        source_root
        / ".transfer_state"
        / session_id
        / skill_id
        / "state.json"
    )


def save_state(
    source_root: Path,
    session_id: str,
    skill_id: str,
    state: str,
    **extra: Any,
) -> None:

    data = {
        "session_id":
            session_id,

        "skill_id":
            skill_id,

        "state":
            state,

        "updated_at":
            now_iso(),

        **extra,
    }

    atomic_write_json(
        state_path(
            source_root,
            session_id,
            skill_id,
        ),
        data,
    )


# =============================================================================
# Parallel two-HDD copy
# =============================================================================


def _finalize_verified_temp(
    *,
    source: Path,
    temp_path: Path,
    destination: Path,
    expected_sha256: str,
    expected_size: int,
    logger: logging.Logger,
) -> None:
    """
    Give a verified .partial file its final name.

    Existing target files are NEVER silently destroyed.
    """

    if destination.exists():

        existing_identical = False

        if (
            destination.stat().st_size
            == expected_size
        ):

            existing_hash = (
                sha256_file(
                    destination
                )
            )

            existing_identical = (
                existing_hash
                == expected_sha256
            )

        if existing_identical:

            logger.info(
                "Existing destination "
                "already identical: %s",
                destination,
            )

            if temp_path.exists():

                temp_path.unlink()

            return

        conflict_path = (
            destination.with_name(
                destination.name
                + ".conflict_"
                + datetime.now().strftime(
                    "%Y%m%d_%H%M%S"
                )
            )
        )

        logger.warning(
            "Existing destination differs. "
            "Preserving it as: %s",
            conflict_path,
        )

        destination.replace(
            conflict_path
        )

    try:

        shutil.copystat(
            source,
            temp_path,
        )

    except OSError as exc:

        logger.warning(
            "Could not copy file metadata "
            "for %s: %s",
            source,
            exc,
        )

    os.replace(
        temp_path,
        destination,
    )


def copy_source_to_two_targets_and_hash(
    *,
    source: Path,
    destination_1: Path,
    destination_2: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Read the SSD source exactly ONCE while:

        - calculating SHA-256
        - writing the same blocks to HDD 1
        - writing the same blocks to HDD 2

    HDD writes happen concurrently.

    Afterwards both HDD copies are read back
    concurrently and independently SHA-256 checked.

    Nothing is deleted from SSD here.
    """

    if not source.is_file():

        raise FileNotFoundError(
            f"Source file does not exist: "
            f"{source}"
        )

    destination_1.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    destination_2.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_1 = (
        destination_1.with_name(
            destination_1.name
            + ".partial"
        )
    )

    temp_2 = (
        destination_2.with_name(
            destination_2.name
            + ".partial"
        )
    )

    # Old .partial files have never been
    # fully verified and are therefore discarded.
    if temp_1.exists():

        temp_1.unlink()

    if temp_2.exists():

        temp_2.unlink()

    source_stat_before = (
        source.stat()
    )

    expected_size = int(
        source_stat_before.st_size
    )

    source_digest = (
        hashlib.sha256()
    )

    bytes_written_1 = 0
    bytes_written_2 = 0

    logger.info(
        "DUAL COPY+HASH: %s",
        source,
    )

    logger.info(
        "  -> HDD 1: %s",
        destination_1,
    )

    logger.info(
        "  -> HDD 2: %s",
        destination_2,
    )

    # =========================================================================
    # ONE SSD READ
    # =========================================================================

    with (
        source.open(
            "rb"
        ) as src,

        temp_1.open(
            "wb"
        ) as dst_1,

        temp_2.open(
            "wb"
        ) as dst_2,

        ThreadPoolExecutor(
            max_workers=2
        ) as executor,
    ):

        while True:

            block = src.read(
                COPY_BUFFER_SIZE
            )

            if not block:
                break

            # Hash exactly the bytes
            # that came from the SSD.
            source_digest.update(
                block
            )

            future_1 = (
                executor.submit(
                    _write_block,
                    dst_1,
                    block,
                )
            )

            future_2 = (
                executor.submit(
                    _write_block,
                    dst_2,
                    block,
                )
            )

            bytes_written_1 += (
                future_1.result()
            )

            bytes_written_2 += (
                future_2.result()
            )

        # Persist both target files
        # concurrently.
        sync_1 = executor.submit(
            _flush_and_sync,
            dst_1,
        )

        sync_2 = executor.submit(
            _flush_and_sync,
            dst_2,
        )

        sync_1.result()
        sync_2.result()

    # =========================================================================
    # Source stability check
    # =========================================================================

    source_stat_after = (
        source.stat()
    )

    if (
        source_stat_before.st_size
        != source_stat_after.st_size
        or
        source_stat_before.st_mtime_ns
        != source_stat_after.st_mtime_ns
    ):
        raise RuntimeError(
            "SOURCE CHANGED DURING TRANSFER. "
            "SSD source retained: "
            f"{source}"
        )

    # =========================================================================
    # Size verification
    # =========================================================================

    if (
        bytes_written_1
        != expected_size
    ):
        raise RuntimeError(
            "HDD 1 copied byte count "
            "does not match source."
        )

    if (
        bytes_written_2
        != expected_size
    ):
        raise RuntimeError(
            "HDD 2 copied byte count "
            "does not match source."
        )

    if (
        temp_1.stat().st_size
        != expected_size
    ):
        raise RuntimeError(
            f"HDD 1 size mismatch: "
            f"{temp_1}"
        )

    if (
        temp_2.stat().st_size
        != expected_size
    ):
        raise RuntimeError(
            f"HDD 2 size mismatch: "
            f"{temp_2}"
        )

    source_sha256 = (
        source_digest.hexdigest()
    )

    # =========================================================================
    # Parallel independent HDD read-back verification
    # =========================================================================

    logger.info(
        "Parallel HDD SHA-256 "
        "read-back verification..."
    )

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        hash_future_1 = (
            executor.submit(
                sha256_file,
                temp_1,
            )
        )

        hash_future_2 = (
            executor.submit(
                sha256_file,
                temp_2,
            )
        )

        hdd_1_sha256 = (
            hash_future_1.result()
        )

        hdd_2_sha256 = (
            hash_future_2.result()
        )

    if (
        hdd_1_sha256
        != source_sha256
    ):
        raise RuntimeError(
            "HDD 1 SHA-256 mismatch. "
            "SSD SOURCE RETAINED. "
            f"File: {temp_1}"
        )

    if (
        hdd_2_sha256
        != source_sha256
    ):
        raise RuntimeError(
            "HDD 2 SHA-256 mismatch. "
            "SSD SOURCE RETAINED. "
            f"File: {temp_2}"
        )

    # =========================================================================
    # Only VERIFIED temporary files become final files
    # =========================================================================

    _finalize_verified_temp(
        source=
            source,

        temp_path=
            temp_1,

        destination=
            destination_1,

        expected_sha256=
            source_sha256,

        expected_size=
            expected_size,

        logger=
            logger,
    )

    _finalize_verified_temp(
        source=
            source,

        temp_path=
            temp_2,

        destination=
            destination_2,

        expected_sha256=
            source_sha256,

        expected_size=
            expected_size,

        logger=
            logger,
    )

    logger.info(
        "DUAL VERIFIED: %s",
        source.name,
    )

    return {
        "size_bytes":
            expected_size,

        "sha256":
            source_sha256,

        "hdd_1_verified":
            True,

        "hdd_2_verified":
            True,
    }


# =============================================================================
# Fast manifest creation while copying to both HDDs
# =============================================================================


def create_manifest_and_copy_to_hdds(
    *,
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path,
    session_id: str,
    skill_id: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Build the manifest while copying the skill.

    Normal path:
        SSD file is read only once.

    The RAW metadata files are copied last because
    their integrity section is generated from hashes
    obtained while the RAW files were already being
    copied.
    """

    assert_no_prevalidation_data(
        source_root,
        session_id,
        skill_id,
    )

    (
        files,
        deletable_dirs,
    ) = collect_skill_files(
        source_root,
        session_id,
        skill_id,
    )

    if not files:

        raise RuntimeError(
            "No files found for completed skill "
            f"{session_id}/{skill_id}."
        )

    # =========================================================================
    # RAW metadata must be processed after the corresponding RAW files.
    # =========================================================================

    raw_meta_files = sorted(
        path

        for path
        in files

        if path.name.endswith(
            "_raw.meta.json"
        )
    )

    payload_files = sorted(
        path

        for path
        in files

        if path not in raw_meta_files
    )

    entries: list[
        dict[str, Any]
    ] = []

    logger.info(
        "COPY+HASH %s/%s: "
        "%d payload files",
        session_id,
        skill_id,
        len(payload_files),
    )

    # =========================================================================
    # 1. Payload files
    # =========================================================================

    for index, source_path in enumerate(
        payload_files,
        start=1,
    ):

        relative_path = (
            source_path
            .relative_to(
                source_root
            )
        )

        destination_1 = (
            hdd_root_1
            / relative_path
        )

        destination_2 = (
            hdd_root_2
            / relative_path
        )

        logger.info(
            "DUAL HDD [%d/%d]: %s",
            index,
            len(payload_files),
            relative_path,
        )

        result = (
            copy_source_to_two_targets_and_hash(
                source=
                    source_path,

                destination_1=
                    destination_1,

                destination_2=
                    destination_2,

                logger=
                    logger,
            )
        )

        entries.append(
            {
                "relative_path":
                    relative_path
                    .as_posix(),

                "size_bytes":
                    int(
                        result[
                            "size_bytes"
                        ]
                    ),

                "sha256":
                    str(
                        result[
                            "sha256"
                        ]
                    ),
            }
        )

    # =========================================================================
    # 2. Hash lookup generated from actual copy stream
    # =========================================================================

    entry_map = {
        entry[
            "relative_path"
        ]:
            entry

        for entry
        in entries
    }

    # =========================================================================
    # 3. Enrich RAW metadata without rereading RAW chunks
    # =========================================================================

    for raw_meta_path in (
        raw_meta_files
    ):

        update_raw_metadata_from_entries(
            source_root=
                source_root,

            raw_meta_path=
                raw_meta_path,

            entry_map=
                entry_map,
        )

    # =========================================================================
    # 4. Copy the UPDATED raw.meta.json files
    # =========================================================================

    for index, source_path in enumerate(
        raw_meta_files,
        start=1,
    ):

        relative_path = (
            source_path
            .relative_to(
                source_root
            )
        )

        destination_1 = (
            hdd_root_1
            / relative_path
        )

        destination_2 = (
            hdd_root_2
            / relative_path
        )

        logger.info(
            "DUAL RAW META [%d/%d]: %s",
            index,
            len(raw_meta_files),
            relative_path,
        )

        result = (
            copy_source_to_two_targets_and_hash(
                source=
                    source_path,

                destination_1=
                    destination_1,

                destination_2=
                    destination_2,

                logger=
                    logger,
            )
        )

        entries.append(
            {
                "relative_path":
                    relative_path
                    .as_posix(),

                "size_bytes":
                    int(
                        result[
                            "size_bytes"
                        ]
                    ),

                "sha256":
                    str(
                        result[
                            "sha256"
                        ]
                    ),
            }
        )

    entries.sort(
        key=lambda entry:
            entry[
                "relative_path"
            ]
    )

    manifest = {
        "manifest_version":
            2,

        "session_id":
            session_id,

        "skill_id":
            skill_id,

        "created_at":
            now_iso(),

        "hash_algorithm":
            HASH_ALGORITHM,

        "hashing_strategy":
            "source_hash_during_parallel_dual_copy",

        "files":
            entries,

        "source_deletion_policy": {
            "delete_only_after_hdd_1_verified":
                True,

            "delete_only_after_hdd_2_verified":
                True,

            "verify_source_again_before_delete":
                True,
        },

        "retained_on_source": [
            path
            .relative_to(
                source_root
            )
            .as_posix()

            for path
            in find_skill_logging_files(
                source_root,
                session_id,
                skill_id,
            )
        ],

        "deletable_directories": [
            path
            .relative_to(
                source_root
            )
            .as_posix()

            for path
            in deletable_dirs
        ],
    }

    path = manifest_path(
        source_root,
        session_id,
        skill_id,
    )

    atomic_write_json(
        path,
        manifest,
    )

    logger.info(
        "Manifest written: %s",
        path,
    )

    return manifest


# =============================================================================
# Resume path when a manifest already exists
# =============================================================================


def copy_dataset_from_manifest_to_two_hdds(
    *,
    manifest: dict[str, Any],
    source_dataset_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path,
    logger: logging.Logger,
) -> None:
    """
    Resume/recovery path.

    An existing manifest is authoritative.
    The source is copied to both HDDs and the
    source hash generated during copying must
    still match the existing manifest.
    """

    entries = (
        manifest[
            "files"
        ]
    )

    for index, entry in enumerate(
        entries,
        start=1,
    ):

        relative_path = Path(
            entry[
                "relative_path"
            ]
        )

        source = (
            source_dataset_root
            / relative_path
        )

        destination_1 = (
            hdd_root_1
            / relative_path
        )

        destination_2 = (
            hdd_root_2
            / relative_path
        )

        if not source.is_file():

            raise FileNotFoundError(
                "Source file missing during "
                "resume transfer: "
                f"{source}"
            )

        logger.info(
            "DUAL RESUME [%d/%d] %s",
            index,
            len(entries),
            relative_path,
        )

        result = (
            copy_source_to_two_targets_and_hash(
                source=
                    source,

                destination_1=
                    destination_1,

                destination_2=
                    destination_2,

                logger=
                    logger,
            )
        )

        if (
            int(
                result[
                    "size_bytes"
                ]
            )
            != int(
                entry[
                    "size_bytes"
                ]
            )
        ):
            raise RuntimeError(
                "Source size differs from "
                "existing manifest. "
                "SSD SOURCE RETAINED: "
                f"{source}"
            )

        if (
            result[
                "sha256"
            ]
            != entry[
                "sha256"
            ]
        ):
            raise RuntimeError(
                "Source SHA-256 differs from "
                "existing manifest. "
                "SSD SOURCE RETAINED: "
                f"{source}"
            )


# =============================================================================
# Independent manifest verification
# =============================================================================


def verify_dataset_against_manifest(
    root: Path,
    manifest: dict[str, Any],
    logger: logging.Logger,
    label: str,
) -> None:
    """
    Full independent verification.

    Used primarily for the final SSD check
    immediately before deletion.
    """

    entries = (
        manifest[
            "files"
        ]
    )

    logger.info(
        "Full %s verification started.",
        label,
    )

    for index, entry in enumerate(
        entries,
        start=1,
    ):

        path = (
            root
            / entry[
                "relative_path"
            ]
        )

        if not path.is_file():

            raise RuntimeError(
                f"{label}: "
                f"missing file: {path}"
            )

        if (
            path.stat().st_size
            != int(
                entry[
                    "size_bytes"
                ]
            )
        ):
            raise RuntimeError(
                f"{label}: "
                f"size mismatch: {path}"
            )

        digest = (
            sha256_file(
                path
            )
        )

        if (
            digest
            != entry[
                "sha256"
            ]
        ):
            raise RuntimeError(
                f"{label}: "
                f"SHA-256 mismatch: {path}"
            )

        logger.info(
            "%s verify [%d/%d]: OK",
            label,
            index,
            len(entries),
        )

    logger.info(
        "%s FULLY VERIFIED.",
        label,
    )


# =============================================================================
# Manifest + completion markers on backup HDDs
# =============================================================================


def copy_manifest_to_target(
    source_root: Path,
    target_root: Path,
    session_id: str,
    skill_id: str,
) -> str:

    source = (
        manifest_path(
            source_root,
            session_id,
            skill_id,
        )
    )

    destination = (
        target_root
        / ".transfer_manifests"
        / session_id
        / f"{skill_id}.json"
    )

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        source,
        destination,
    )

    source_hash = (
        sha256_file(
            source
        )
    )

    destination_hash = (
        sha256_file(
            destination
        )
    )

    if (
        source_hash
        != destination_hash
    ):
        raise RuntimeError(
            "Manifest verification failed: "
            f"{destination}"
        )

    return source_hash


def write_target_complete_marker(
    target_root: Path,
    session_id: str,
    skill_id: str,
    manifest_sha256: str,
) -> None:

    marker = (
        target_root
        / ".transfer_complete"
        / session_id
        / f"{skill_id}.json"
    )

    atomic_write_json(
        marker,
        {
            "session_id":
                session_id,

            "skill_id":
                skill_id,

            "verified_at":
                now_iso(),

            "manifest_sha256":
                manifest_sha256,
        },
    )


# =============================================================================
# Session files that remain on SSD
# =============================================================================


def sync_session_counter_snapshot(
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path,
    session_id: str,
    logger: logging.Logger,
) -> None:
    """
    Back up .run_counter.json to both HDDs.

    The original counter always remains on SSD.

    The counter may still change during acquisition,
    therefore a stable snapshot is attempted up to
    three times.
    """

    source = (
        source_root
        / "demonstration"
        / session_id
        / ".run_counter.json"
    )

    if not source.exists():
        return

    relative_path = (
        source.relative_to(
            source_root
        )
    )

    destination_1 = (
        hdd_root_1
        / relative_path
    )

    destination_2 = (
        hdd_root_2
        / relative_path
    )

    for attempt in range(
        1,
        4,
    ):

        try:

            logger.info(
                "Backing up run counter "
                "(attempt %d/3).",
                attempt,
            )

            copy_source_to_two_targets_and_hash(
                source=
                    source,

                destination_1=
                    destination_1,

                destination_2=
                    destination_2,

                logger=
                    logger,
            )

            return

        except RuntimeError as exc:

            logger.warning(
                "Could not create stable "
                "run-counter snapshot: %s",
                exc,
            )

            time.sleep(
                0.1
            )

    logger.warning(
        "Run-counter snapshot skipped "
        "after three failed attempts. "
        "SSD counter remains untouched."
    )


# =============================================================================
# Source deletion
# =============================================================================


def delete_verified_source_data(
    source_root: Path,
    manifest: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """
    Delete ONLY directories explicitly
    declared deletable in the manifest.

    Skill logging files are deliberately
    not listed here.
    """

    directories = [
        source_root
        / path

        for path
        in manifest.get(
            "deletable_directories",
            []
        )
    ]

    directories.sort(
        key=lambda path:
            len(
                path.parts
            ),
        reverse=True,
    )

    for directory in directories:

        if not directory.exists():
            continue

        logger.info(
            "Deleting VERIFIED "
            "source directory: %s",
            directory,
        )

        shutil.rmtree(
            directory
        )


# =============================================================================
# One complete skill transaction
# =============================================================================


def process_skill(
    *,
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path,
    marker: Path,
    logger: logging.Logger,
    no_delete: bool,
) -> None:

    (
        session_id,
        skill_id,
    ) = parse_marker(
        marker
    )

    logger.info(
        "=" * 72
    )

    logger.info(
        "Processing completed skill: "
        "%s / %s",
        session_id,
        skill_id,
    )

    logger.info(
        "=" * 72
    )

    state_file = (
        state_path(
            source_root,
            session_id,
            skill_id,
        )
    )

    existing_state = None

    if state_file.exists():

        existing_state = (
            load_json(
                state_file
            )
        ).get(
            "state"
        )

        if (
            existing_state
            == "COMPLETE"
        ):
            logger.info(
                "Skill already completed. "
                "Skipping."
            )

            return

        if (
            no_delete
            and existing_state
            == "BOTH_HDDS_VERIFIED_SOURCE_RETAINED"
        ):
            logger.info(
                "Skill already completed "
                "in NO-DELETE rehearsal mode. "
                "Skipping."
            )

            return

    # =========================================================================
    # Build manifest while transferring to BOTH HDDs
    # =========================================================================

    m_path = (
        manifest_path(
            source_root,
            session_id,
            skill_id,
        )
    )

    save_state(
        source_root,
        session_id,
        skill_id,
        "COPYING_TWO_HDDS",
    )

    transfer_start = (
        time.perf_counter()
    )

    if m_path.exists():

        manifest = (
            load_json(
                m_path
            )
        )

        logger.info(
            "Existing manifest loaded. "
            "Running recovery/resume transfer."
        )

        copy_dataset_from_manifest_to_two_hdds(
            manifest=
                manifest,

            source_dataset_root=
                source_root,

            hdd_root_1=
                hdd_root_1,

            hdd_root_2=
                hdd_root_2,

            logger=
                logger,
        )

    else:

        manifest = (
            create_manifest_and_copy_to_hdds(
                source_root=
                    source_root,

                hdd_root_1=
                    hdd_root_1,

                hdd_root_2=
                    hdd_root_2,

                session_id=
                    session_id,

                skill_id=
                    skill_id,

                logger=
                    logger,
            )
        )

    transfer_elapsed_s = (
        time.perf_counter()
        - transfer_start
    )

    total_bytes = sum(
        int(
            entry[
                "size_bytes"
            ]
        )

        for entry
        in manifest[
            "files"
        ]
    )

    total_gb = (
        total_bytes
        / 1_000_000_000.0
    )

    logger.info(
        "TWO-HDD COPY+VERIFY COMPLETE: "
        "%.2f GB in %.1f s "
        "(%.2f min)",
        total_gb,
        transfer_elapsed_s,
        transfer_elapsed_s
        / 60.0,
    )

    # =========================================================================
    # Copy and verify manifest itself on HDD 1
    # =========================================================================

    hdd_1_manifest_hash = (
        copy_manifest_to_target(
            source_root,
            hdd_root_1,
            session_id,
            skill_id,
        )
    )

    write_target_complete_marker(
        hdd_root_1,
        session_id,
        skill_id,
        hdd_1_manifest_hash,
    )

    # =========================================================================
    # Copy and verify manifest itself on HDD 2
    # =========================================================================

    hdd_2_manifest_hash = (
        copy_manifest_to_target(
            source_root,
            hdd_root_2,
            session_id,
            skill_id,
        )
    )

    write_target_complete_marker(
        hdd_root_2,
        session_id,
        skill_id,
        hdd_2_manifest_hash,
    )

    save_state(
        source_root,
        session_id,
        skill_id,
        "BOTH_HDDS_VERIFIED",
    )

    # =========================================================================
    # CRITICAL FINAL SOURCE VERIFICATION
    #
    # Immediately before deletion, every SSD file is
    # independently checked against the manifest.
    # =========================================================================

    final_source_start = (
        time.perf_counter()
    )

    verify_dataset_against_manifest(
        source_root,
        manifest,
        logger,
        "SOURCE_FINAL",
    )

    final_source_elapsed = (
        time.perf_counter()
        - final_source_start
    )

    logger.info(
        "FINAL SSD VERIFY COMPLETE: "
        "%.1f s (%.2f min)",
        final_source_elapsed,
        final_source_elapsed
        / 60.0,
    )

    save_state(
        source_root,
        session_id,
        skill_id,
        "BOTH_HDDS_AND_SOURCE_VERIFIED",
    )

    # =========================================================================
    # Safe rehearsal mode
    # =========================================================================

    if no_delete:

        logger.warning(
            "NO-DELETE mode active. "
            "Both HDD backups verified. "
            "SSD source retained."
        )

        save_state(
            source_root,
            session_id,
            skill_id,
            "BOTH_HDDS_VERIFIED_SOURCE_RETAINED",
        )

        return

    # =========================================================================
    # Delete ONLY heavy completed-skill data
    # =========================================================================

    delete_verified_source_data(
        source_root,
        manifest,
        logger,
    )

    # =========================================================================
    # Keep current run-counter snapshot on both HDDs
    # =========================================================================

    sync_session_counter_snapshot(
        source_root,
        hdd_root_1,
        hdd_root_2,
        session_id,
        logger,
    )

    # =========================================================================
    # Local completion marker
    # =========================================================================

    local_complete_marker = (
        source_root
        / "demonstration"
        / session_id
        / ".transfer_complete"
        / f"{skill_id}.json"
    )

    atomic_write_json(
        local_complete_marker,
        {
            "session_id":
                session_id,

            "skill_id":
                skill_id,

            "completed_at":
                now_iso(),

            "hdd_1_verified":
                True,

            "hdd_2_verified":
                True,

            "source_final_verified":
                True,

            "source_heavy_data_deleted":
                True,
        },
    )

    # Ready marker is consumed only
    # after complete safe deletion.
    if marker.exists():

        marker.unlink()

    save_state(
        source_root,
        session_id,
        skill_id,
        "COMPLETE",
    )

    logger.info(
        "=" * 72
    )

    logger.info(
        "SAFE DUAL-HDD TRANSFER COMPLETE: "
        "%s / %s",
        session_id,
        skill_id,
    )

    logger.info(
        "=" * 72
    )


# =============================================================================
# Daemon
# =============================================================================


def run_daemon(
    config: dict[str, Any],
    *,
    once: bool,
    no_delete: bool,
) -> None:

    source_root = (
        config[
            "source_root"
        ]
    )

    hdd_root_1 = (
        config[
            "hdd_root_1"
        ]
    )

    hdd_root_2 = (
        config[
            "hdd_root_2"
        ]
    )

    poll_interval_s = (
        config[
            "poll_interval_s"
        ]
    )

    if not source_root.exists():

        raise FileNotFoundError(
            "Source dataset does not exist: "
            f"{source_root}"
        )

    # Both physical backup media must
    # already be mounted and accessible.
    if (
        hdd_root_1.drive
        and not Path(
            hdd_root_1.drive
            + "\\"
        ).exists()
    ):
        raise FileNotFoundError(
            "HDD 1 is not mounted: "
            f"{hdd_root_1.drive}"
        )

    if (
        hdd_root_2.drive
        and not Path(
            hdd_root_2.drive
            + "\\"
        ).exists()
    ):
        raise FileNotFoundError(
            "HDD 2 is not mounted: "
            f"{hdd_root_2.drive}"
        )

    hdd_root_1.mkdir(
        parents=True,
        exist_ok=True,
    )

    hdd_root_2.mkdir(
        parents=True,
        exist_ok=True,
    )

    logger = (
        configure_logging(
            source_root
        )
    )

    logger.info(
        "Safe dual-HDD transfer "
        "daemon started."
    )

    logger.info(
        "SOURCE: %s",
        source_root,
    )

    logger.info(
        "HDD 1 : %s",
        hdd_root_1,
    )

    logger.info(
        "HDD 2 : %s",
        hdd_root_2,
    )

    if no_delete:

        logger.warning(
            "Running in NO-DELETE "
            "rehearsal mode."
        )

    while True:

        markers = (
            find_ready_markers(
                source_root
            )
        )

        if not markers:

            if once:

                logger.info(
                    "No ready skills found."
                )

                return

            time.sleep(
                poll_interval_s
            )

            continue

        for marker in markers:

            try:

                process_skill(
                    source_root=
                        source_root,

                    hdd_root_1=
                        hdd_root_1,

                    hdd_root_2=
                        hdd_root_2,

                    marker=
                        marker,

                    logger=
                        logger,

                    no_delete=
                        no_delete,
                )

            except KeyboardInterrupt:
                raise

            except Exception:

                # CRITICAL:
                # Any error keeps the SSD source.
                logger.exception(
                    "TRANSFER FAILED. "
                    "SSD SOURCE HAS BEEN RETAINED."
                )

        if once:
            return

        time.sleep(
            poll_interval_s
        )


# =============================================================================
# CLI
# =============================================================================


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Safely transfer completed "
            "foosball skills from SSD "
            "to two physical HDDs in parallel."
        )
    )

    parser.add_argument(
        "--paths",
        type=Path,
        default=Path(
            "configs/paths_local.yaml"
        ),
    )

    parser.add_argument(
        "--once",
        action="store_true",
        help=(
            "Process currently available "
            "markers once and exit."
        ),
    )

    parser.add_argument(
        "--no-delete",
        action="store_true",
        help=(
            "Copy and SHA-256 verify "
            "both HDD backups, but never "
            "delete SSD data. "
            "Strongly recommended for "
            "the first test."
        ),
    )

    args = (
        parser.parse_args()
    )

    config = (
        load_transfer_config(
            args.paths
        )
    )

    run_daemon(
        config,
        once=
            args.once,

        no_delete=
            args.no_delete,
    )

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )

# """
# Safe transfer daemon for completed foosball skills.
#
# Safety principle
# ----------------
# A completed skill is NEVER moved directly.
#
# Instead:
#
#     SSD source
#         ↓
#     create SHA-256 manifest
#         ↓
#     HDD copy
#         ↓
#     SHA-256 verification
#         ↓
#     Network copy
#         ↓
#     SHA-256 verification
#         ↓
#     final SSD verification
#         ↓
#     delete heavy skill data from SSD
#
# The source is deleted ONLY if:
#     1. HDD copy is complete and bit-identical
#     2. Network copy is complete and bit-identical
#     3. SSD source still matches the original manifest
#
# Skill logging files remain on the SSD.
#
# The daemon reacts ONLY to explicit marker files:
#
#     demonstration/<session_id>/.transfer_ready/<skill_id>.ready
# """
#
# from __future__ import annotations
#
# import argparse
# import hashlib
# import json
# import logging
# import os
# import shutil
# import sys
# import time
#
# from datetime import datetime
# from pathlib import Path
# from typing import Any
#
# import yaml
#
#
# HASH_ALGORITHM = "sha256"
# COPY_BUFFER_SIZE = 8 * 1024 * 1024
#
#
# # =============================================================================
# # General utilities
# # =============================================================================
#
#
# def now_iso() -> str:
#     return datetime.now().astimezone().isoformat(
#         timespec="seconds"
#     )
#
#
# def atomic_write_json(
#     path: Path,
#     data: dict[str, Any],
# ) -> None:
#     """
#     Write JSON atomically.
#
#     The final file only becomes visible after the temporary
#     file was written successfully.
#     """
#
#     path.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     temp_path = path.with_name(
#         path.name + ".tmp"
#     )
#
#     with temp_path.open(
#         "w",
#         encoding="utf-8",
#     ) as file:
#         json.dump(
#             data,
#             file,
#             indent=2,
#             ensure_ascii=False,
#         )
#
#         file.flush()
#         os.fsync(
#             file.fileno()
#         )
#
#     os.replace(
#         temp_path,
#         path,
#     )
#
#
# def sha256_file(
#     path: Path,
# ) -> str:
#     """
#     Calculate SHA-256 without loading the complete file into RAM.
#     """
#
#     digest = hashlib.sha256()
#
#     with path.open(
#         "rb"
#     ) as file:
#         while True:
#             block = file.read(
#                 COPY_BUFFER_SIZE
#             )
#
#             if not block:
#                 break
#
#             digest.update(
#                 block
#             )
#
#     return digest.hexdigest()
#
#
# def load_json(
#     path: Path,
# ) -> dict[str, Any]:
#
#     with path.open(
#         "r",
#         encoding="utf-8",
#     ) as file:
#         return json.load(
#             file
#         )
#
#
# # =============================================================================
# # Configuration
# # =============================================================================
#
#
# def load_transfer_config(
#     path: Path,
# ) -> dict[str, Any]:
#
#     with path.open(
#         "r",
#         encoding="utf-8",
#     ) as file:
#         config = yaml.safe_load(
#             file
#         )
#
#     transfer = config.get(
#         "transfer"
#     )
#
#     if not isinstance(
#         transfer,
#         dict,
#     ):
#         raise KeyError(
#             "Missing 'transfer:' block in paths_local.yaml."
#         )
#
#     required = (
#         "source_root",
#         "hdd_root",
#         "network_root",
#     )
#
#     for key in required:
#         if not transfer.get(
#             key
#         ):
#             raise KeyError(
#                 f"Missing transfer.{key} in paths config."
#             )
#
#     result = {
#         "source_root": Path(
#             transfer["source_root"]
#         ),
#
#         "hdd_root": Path(
#             transfer["hdd_root"]
#         ),
#
#         "network_root": Path(
#             transfer["network_root"]
#         ),
#
#         "poll_interval_s": float(
#             transfer.get(
#                 "poll_interval_s",
#                 2.0,
#             )
#         ),
#     }
#
#     # Prevent catastrophic configuration mistakes.
#     roots = [
#         str(
#             result["source_root"].absolute()
#         ).lower(),
#
#         str(
#             result["hdd_root"].absolute()
#         ).lower(),
#
#         str(
#             result["network_root"].absolute()
#         ).lower(),
#     ]
#
#     if len(
#         set(
#             roots
#         )
#     ) != 3:
#         raise ValueError(
#             "Source, HDD and network root must be three "
#             "different locations."
#         )
#
#     return result
#
#
# # =============================================================================
# # Logging
# # =============================================================================
#
#
# def configure_logging(
#     source_root: Path,
# ) -> logging.Logger:
#
#     state_dir = (
#         source_root
#         / ".transfer_state"
#     )
#
#     state_dir.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     logger = logging.getLogger(
#         "safe_skill_transfer"
#     )
#
#     logger.setLevel(
#         logging.INFO
#     )
#
#     logger.handlers.clear()
#
#     formatter = logging.Formatter(
#         "%(asctime)s | %(levelname)s | %(message)s"
#     )
#
#     console_handler = logging.StreamHandler(
#         sys.stdout
#     )
#
#     console_handler.setFormatter(
#         formatter
#     )
#
#     file_handler = logging.FileHandler(
#         state_dir
#         / "transfer_daemon.log",
#         encoding="utf-8",
#     )
#
#     file_handler.setFormatter(
#         formatter
#     )
#
#     logger.addHandler(
#         console_handler
#     )
#
#     logger.addHandler(
#         file_handler
#     )
#
#     return logger
#
#
# # =============================================================================
# # Transfer marker
# # =============================================================================
#
#
# def find_ready_markers(
#     source_root: Path,
# ) -> list[Path]:
#
#     demonstration_root = (
#         source_root
#         / "demonstration"
#     )
#
#     if not demonstration_root.exists():
#         return []
#
#     return sorted(
#         demonstration_root.glob(
#             "session-*/.transfer_ready/skill_*.ready"
#         )
#     )
#
#
# def parse_marker(
#     marker: Path,
# ) -> tuple[str, str]:
#
#     session_id = (
#         marker
#         .parent
#         .parent
#         .name
#     )
#
#     skill_id = (
#         marker.stem
#     )
#
#     return (
#         session_id,
#         skill_id,
#     )
#
#
# # =============================================================================
# # RAW metadata integrity
# # =============================================================================
#
#
# def raw_files_for_metadata(
#     raw_meta_path: Path,
# ) -> list[Path]:
#     """
#     Determine RAW acquisition files belonging to one run.
#
#     Expected run structure:
#
#         <run>/
#         ├── raw_chunks/
#         │   ├── chunk_0000.npy
#         │   └── ...
#         ├── <run>_frames.csv
#         └── <run>_raw.meta.json
#     """
#
#     run_dir = raw_meta_path.parent
#
#     result: list[Path] = []
#
#     raw_chunks_dir = (
#         run_dir
#         / "raw_chunks"
#     )
#
#     if raw_chunks_dir.exists():
#         result.extend(
#             sorted(
#                 path
#                 for path
#                 in raw_chunks_dir.rglob("*")
#                 if path.is_file()
#             )
#         )
#
#     result.extend(
#         sorted(
#             path
#             for path
#             in run_dir.glob("*_frames.csv")
#             if path.is_file()
#         )
#     )
#
#     return result
#
#
# def add_integrity_to_raw_metadata(
#     raw_meta_path: Path,
#     logger: logging.Logger,
# ) -> None:
#     """
#     Add SHA-256 information to an existing RAW metadata file.
#
#     Existing metadata fields are left untouched.
#     """
#
#     metadata = load_json(
#         raw_meta_path
#     )
#
#     raw_files = raw_files_for_metadata(
#         raw_meta_path
#     )
#
#     if not raw_files:
#         raise RuntimeError(
#             "No RAW files found for metadata: "
#             f"{raw_meta_path}"
#         )
#
#     entries = []
#
#     logger.info(
#         "Generating RAW checksums: %s",
#         raw_meta_path,
#     )
#
#     for path in raw_files:
#
#         digest = sha256_file(
#             path
#         )
#
#         entries.append(
#             {
#                 "path": str(
#                     path.relative_to(
#                         raw_meta_path.parent
#                     )
#                 ).replace(
#                     "\\",
#                     "/",
#                 ),
#
#                 "size_bytes": (
#                     path.stat().st_size
#                 ),
#
#                 "sha256": digest,
#             }
#         )
#
#     metadata["integrity"] = {
#         "algorithm": HASH_ALGORITHM,
#         "generated_at": now_iso(),
#         "scope": "raw_acquisition_files",
#         "files": entries,
#     }
#
#     atomic_write_json(
#         raw_meta_path,
#         metadata,
#     )
#
#
# # =============================================================================
# # Determine all data belonging to one completed skill
# # =============================================================================
#
#
# def find_skill_directories(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> tuple[list[Path], list[Path]]:
#     """
#     Returns:
#         copy/delete directories,
#         derived directories
#
#     Skill logging is handled separately because it must remain on the SSD.
#     """
#
#     demonstration_session = (
#         source_root
#         / "demonstration"
#         / session_id
#     )
#
#     deletable_dirs: list[Path] = []
#
#     # -------------------------------------------------------------------------
#     # Valid runs
#     # -------------------------------------------------------------------------
#
#     valid_skill_dir = (
#         demonstration_session
#         / skill_id
#     )
#
#     if valid_skill_dir.exists():
#         deletable_dirs.append(
#             valid_skill_dir
#         )
#
#     # -------------------------------------------------------------------------
#     # Invalid runs
#     # -------------------------------------------------------------------------
#
#     invalid_skill_dir = (
#         demonstration_session
#         / "invalid_skills"
#         / skill_id
#     )
#
#     if invalid_skill_dir.exists():
#         deletable_dirs.append(
#             invalid_skill_dir
#         )
#
#     # -------------------------------------------------------------------------
#     # Derived data
#     #
#     # Supports structures such as:
#     #
#     # derived/trajectory/<session>/<skill>/
#     # derived/filtered/<session>/<skill>/
#     # derived/representation/<session>/<skill>/
#     # -------------------------------------------------------------------------
#
#     derived_root = (
#         source_root
#         / "derived"
#     )
#
#     derived_dirs: list[Path] = []
#
#     if derived_root.exists():
#
#         for candidate in derived_root.rglob(
#             skill_id
#         ):
#
#             if not candidate.is_dir():
#                 continue
#
#             if session_id not in candidate.parts:
#                 continue
#
#             derived_dirs.append(
#                 candidate
#             )
#
#     # Remove duplicates while preserving order.
#     derived_dirs = list(
#         dict.fromkeys(
#             derived_dirs
#         )
#     )
#
#     deletable_dirs.extend(
#         derived_dirs
#     )
#
#     return (
#         deletable_dirs,
#         derived_dirs,
#     )
#
#
# def find_skill_logging_files(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> list[Path]:
#     """
#     Skill logging is copied and verified, but NEVER deleted.
#     """
#
#     logging_dir = (
#         source_root
#         / "demonstration"
#         / session_id
#         / "in_session_logging"
#     )
#
#     if not logging_dir.exists():
#         return []
#
#     return sorted(
#         path
#         for path
#         in logging_dir.glob(
#             f"{skill_id}*"
#         )
#         if path.is_file()
#     )
#
#
# def assert_no_prevalidation_data(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> None:
#     """
#     Safety stop if unfinished acquisition data still exists.
#     """
#
#     candidate = (
#         source_root
#         / "demonstration"
#         / session_id
#         / ".pre_validation"
#         / skill_id
#     )
#
#     if (
#         candidate.exists()
#         and any(
#             candidate.rglob("*")
#         )
#     ):
#         raise RuntimeError(
#             "Unfinished .pre_validation data exists for "
#             f"{session_id}/{skill_id}. "
#             "Transfer aborted."
#         )
#
#
# def collect_skill_files(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> tuple[list[Path], list[Path]]:
#     """
#     Returns:
#         all files that must be backed up,
#         directories that may later be deleted.
#     """
#
#     deletable_dirs, _ = (
#         find_skill_directories(
#             source_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     files: list[Path] = []
#
#     for directory in deletable_dirs:
#
#         files.extend(
#             path
#             for path
#             in directory.rglob("*")
#             if path.is_file()
#         )
#
#     # Logging must also be backed up,
#     # but remains on the SSD.
#     files.extend(
#         find_skill_logging_files(
#             source_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     files = sorted(
#         set(
#             files
#         )
#     )
#
#     return (
#         files,
#         deletable_dirs,
#     )
#
#
# # =============================================================================
# # Manifest
# # =============================================================================
#
#
# def manifest_path(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> Path:
#
#     return (
#         source_root
#         / ".transfer_state"
#         / session_id
#         / skill_id
#         / "transfer_manifest.json"
#     )
#
#
# def state_path(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> Path:
#
#     return (
#         source_root
#         / ".transfer_state"
#         / session_id
#         / skill_id
#         / "state.json"
#     )
#
#
# def save_state(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
#     state: str,
#     **extra: Any,
# ) -> None:
#
#     data = {
#         "session_id": session_id,
#         "skill_id": skill_id,
#         "state": state,
#         "updated_at": now_iso(),
#         **extra,
#     }
#
#     atomic_write_json(
#         state_path(
#             source_root,
#             session_id,
#             skill_id,
#         ),
#         data,
#     )
#
#
# def prepare_raw_metadata(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
#     logger: logging.Logger,
# ) -> None:
#     """
#     Find all RAW metadata files in valid and invalid runs
#     and add SHA-256 information to them.
#     """
#
#     dirs, _ = find_skill_directories(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     raw_meta_files: list[Path] = []
#
#     for directory in dirs:
#
#         if (
#             "demonstration"
#             not in directory.parts
#         ):
#             continue
#
#         raw_meta_files.extend(
#             directory.rglob(
#                 "*_raw.meta.json"
#             )
#         )
#
#     for meta_path in sorted(
#         set(
#             raw_meta_files
#         )
#     ):
#         add_integrity_to_raw_metadata(
#             meta_path,
#             logger,
#         )
#
#
#
# def collect_existing_raw_hashes(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> dict[Path, dict[str, Any]]:
#     """
#     Collect SHA-256 values already stored in *_raw.meta.json.
#
#     This avoids hashing large RAW chunks a second time when
#     the skill-wide transfer manifest is created.
#     """
#
#     hash_cache: dict[
#         Path,
#         dict[str, Any],
#     ] = {}
#
#     directories, _ = (
#         find_skill_directories(
#             source_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     for directory in directories:
#
#         if (
#             "demonstration"
#             not in directory.parts
#         ):
#             continue
#
#         for meta_path in directory.rglob(
#             "*_raw.meta.json"
#         ):
#
#             metadata = load_json(
#                 meta_path
#             )
#
#             integrity = metadata.get(
#                 "integrity",
#                 {}
#             )
#
#             for entry in integrity.get(
#                 "files",
#                 []
#             ):
#
#                 file_path = (
#                     meta_path.parent
#                     / entry["path"]
#                 ).resolve()
#
#                 hash_cache[
#                     file_path
#                 ] = {
#                     "size_bytes":
#                         int(
#                             entry[
#                                 "size_bytes"
#                             ]
#                         ),
#
#                     "sha256":
#                         str(
#                             entry[
#                                 "sha256"
#                             ]
#                         ),
#                 }
#
#     return hash_cache
#
#
# def create_manifest(
#     source_root: Path,
#     session_id: str,
#     skill_id: str,
#     logger: logging.Logger,
# ) -> dict[str, Any]:
#
#     assert_no_prevalidation_data(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     # Add per-run RAW hashes BEFORE the metadata itself
#     # becomes part of the skill-wide manifest.
#     prepare_raw_metadata(
#         source_root,
#         session_id,
#         skill_id,
#         logger,
#     )
#
#     existing_raw_hashes = (
#         collect_existing_raw_hashes(
#             source_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     files, deletable_dirs = (
#         collect_skill_files(
#             source_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     if not files:
#         raise RuntimeError(
#             "No files found for completed skill "
#             f"{session_id}/{skill_id}."
#         )
#
#     entries = []
#
#     logger.info(
#         "Creating skill manifest for %s/%s (%d files)",
#         session_id,
#         skill_id,
#         len(files),
#     )
#
#     for index, path in enumerate(
#         files,
#         start=1,
#     ):
#
#         relative_path = (
#             path.relative_to(
#                 source_root
#             )
#         )
#
#         logger.info(
#             "Hash source [%d/%d]: %s",
#             index,
#             len(files),
#             relative_path,
#         )
#
#         # entries.append(
#         #     {
#         #         "relative_path": str(
#         #             relative_path
#         #         ).replace(
#         #             "\\",
#         #             "/",
#         #         ),
#         #
#         #         "size_bytes": (
#         #             path.stat().st_size
#         #         ),
#         #
#         #         "sha256": sha256_file(
#         #             path
#         #         ),
#         #     }
#         # )
#
#         resolved_path = path.resolve()
#
#         cached = existing_raw_hashes.get(
#             resolved_path
#         )
#
#         current_size = (
#             path.stat().st_size
#         )
#
#         if (
#                 cached is not None
#                 and cached["size_bytes"]
#                 == current_size
#         ):
#
#             file_sha256 = (
#                 cached["sha256"]
#             )
#
#             logger.info(
#                 "Reusing RAW checksum: %s",
#                 relative_path,
#             )
#
#         else:
#
#             file_sha256 = sha256_file(
#                 path
#             )
#
#         entries.append(
#             {
#                 "relative_path": str(
#                     relative_path
#                 ).replace(
#                     "\\",
#                     "/",
#                 ),
#
#                 "size_bytes":
#                     current_size,
#
#                 "sha256":
#                     file_sha256,
#             }
#         )
#
#     manifest = {
#         "manifest_version": 1,
#
#         "session_id": session_id,
#         "skill_id": skill_id,
#
#         "created_at": now_iso(),
#
#         "hash_algorithm": HASH_ALGORITHM,
#
#         "files": entries,
#
#         "source_deletion_policy": {
#             "delete_only_after_hdd_verified": True,
#             "delete_only_after_network_verified": True,
#             "verify_source_again_before_delete": True,
#         },
#
#         "retained_on_source": [
#             str(
#                 path.relative_to(
#                     source_root
#                 )
#             ).replace(
#                 "\\",
#                 "/",
#             )
#             for path
#             in find_skill_logging_files(
#                 source_root,
#                 session_id,
#                 skill_id,
#             )
#         ],
#
#         "deletable_directories": [
#             str(
#                 path.relative_to(
#                     source_root
#                 )
#             ).replace(
#                 "\\",
#                 "/",
#             )
#             for path
#             in deletable_dirs
#         ],
#     }
#
#     path = manifest_path(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     atomic_write_json(
#         path,
#         manifest,
#     )
#
#     logger.info(
#         "Manifest written: %s",
#         path,
#     )
#
#     return manifest
#
#
# # =============================================================================
# # Verified copying
# # =============================================================================
#
#
# def expected_entry_map(
#     manifest: dict[str, Any],
# ) -> dict[str, dict[str, Any]]:
#
#     return {
#         entry["relative_path"]:
#             entry
#
#         for entry
#         in manifest["files"]
#     }
#
#
# def safely_copy_one_file(
#     source: Path,
#     destination: Path,
#     expected_sha256: str,
#     expected_size: int,
#     logger: logging.Logger,
# ) -> None:
#     """
#     Copy one file to a temporary target.
#
#     Only after SHA-256 verification is the temporary file renamed
#     to its final destination.
#     """
#
#     destination.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     # Existing correct destination:
#     # no need to copy again.
#     if destination.exists():
#
#         if (
#             destination.stat().st_size
#             == expected_size
#         ):
#
#             existing_hash = sha256_file(
#                 destination
#             )
#
#             if (
#                 existing_hash
#                 == expected_sha256
#             ):
#                 logger.info(
#                     "Already verified: %s",
#                     destination,
#                 )
#                 return
#
#         # Never silently overwrite conflicting data.
#         conflict_path = (
#             destination.with_name(
#                 destination.name
#                 + ".conflict_"
#                 + datetime.now().strftime(
#                     "%Y%m%d_%H%M%S"
#                 )
#             )
#         )
#
#         logger.warning(
#             "Existing target differs. Preserving as: %s",
#             conflict_path,
#         )
#
#         destination.replace(
#             conflict_path
#         )
#
#     temp_path = destination.with_name(
#         destination.name
#         + ".partial"
#     )
#
#     if temp_path.exists():
#         temp_path.unlink()
#
#     logger.info(
#         "Copying: %s -> %s",
#         source,
#         destination,
#     )
#
#     shutil.copy2(
#         source,
#         temp_path,
#     )
#
#     if (
#         temp_path.stat().st_size
#         != expected_size
#     ):
#         raise RuntimeError(
#             "Size mismatch after copy: "
#             f"{temp_path}"
#         )
#
#     copied_hash = sha256_file(
#         temp_path
#     )
#
#     if (
#         copied_hash
#         != expected_sha256
#     ):
#         raise RuntimeError(
#             "SHA-256 mismatch after copy: "
#             f"{temp_path}"
#         )
#
#     os.replace(
#         temp_path,
#         destination,
#     )
#
#     logger.info(
#         "VERIFIED: %s",
#         destination,
#     )
#
#
# def copy_dataset_from_manifest(
#     manifest: dict[str, Any],
#     source_dataset_root: Path,
#     destination_dataset_root: Path,
#     logger: logging.Logger,
# ) -> None:
#
#     entries = manifest["files"]
#
#     for index, entry in enumerate(
#         entries,
#         start=1,
#     ):
#
#         relative_path = Path(
#             entry["relative_path"]
#         )
#
#         source = (
#             source_dataset_root
#             / relative_path
#         )
#
#         destination = (
#             destination_dataset_root
#             / relative_path
#         )
#
#         if not source.exists():
#             raise FileNotFoundError(
#                 "Source file disappeared during transfer: "
#                 f"{source}"
#             )
#
#         logger.info(
#             "Transfer [%d/%d] %s",
#             index,
#             len(entries),
#             relative_path,
#         )
#
#         safely_copy_one_file(
#             source=source,
#             destination=destination,
#             expected_sha256=entry["sha256"],
#             expected_size=int(
#                 entry["size_bytes"]
#             ),
#             logger=logger,
#         )
#
#
# def verify_dataset_against_manifest(
#     root: Path,
#     manifest: dict[str, Any],
#     logger: logging.Logger,
#     label: str,
# ) -> None:
#     """
#     Full independent verification.
#
#     Every file is read again from the target medium.
#     """
#
#     entries = manifest["files"]
#
#     logger.info(
#         "Full %s verification started.",
#         label,
#     )
#
#     for index, entry in enumerate(
#         entries,
#         start=1,
#     ):
#
#         path = (
#             root
#             / entry["relative_path"]
#         )
#
#         if not path.is_file():
#             raise RuntimeError(
#                 f"{label}: missing file: {path}"
#             )
#
#         if (
#             path.stat().st_size
#             != int(
#                 entry["size_bytes"]
#             )
#         ):
#             raise RuntimeError(
#                 f"{label}: size mismatch: {path}"
#             )
#
#         digest = sha256_file(
#             path
#         )
#
#         if (
#             digest
#             != entry["sha256"]
#         ):
#             raise RuntimeError(
#                 f"{label}: SHA-256 mismatch: {path}"
#             )
#
#         logger.info(
#             "%s verify [%d/%d]: OK",
#             label,
#             index,
#             len(entries),
#         )
#
#     logger.info(
#         "%s FULLY VERIFIED.",
#         label,
#     )
#
#
# # =============================================================================
# # Manifest + completion markers on backup media
# # =============================================================================
#
#
# def copy_manifest_to_target(
#     source_root: Path,
#     target_root: Path,
#     session_id: str,
#     skill_id: str,
# ) -> str:
#
#     source = manifest_path(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     destination = (
#         target_root
#         / ".transfer_manifests"
#         / session_id
#         / f"{skill_id}.json"
#     )
#
#     destination.parent.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     shutil.copy2(
#         source,
#         destination,
#     )
#
#     source_hash = sha256_file(
#         source
#     )
#
#     destination_hash = sha256_file(
#         destination
#     )
#
#     if (
#         source_hash
#         != destination_hash
#     ):
#         raise RuntimeError(
#             "Manifest verification failed: "
#             f"{destination}"
#         )
#
#     return source_hash
#
#
# def write_target_complete_marker(
#     target_root: Path,
#     session_id: str,
#     skill_id: str,
#     manifest_sha256: str,
# ) -> None:
#
#     marker = (
#         target_root
#         / ".transfer_complete"
#         / session_id
#         / f"{skill_id}.json"
#     )
#
#     atomic_write_json(
#         marker,
#         {
#             "session_id": session_id,
#             "skill_id": skill_id,
#             "verified_at": now_iso(),
#             "manifest_sha256": (
#                 manifest_sha256
#             ),
#         },
#     )
#
#
# # =============================================================================
# # Session files that remain on SSD
# # =============================================================================
#
#
# def sync_session_counter_snapshot(
#     source_root: Path,
#     hdd_root: Path,
#     network_root: Path,
#     session_id: str,
#     logger: logging.Logger,
# ) -> None:
#     """
#     Backup the current .run_counter.json snapshot.
#
#     It is NEVER deleted from SSD and is not part of the deletion gate.
#     """
#
#     source = (
#         source_root
#         / "demonstration"
#         / session_id
#         / ".run_counter.json"
#     )
#
#     if not source.exists():
#         return
#
#     # Because the counter can still change during acquisition,
#     # make a consistent snapshot:
#     #
#     # hash before copy -> copy -> hash source again.
#     # Retry if it changed while copying.
#
#     for attempt in range(
#         3
#     ):
#
#         hash_before = sha256_file(
#             source
#         )
#
#         size_before = (
#             source.stat().st_size
#         )
#
#         destinations = (
#             hdd_root
#             / source.relative_to(
#                 source_root
#             ),
#
#             network_root
#             / source.relative_to(
#                 source_root
#             ),
#         )
#
#         changed = False
#
#         for destination in destinations:
#
#             safely_copy_one_file(
#                 source=source,
#                 destination=destination,
#                 expected_sha256=hash_before,
#                 expected_size=size_before,
#                 logger=logger,
#             )
#
#             hash_after = sha256_file(
#                 source
#             )
#
#             if (
#                 hash_after
#                 != hash_before
#             ):
#                 changed = True
#                 break
#
#         if not changed:
#             return
#
#         logger.warning(
#             ".run_counter changed during snapshot. Retrying."
#         )
#
#     logger.warning(
#         "Could not create stable .run_counter snapshot. "
#         "Source remains untouched."
#     )
#
#
# # =============================================================================
# # Source deletion
# # =============================================================================
#
#
# def delete_verified_source_data(
#     source_root: Path,
#     manifest: dict[str, Any],
#     logger: logging.Logger,
# ) -> None:
#     """
#     Delete ONLY directories explicitly marked as deletable.
#
#     Skill logging files are deliberately not listed here.
#     """
#
#     directories = [
#         source_root
#         / path
#
#         for path
#         in manifest.get(
#             "deletable_directories",
#             []
#         )
#     ]
#
#     # Remove deepest paths first.
#     directories.sort(
#         key=lambda path: len(
#             path.parts
#         ),
#         reverse=True,
#     )
#
#     for directory in directories:
#
#         if not directory.exists():
#             continue
#
#         logger.info(
#             "Deleting VERIFIED source directory: %s",
#             directory,
#         )
#
#         shutil.rmtree(
#             directory
#         )
#
#
# # =============================================================================
# # One complete skill transaction
# # =============================================================================
#
#
# def process_skill(
#     source_root: Path,
#     hdd_root: Path,
#     network_root: Path,
#     marker: Path,
#     logger: logging.Logger,
#     no_delete: bool,
# ) -> None:
#
#     session_id, skill_id = (
#         parse_marker(
#             marker
#         )
#     )
#
#     logger.info(
#         "=" * 72
#     )
#
#     logger.info(
#         "Processing completed skill: %s / %s",
#         session_id,
#         skill_id,
#     )
#
#     logger.info(
#         "=" * 72
#     )
#
#     state_file = state_path(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     if state_file.exists():
#
#         existing_state = load_json(
#             state_file
#         )
#
#         if (
#             existing_state.get(
#                 "state"
#             )
#             == "COMPLETE"
#         ):
#             logger.info(
#                 "Skill already completed. Skipping."
#             )
#             return
#
#     # -------------------------------------------------------------------------
#     # 1. Create/load manifest
#     # -------------------------------------------------------------------------
#
#     m_path = manifest_path(
#         source_root,
#         session_id,
#         skill_id,
#     )
#
#     if m_path.exists():
#
#         manifest = load_json(
#             m_path
#         )
#
#         logger.info(
#             "Existing manifest loaded."
#         )
#
#     else:
#
#         save_state(
#             source_root,
#             session_id,
#             skill_id,
#             "PREPARING_MANIFEST",
#         )
#
#         manifest = create_manifest(
#             source_root,
#             session_id,
#             skill_id,
#             logger,
#         )
#
#     # # -------------------------------------------------------------------------
#     # # 2. Verify source before starting transfer
#     # # -------------------------------------------------------------------------
#     #
#     # save_state(
#     #     source_root,
#     #     session_id,
#     #     skill_id,
#     #     "VERIFYING_SOURCE",
#     # )
#     #
#     # verify_dataset_against_manifest(
#     #     source_root,
#     #     manifest,
#     #     logger,
#     #     "SOURCE",
#     # )
#
#     # -------------------------------------------------------------------------
#     # 3. HDD
#     # -------------------------------------------------------------------------
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "COPYING_HDD",
#     )
#
#     copy_dataset_from_manifest(
#         manifest=manifest,
#         source_dataset_root=source_root,
#         destination_dataset_root=hdd_root,
#         logger=logger,
#     )
#
#     # # Completely independent second read from HDD.
#     # verify_dataset_against_manifest(
#     #     hdd_root,
#     #     manifest,
#     #     logger,
#     #     "HDD",
#     # )
#
#     hdd_manifest_hash = (
#         copy_manifest_to_target(
#             source_root,
#             hdd_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     write_target_complete_marker(
#         hdd_root,
#         session_id,
#         skill_id,
#         hdd_manifest_hash,
#     )
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "HDD_VERIFIED",
#     )
#
#     # -------------------------------------------------------------------------
#     # 4. Network
#     #
#     # Network is copied FROM THE VERIFIED HDD.
#     # SSD remains untouched during this complete phase.
#     # -------------------------------------------------------------------------
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "COPYING_NETWORK",
#     )
#
#     copy_dataset_from_manifest(
#         manifest=manifest,
#         source_dataset_root=hdd_root,
#         destination_dataset_root=network_root,
#         logger=logger,
#     )
#
#     # verify_dataset_against_manifest(
#     #     network_root,
#     #     manifest,
#     #     logger,
#     #     "NETWORK",
#     # )
#
#     network_manifest_hash = (
#         copy_manifest_to_target(
#             source_root,
#             network_root,
#             session_id,
#             skill_id,
#         )
#     )
#
#     write_target_complete_marker(
#         network_root,
#         session_id,
#         skill_id,
#         network_manifest_hash,
#     )
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "NETWORK_VERIFIED",
#     )
#
#     # -------------------------------------------------------------------------
#     # 5. CRITICAL final source verification
#     #
#     # Do not trust the original source hash blindly.
#     # Read every SSD file again immediately before deleting anything.
#     # -------------------------------------------------------------------------
#
#     verify_dataset_against_manifest(
#         source_root,
#         manifest,
#         logger,
#         "SOURCE_FINAL",
#     )
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "ALL_THREE_VERIFIED",
#     )
#
#     # -------------------------------------------------------------------------
#     # Optional safe rehearsal:
#     # keep SSD source despite successful transfer.
#     # -------------------------------------------------------------------------
#
#     if no_delete:
#
#         logger.warning(
#             "NO-DELETE mode active. "
#             "Both backups verified, SSD source retained."
#         )
#
#         save_state(
#             source_root,
#             session_id,
#             skill_id,
#             "BOTH_BACKUPS_VERIFIED_SOURCE_RETAINED",
#         )
#
#         return
#
#     # -------------------------------------------------------------------------
#     # 6. Delete ONLY heavy completed-skill data
#     # -------------------------------------------------------------------------
#
#     delete_verified_source_data(
#         source_root,
#         manifest,
#         logger,
#     )
#
#     # -------------------------------------------------------------------------
#     # 7. Session counter snapshot
#     #
#     # Counter itself remains on SSD.
#     # -------------------------------------------------------------------------
#
#     sync_session_counter_snapshot(
#         source_root,
#         hdd_root,
#         network_root,
#         session_id,
#         logger,
#     )
#
#     # -------------------------------------------------------------------------
#     # 8. Local completion marker
#     # -------------------------------------------------------------------------
#
#     local_complete_marker = (
#         source_root
#         / "demonstration"
#         / session_id
#         / ".transfer_complete"
#         / f"{skill_id}.json"
#     )
#
#     atomic_write_json(
#         local_complete_marker,
#         {
#             "session_id": session_id,
#             "skill_id": skill_id,
#             "completed_at": now_iso(),
#             "hdd_verified": True,
#             "network_verified": True,
#             "source_heavy_data_deleted": True,
#         },
#     )
#
#     # Ready marker is no longer required.
#     if marker.exists():
#         marker.unlink()
#
#     save_state(
#         source_root,
#         session_id,
#         skill_id,
#         "COMPLETE",
#     )
#
#     logger.info(
#         "SAFE TRANSFER COMPLETE: %s / %s",
#         session_id,
#         skill_id,
#     )
#
#
# # =============================================================================
# # Daemon
# # =============================================================================
#
#
# def run_daemon(
#     config: dict[str, Any],
#     *,
#     once: bool,
#     no_delete: bool,
# ) -> None:
#
#     source_root = config[
#         "source_root"
#     ]
#
#     hdd_root = config[
#         "hdd_root"
#     ]
#
#     network_root = config[
#         "network_root"
#     ]
#
#     poll_interval_s = config[
#         "poll_interval_s"
#     ]
#
#     if not source_root.exists():
#         raise FileNotFoundError(
#             f"Source dataset does not exist: {source_root}"
#         )
#
#     # Do not require the network root to exist beforehand:
#     # disconnected network locations are handled during transfer.
#     hdd_root.mkdir(
#         parents=True,
#         exist_ok=True,
#     )
#
#     logger = configure_logging(
#         source_root
#     )
#
#     logger.info(
#         "Safe transfer daemon started."
#     )
#
#     logger.info(
#         "SOURCE : %s",
#         source_root,
#     )
#
#     logger.info(
#         "HDD    : %s",
#         hdd_root,
#     )
#
#     logger.info(
#         "NETWORK: %s",
#         network_root,
#     )
#
#     if no_delete:
#         logger.warning(
#             "Running in NO-DELETE rehearsal mode."
#         )
#
#     while True:
#
#         markers = find_ready_markers(
#             source_root
#         )
#
#         if not markers:
#
#             if once:
#                 logger.info(
#                     "No ready skills found."
#                 )
#                 return
#
#             time.sleep(
#                 poll_interval_s
#             )
#
#             continue
#
#         for marker in markers:
#
#             try:
#
#                 process_skill(
#                     source_root=source_root,
#                     hdd_root=hdd_root,
#                     network_root=network_root,
#                     marker=marker,
#                     logger=logger,
#                     no_delete=no_delete,
#                 )
#
#             except KeyboardInterrupt:
#                 raise
#
#             except Exception:
#
#                 # Absolutely critical:
#                 # errors NEVER trigger source deletion.
#                 logger.exception(
#                     "TRANSFER FAILED. "
#                     "SSD SOURCE HAS BEEN RETAINED."
#                 )
#
#         if once:
#             return
#
#         time.sleep(
#             poll_interval_s
#         )
#
#
# # =============================================================================
# # CLI
# # =============================================================================
#
#
# def main() -> int:
#
#     parser = argparse.ArgumentParser(
#         description=(
#             "Safely transfer completed foosball skills "
#             "from SSD to HDD and network storage."
#         )
#     )
#
#     parser.add_argument(
#         "--paths",
#         type=Path,
#         default=Path(
#             "configs/paths_local.yaml"
#         ),
#     )
#
#     parser.add_argument(
#         "--once",
#         action="store_true",
#         help=(
#             "Process currently available markers once "
#             "and exit."
#         ),
#     )
#
#     parser.add_argument(
#         "--no-delete",
#         action="store_true",
#         help=(
#             "Copy and SHA-256 verify both backups, "
#             "but never delete SSD data. "
#             "Recommended for the first test."
#         ),
#     )
#
#     args = parser.parse_args()
#
#     config = load_transfer_config(
#         args.paths
#     )
#
#     run_daemon(
#         config,
#         once=args.once,
#         no_delete=args.no_delete,
#     )
#
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(
#         main()
#     )