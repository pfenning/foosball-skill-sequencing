"""
Safely transfer completed foosball skills from SSD storage to one or two independent HDD backup targets.

The transfer is initiated exclusively by explicit skill-completion markers:
    demonstration/<session_id>/.transfer_ready/<skill_id>.ready

For every transferred file, the SSD source is read while its SHA-256 digest is calculated. The resulting HDD copy is then read back independently and verified against the source digest.

With ``USE_HDD_2 = False``:
    SSD
     |
     | source read + SHA-256
     v
    HDD 1
     |
     | independent SHA-256 read-back
     v
    verified
     |
     | final independent SSD verification
     v
    delete heavy completed-skill data from SSD

With ``USE_HDD_2 = True``:
              +--> HDD 1 --> independent SHA-256 read-back
              |
    SSD ------+
              |
              +--> HDD 2 --> independent SHA-256 read-back

                     both verified
                          |
                          v
                final SSD verification
                          |
                          v
                delete heavy skill data

Critical safety requirement
---------------------------
Heavy source data on the SSD are never deleted unless:

1. every enabled HDD copy has been written successfully,
2. every enabled HDD copy has been independently SHA-256 verified,
3. the SSD source is independently verified against the manifest immediately before deletion.

Any exception before the deletion stage leaves the heavy SSD source data untouched.

Skill-level logging files and ``.run_counter.json`` remain on the SSD.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root.#
# The current code uses:#
#   USE_HDD_2 = True
#
# Therefore both transfer.hdd_root_1 and transfer.hdd_root_2 must be configured in configs/paths_local.yaml and both drives must be mounted.
#
# -------------------------------------------------------------------------
# Recommended first test
# -------------------------------------------------------------------------
#
# Process all currently available .transfer_ready markers once, verify both HDD backups and the SSD source, but retain all SSD skill data:
#   python .\scripts\acquisition_run\safe_skill_transfer.py --once --no-delete
#
# This is the recommended command for validating the complete transfer and verification workflow without allowing source deletion.
#
# -------------------------------------------------------------------------
# Process ready skills once
# -------------------------------------------------------------------------
#
# Process all currently available .transfer_ready markers once and exit. After successful HDD and final SSD verification, heavy completed-skill data are deleted from the SSD:
#   python .\scripts\acquisition_run\safe_skill_transfer.py --once
#
# -------------------------------------------------------------------------
# Continuous daemon mode
# -------------------------------------------------------------------------
#
# Continuously monitor the dataset for new .transfer_ready markers and process completed skills as soon as markers appear:
#   python .\scripts\acquisition_run\safe_skill_transfer.py
#
# Continuous daemon mode without deleting SSD data:
#   python .\scripts\acquisition_run\safe_skill_transfer.py --no-delete
#
# -------------------------------------------------------------------------
# Alternative path configuration
# -------------------------------------------------------------------------
#
# Use a different paths configuration:
#   python .\scripts\acquisition_run\safe_skill_transfer.py --paths configs\paths_local.yaml --once --no-delete
#
# The paths YAML must contain a transfer block with at least:#
#   transfer:
#     source_root: ...
#     hdd_root_1: ...
#     hdd_root_2: ...
#     poll_interval_s: 2.0
#
# With USE_HDD_2 = True, hdd_root_2 is mandatory.
# With USE_HDD_2 = False, only source_root and hdd_root_1 are required.
#
# -------------------------------------------------------------------------
# Transfer trigger
# -------------------------------------------------------------------------
#
# The script does not select skills through command-line arguments. It processes only explicit marker files created at:
#   demonstration\<session_id>\.transfer_ready\<skill_id>.ready
#
# The acquisition workflow creates such a marker when the preceding skill is closed by starting a new skill.
#
# =============================================================================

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


# Transfer behavior and hashing configuration.

HASH_ALGORITHM = "sha256"

# Enable or disable the second independent HDD backup target.
# False:
#     transfer and verify HDD 1 only.
# True:
#     transfer and independently verify HDD 1 and HDD 2 before the SSD source becomes eligible for deletion.
# USE_HDD_2 = False
USE_HDD_2 = True

# Use a 32 MiB block size for large sequential frame-data transfers.
COPY_BUFFER_SIZE = (32 * 1024 * 1024)

def now_iso() -> str:
    """Return the current local timestamp in ISO 8601 format."""

    return datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write_json(
    path: Path,
    data: dict[str, Any],
) -> None:
    """
    Write a JSON document atomically.

    The complete document is first written and synchronized to a temporary file. The target path is replaced only after the temporary file has been written successfully.

    :param path: Target JSON path.
    :param data: JSON-serializable dictionary.
    """
    path.parent.mkdir(parents=True,exist_ok=True,)
    temp_path = path.with_name(path.name + ".tmp")

    with temp_path.open("w",encoding="utf-8",) as file:
        json.dump(data,file,indent=2,ensure_ascii=False,)

        file.flush()
        os.fsync(file.fileno())

    os.replace(temp_path,path,)


def load_json(
    path: Path,
) -> dict[str, Any]:
    """
    Load a JSON document.

    :param path: JSON file to read.

    :return dict[str, Any]: Parsed JSON object.
    """
    with path.open("r",encoding="utf-8",) as file:
        return json.load(file)


def sha256_file(
    path: Path,
) -> str:
    """
    Compute the SHA-256 digest of a file using buffered sequential reads.

    :param path:File to hash.

    :return str: Hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(COPY_BUFFER_SIZE)
            if not block:
                break
            digest.update(block)

    return digest.hexdigest()


def _write_block(
    file_obj,
    block: bytes,
) -> int:
    """
    Write one complete transfer block.

    :param file_obj: Open destination file object.
    :param block: Byte block to write.

    :return int: Number of bytes written.
    """
    written = file_obj.write(block)

    if written != len(block):
        raise IOError("Incomplete block write.")

    return int(written)


def _flush_and_sync(
    file_obj,
) -> None:
    """
    Flush Python and operating-system buffers for an open file.

    :param file_obj: Open file object to synchronize.
    """
    file_obj.flush()
    os.fsync(file_obj.fileno())


def load_transfer_config(
    path: Path,
) -> dict[str, Any]:
    """
    Load and validate the transfer configuration.

    HDD 1 is always required. HDD 2 is required only when ``USE_HDD_2`` is enabled. Source and backup targets must resolve to distinct locations.

    :param path: Path to the local paths YAML configuration.

    :return dict[str, Any]: Resolved source and backup roots together with the polling interval.
    """
    with path.open("r",encoding="utf-8",) as file:
        config = yaml.safe_load(file)

    transfer = config.get("transfer")

    if not isinstance(transfer,dict,):
        raise KeyError("Missing 'transfer:' block in paths_local.yaml.")

    # HDD 1 is mandatory. HDD 2 becomes mandatory only when the dual-HDD mode is enabled.
    required = ("source_root","hdd_root_1",)

    for key in required:
        if not transfer.get(key):
            raise KeyError(f"Missing transfer.{key} in paths config.")

    source_root = Path(transfer["source_root"])

    hdd_root_1 = Path(transfer["hdd_root_1"])
    hdd_root_2_value = transfer.get("hdd_root_2")
    hdd_root_2: Path | None = None

    if hdd_root_2_value:
        hdd_root_2 = Path(hdd_root_2_value)

    if USE_HDD_2 and hdd_root_2 is None:
        raise KeyError("USE_HDD_2=True, but transfer.hdd_root_2 is missing.")

    # Reject configurations in which source and backup roots could reference the same physical storage location.
    source_absolute = str(source_root.absolute()).lower()
    hdd_1_absolute = str(hdd_root_1.absolute()).lower()

    if source_absolute == hdd_1_absolute:
        raise ValueError("Source and HDD 1 must be different locations.")

    if USE_HDD_2 and hdd_root_2 is not None:
        hdd_2_absolute = str(hdd_root_2.absolute()).lower()

        if source_absolute == hdd_2_absolute:
            raise ValueError("Source and HDD 2 must be different locations.")
        if hdd_1_absolute == hdd_2_absolute:
            raise ValueError("HDD 1 and HDD 2 must be different locations.")

        # On Windows, require distinct drive letters for the two HDD targets.
        if hdd_root_1.drive and hdd_root_2.drive and hdd_root_1.drive.lower() == hdd_root_2.drive.lower():
            raise ValueError("HDD 1 and HDD 2 use the same drive letter.")

    return {
        "source_root":source_root,
        "hdd_root_1":hdd_root_1,
        "hdd_root_2":hdd_root_2,
        "poll_interval_s":float(transfer.get("poll_interval_s",2.0,)),
    }


def configure_logging(
    source_root: Path,
) -> logging.Logger:
    """
    Configure console and persistent transfer logging.

    The log file is stored below ``.transfer_state`` in the source dataset.

    :param source_root: Source dataset root.

    :return logging.Logger: Configured transfer logger.
    """
    state_dir = ( source_root / ".transfer_state")
    state_dir.mkdir(parents=True,exist_ok=True,)

    logger = logging.getLogger("safe_skill_transfer")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(state_dir / "transfer_daemon.log",encoding="utf-8",)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger


def find_ready_markers(
    source_root: Path,
) -> list[Path]:
    """
    Find all explicit skill-transfer readiness markers.

    :param source_root:Source dataset root.

    :return list[Path]: Sorted ``skill_*.ready`` marker paths.
    """
    demonstration_root = (source_root / "demonstration")

    if not demonstration_root.exists():
        return []

    return sorted(demonstration_root.glob("session-*/.transfer_ready/skill_*.ready"))


def parse_marker(
    marker: Path,
) -> tuple[str, str]:
    """
    Extract session and skill identifiers from a transfer marker path.

    :param marker: ``skill_*.ready`` marker path.

    :return tuple[str, str]: Session identifier and skill identifier.
    """
    session_id = marker.parent.parent.name
    skill_id = marker.stem

    return session_id,skill_id,


def find_skill_directories(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> tuple[
    list[Path],
    list[Path],
]:
    """
    Find heavy dataset directories belonging to one completed skill.

    The search includes valid demonstration data, invalid runs, and derived processing data. These directories become eligible for deletion only after the complete transfer transaction has been verified.

    :param source_root: Source dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.

    :return tuple[list[Path], list[Path]]: All deletable heavy directories and the subset belonging to derived processing data.
    """
    demonstration_session = ( source_root / "demonstration" / session_id)

    deletable_dirs: list[Path] = []

    # Include valid demonstration runs for the completed skill.
    valid_skill_dir = (demonstration_session / skill_id)

    if valid_skill_dir.exists():
        deletable_dirs.append(valid_skill_dir)

    # Include invalid demonstration runs belonging to the same skill.
    invalid_skill_dir = (demonstration_session / "invalid_skills" / skill_id)

    if invalid_skill_dir.exists():
        deletable_dirs.append(invalid_skill_dir)

    # Include all derived-data directories matching the same session and skill.
    derived_root = (source_root / "derived")
    derived_dirs: list[Path] = []

    if derived_root.exists():
        for candidate in derived_root.rglob(skill_id):
            if not candidate.is_dir():
                continue
            if session_id not in candidate.parts:
                continue
            derived_dirs.append(candidate)

    derived_dirs = list(dict.fromkeys(derived_dirs))
    deletable_dirs.extend(derived_dirs)

    return deletable_dirs,derived_dirs,


def find_skill_logging_files(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> list[Path]:
    """
    Find skill-level logging files that must be backed up but retained on SSD.

    :param source_root:Source dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.

    :return list[Path]: Matching skill-level logging files.
    """

    logging_dir = (source_root / "demonstration" / session_id / "in_session_logging" )

    if not logging_dir.exists():
        return []

    return sorted(path for path in logging_dir.glob(f"{skill_id}*") if path.is_file())


def assert_no_prevalidation_data(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> None:
    """
    Abort transfer if unfinished pre-validation data exist for the skill.

    :param source_root: Source dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.
    """

    candidate = (source_root / "demonstration" / session_id / ".pre_validation" / skill_id)

    if candidate.exists() and any(candidate.rglob("*")):
        raise RuntimeError(f"Unfinished .pre_validation data exists for {session_id}/{skill_id}. Transfer aborted.")


def collect_skill_files(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> tuple[
    list[Path],
    list[Path],
]:
    """
    Collect all files required for a complete skill backup.

    Skill-level logging files are included in the backup set but are not included among the directories eligible for source deletion.

    :param source_root: Source dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.

    :return tuple[list[Path], list[Path]]: Files to back up and heavy source directories eligible for deletion after successful verification.
    """
    deletable_dirs, _, = find_skill_directories(source_root,session_id,skill_id,)

    files: list[Path] = []

    for directory in deletable_dirs:
        files.extend(path for path in directory.rglob("*") if path.is_file())

    # Back up skill-level logging files while deliberately retaining the originals on the SSD.
    files.extend(find_skill_logging_files(source_root,session_id,skill_id,))

    files = sorted(set(files))

    return files,deletable_dirs,


def raw_files_for_metadata(
    raw_meta_path: Path,
) -> list[Path]:
    """
    Find raw acquisition files referenced by one run metadata file.
    Included files are all persisted raw chunks and the run's frame-mapping CSV.

    :param raw_meta_path: Path to ``*_raw.meta.json``.

    :return list[Path]: Raw acquisition files belonging to the run.
    """

    run_dir = raw_meta_path.parent

    result: list[Path] = []

    raw_chunks_dir = (run_dir / "raw_chunks")

    if raw_chunks_dir.exists():
        result.extend(sorted(path for path in raw_chunks_dir.rglob("*") if path.is_file()))

    result.extend(sorted(path for path in run_dir.glob("*_frames.csv") if path.is_file()))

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
    Add raw-data integrity information to one raw metadata file.

    SHA-256 digests are reused from the actual transfer stream, so raw frame chunks are not read a second time during metadata enrichment.

    :param source_root: Source dataset root.
    :param raw_meta_path: Raw metadata file to update.
    :param entry_map: Transfer-manifest entries indexed by dataset-relative path.
    """

    metadata = load_json(raw_meta_path)

    integrity_entries = []

    raw_files = raw_files_for_metadata(raw_meta_path)

    for raw_file in raw_files:
        relative_to_dataset = (raw_file.relative_to(source_root).as_posix())

        transfer_entry = entry_map.get(relative_to_dataset)

        if transfer_entry is None:
            raise RuntimeError(f"No transfer hash available for RAW file: {raw_file}")

        integrity_entries.append({
            "path":raw_file.relative_to(raw_meta_path.parent).as_posix(),
            "size_bytes":int(transfer_entry["size_bytes"]),
            "sha256":str(transfer_entry["sha256"]),
            }
        )

    metadata["integrity"] = {
        "algorithm":HASH_ALGORITHM,
        "generated_at":now_iso(),
        "scope":"raw_acquisition_files",
        "files":integrity_entries,
    }

    atomic_write_json(raw_meta_path,metadata,)


def manifest_path(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> Path:
    """Return the local transfer-manifest path for one skill."""

    return source_root / ".transfer_state" / session_id / skill_id / "transfer_manifest.json"


def state_path(
    source_root: Path,
    session_id: str,
    skill_id: str,
) -> Path:
    """Return the local transfer-state path for one skill."""

    return source_root / ".transfer_state" / session_id / skill_id / "state.json"


def save_state(
    source_root: Path,
    session_id: str,
    skill_id: str,
    state: str,
    **extra: Any,
) -> None:
    """
    Persist the current transfer state for one skill.

    :param source_root: Source dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.
    :param state: Current transfer-state identifier.
    :param **extra: Additional state information.
    """

    data = {
        "session_id":session_id,
        "skill_id":skill_id,
        "state":state,
        "updated_at":now_iso(),
        **extra,
    }

    atomic_write_json(state_path(source_root,session_id,skill_id,),data,)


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
    Promote a verified temporary backup file to its final destination path.

    Existing destination files are never silently overwritten. Identical files are retained directly; differing files are preserved under a conflict name.

    :param source: Original source file.
    :param temp_path:Verified ``.partial`` backup file.
    :param destination: Final backup destination.
    :param expected_sha256: Verified source digest.
    :param expected_size: Verified source file size.
    :param logger: Transfer logger.
    """

    if destination.exists():
        existing_identical = False

        if destination.stat().st_size == expected_size:
            existing_hash = sha256_file(destination)
            existing_identical = (existing_hash == expected_sha256)

        if existing_identical:
            logger.info("Existing destination already identical: %s",destination,)
            if temp_path.exists():
                temp_path.unlink()
            return

        conflict_path = (destination.with_name(destination.name+ ".conflict_"+ datetime.now().strftime("%Y%m%d_%H%M%S")))
        logger.warning("Existing destination differs. Preserving it as: %s",conflict_path,)
        destination.replace(conflict_path)
    try:
        shutil.copystat(source,temp_path,)
    except OSError as exc:
        logger.warning("Could not copy file metadata for %s: %s",source,exc,)

    os.replace(temp_path,destination,)


def copy_source_to_one_target_and_hash(
    *,
    source: Path,
    destination: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Copy one SSD source file to HDD 1 and verify it independently.

    The SSD source is read once while its SHA-256 digest is calculated and the same byte stream is written to the HDD. The completed HDD file is then read independently and compared against the source digest.

    The SSD source is never deleted by this function.

    :param source: SSD source file.
    :param destination: HDD 1 destination file.
    :param logger: Transfer logger.

    :return dict[str, Any]: Verified file size, SHA-256 digest, and target-verification flags.
    """
    if not source.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source}")

    destination.parent.mkdir(parents=True,exist_ok=True,)

    temp_path = destination.with_name(destination.name + ".partial")

    # Discard stale temporary files because they have not completed the verification transaction.
    if temp_path.exists():
        temp_path.unlink()

    source_stat_before = (source.stat())
    expected_size = int(source_stat_before.st_size)
    source_digest = hashlib.sha256()
    bytes_written = 0

    logger.info("SINGLE COPY+HASH: %s",source,)
    logger.info("  -> HDD 1: %s",destination,)

    # Read the SSD source exactly once while hashing and writing to HDD 1.
    with (source.open("rb") as src,temp_path.open("wb") as dst,):
        while True:
            block = src.read(COPY_BUFFER_SIZE)
            if not block:
                break

            # Hash exactly the byte stream read from the SSD.
            source_digest.update(block)
            written = dst.write(block)

            if written != len(block):
                raise IOError(f"Incomplete HDD write: {temp_path}")

            bytes_written += written

        dst.flush()
        os.fsync(dst.fileno())

    # Ensure that the SSD source did not change during the copy operation.
    source_stat_after = (source.stat())

    if source_stat_before.st_size != source_stat_after.st_size or source_stat_before.st_mtime_ns != source_stat_after.st_mtime_ns:
        raise RuntimeError(f"SOURCE CHANGED DURING TRANSFER. SSD SOURCE RETAINED: {source}")

    # Verify the number of copied bytes and the persisted target size.
    if bytes_written != expected_size:
        raise RuntimeError("Copied byte count differs from source size.")

    if temp_path.stat().st_size != expected_size:
        raise RuntimeError(f"HDD 1 size mismatch: {temp_path}")

    source_sha256 = (source_digest.hexdigest())

    # Independently read the HDD copy and compare its digest with the source.
    logger.info("HDD 1 SHA-256 read-back verification...")

    hdd_sha256 = sha256_file(temp_path)

    if hdd_sha256 != source_sha256:
        raise RuntimeError(f"HDD 1 SHA-256 mismatch. SSD SOURCE RETAINED. File: {temp_path}")

    # Only a successfully verified temporary file receives its final name.
    _finalize_verified_temp(source=source,
                            temp_path=temp_path,
                            destination=destination,
                            expected_sha256=source_sha256,
                            expected_size=expected_size,
                            logger=logger,
    )

    logger.info("SINGLE HDD VERIFIED: %s",source.name,)

    return {
        "size_bytes":expected_size,
        "sha256":source_sha256,
        "hdd_1_verified":True,
        "hdd_2_verified":False,
    }


def copy_source_to_two_targets_and_hash(
    *,
    source: Path,
    destination_1: Path,
    destination_2: Path,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Copy one SSD source file concurrently to two HDD targets and verify both.

    The SSD source is read exactly once while its SHA-256 digest is calculated. Each block is written concurrently to HDD 1 and HDD 2. Both completed HDD files are then independently read back and SHA-256 verified in parallel.

    The SSD source is never deleted by this function.

    :param source: SSD source file.
    :param destination_1: HDD 1 destination file.
    :param destination_2: HDD 2 destination file.
    :param logger: Transfer logger.

    :return dict[str, Any]: Verified file size, SHA-256 digest, and target-verification flags.
    """

    if not source.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source}")

    destination_1.parent.mkdir(parents=True,exist_ok=True,)
    destination_2.parent.mkdir(parents=True,exist_ok=True,)

    temp_1 = destination_1.with_name(destination_1.name+ ".partial")
    temp_2 = destination_2.with_name(destination_2.name+ ".partial")

    # Discard stale temporary files because they have not completed the verification transaction.
    if temp_1.exists():
        temp_1.unlink()

    if temp_2.exists():
        temp_2.unlink()

    source_stat_before = (source.stat())
    expected_size = int(source_stat_before.st_size)
    source_digest = hashlib.sha256()

    bytes_written_1 = 0
    bytes_written_2 = 0

    logger.info("DUAL COPY+HASH: %s",source,)
    logger.info("  -> HDD 1: %s",destination_1,)
    logger.info("  -> HDD 2: %s",destination_2,)

    # Read the SSD source exactly once while hashing and writing each block concurrently to both HDD targets.
    with (source.open("rb") as src,temp_1.open("wb") as dst_1,temp_2.open("wb") as dst_2,ThreadPoolExecutor(max_workers=2) as executor):
        while True:
            block = src.read(COPY_BUFFER_SIZE)
            if not block:
                break
            source_digest.update(block)

            future_1 = executor.submit(_write_block,dst_1,block,)
            future_2 = executor.submit(_write_block,dst_2,block,)

            bytes_written_1 += (future_1.result())
            bytes_written_2 += (future_2.result())

        sync_1 = executor.submit(_flush_and_sync,dst_1,)
        sync_2 = executor.submit(_flush_and_sync,dst_2,)

        sync_1.result()
        sync_2.result()

    # Ensure that the SSD source did not change during the transfer.
    source_stat_after = (source.stat())

    if source_stat_before.st_size != source_stat_after.st_size or source_stat_before.st_mtime_ns != source_stat_after.st_mtime_ns:
        raise RuntimeError(f"SOURCE CHANGED DURING TRANSFER. SSD SOURCE RETAINED: {source}")

    # Verify copied byte counts and persisted target sizes.
    if bytes_written_1 != expected_size:
        raise RuntimeError("HDD 1 copied byte count does not match source.")
    if bytes_written_2 != expected_size:
        raise RuntimeError("HDD 2 copied byte count does not match source.")

    if temp_1.stat().st_size != expected_size:
        raise RuntimeError(f"HDD 1 size mismatch: {temp_1}")
    if temp_2.stat().st_size != expected_size:
        raise RuntimeError(f"HDD 2 size mismatch: {temp_2}")

    source_sha256 = (source_digest.hexdigest())

    # Independently read both HDD copies and verify their SHA-256 digests in parallel against the source digest.
    logger.info("Parallel HDD SHA-256 read-back verification...")

    with ThreadPoolExecutor(max_workers=2) as executor:
        hash_future_1 = executor.submit(sha256_file,temp_1,)
        hash_future_2 = executor.submit(sha256_file,temp_2,)

        hdd_1_sha256 = (hash_future_1.result())
        hdd_2_sha256 = (hash_future_2.result())

    if hdd_1_sha256 != source_sha256:
        raise RuntimeError(f"HDD 1 SHA-256 mismatch. SSD SOURCE RETAINED. File: {temp_1}")
    if hdd_2_sha256 != source_sha256:
        raise RuntimeError(f"HDD 2 SHA-256 mismatch. SSD SOURCE RETAINED. File: {temp_2}")

    _finalize_verified_temp(source=source,
                            temp_path=temp_1,
                            destination=destination_1,
                            expected_sha256=source_sha256,
                            expected_size=expected_size,
                            logger=logger,
    )

    _finalize_verified_temp(source=source,
                            temp_path=temp_2,
                            destination=destination_2,
                            expected_sha256=source_sha256,
                            expected_size=expected_size,
                            logger=logger,
    )

    logger.info("DUAL HDD VERIFIED: %s",source.name,)

    return {
        "size_bytes":expected_size,
        "sha256":source_sha256,
        "hdd_1_verified":True,
        "hdd_2_verified":True,
    }


def copy_source_to_backup_targets_and_hash(
    *,
    source: Path,
    destination_1: Path,
    destination_2: Path | None,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Dispatch one file transfer according to the configured backup mode.

    ``USE_HDD_2 = True`` selects the dual-HDD transfer. Otherwise only HDD 1 is written and verified.

    :param source: SSD source file.
    :param destination_1: HDD 1 destination file.
    :param destination_2: Optional HDD 2 destination file.
    :param logger: Transfer logger.

    :return dict[str, Any]: Transfer and verification result.
    """
    if USE_HDD_2:
        if destination_2 is None:
            raise RuntimeError("HDD 2 is enabled but no destination_2 was provided.")

        return (copy_source_to_two_targets_and_hash(source=source,
                                                    destination_1=destination_1,
                                                    destination_2=destination_2,
                                                    logger=logger,
            )
        )

    return (copy_source_to_one_target_and_hash(source=source,
                                               destination=destination_1,
                                               logger=logger,
        )
    )


def create_manifest_and_copy_to_backups(
    *,
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path | None,
    session_id: str,
    skill_id: str,
    logger: logging.Logger,
) -> dict[str, Any]:
    """
    Build the transfer manifest while copying one completed skill.

    Raw metadata files are processed last because their integrity blocks are populated using SHA-256 digests obtained during the actual transfer of the corresponding raw chunks and frame CSV files.

    :param source_root: Source dataset root.
    :param hdd_root_1: HDD 1 dataset root.
    :param hdd_root_2: Optional HDD 2 dataset root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.
    :param logger: Transfer logger.

    :return dict[str, Any]: Complete transfer manifest.
    """

    assert_no_prevalidation_data(source_root,session_id,skill_id,)

    files,deletable_dirs, = collect_skill_files(source_root,session_id,skill_id,)

    if not files:
        raise RuntimeError(f"No files found for completed skill {session_id}/{skill_id}.")

    # Raw metadata are copied only after all referenced raw acquisition files have been transferred and their hashes are available.
    raw_meta_files = sorted(path for path in files if path.name.endswith("_raw.meta.json"))
    payload_files = sorted(path for path in files if path not in raw_meta_files)

    entries: list[dict[str, Any]] = []

    logger.info("COPY+HASH %s/%s: %d payload files",session_id,skill_id,len(payload_files),)

    # Transfer and verify all payload files.
    for index, source_path in enumerate(payload_files,start=1,):
        relative_path = (source_path.relative_to(source_root))
        destination_1 = (hdd_root_1 / relative_path)
        destination_2 = None
        if USE_HDD_2 and hdd_root_2 is not None:
            destination_2 = (hdd_root_2 / relative_path)

        logger.info("TRANSFER [%d/%d]: %s",index,len(payload_files),relative_path,)

        result = (copy_source_to_backup_targets_and_hash(source=source_path,
                                                         destination_1=destination_1,
                                                         destination_2=destination_2,
                                                         logger=logger,
            )
        )

        entries.append({
            "relative_path":relative_path.as_posix(),
            "size_bytes":int(result["size_bytes"]),
            "sha256":str(result["sha256"]),
            }
        )

    # Build a path-indexed lookup of hashes obtained from the actual transfer stream.
    entry_map = {entry["relative_path"]: entry for entry in entries}

    # Add raw-file integrity information to raw metadata without rereading the large raw chunks.
    for raw_meta_path in raw_meta_files: update_raw_metadata_from_entries(source_root=source_root,
                                                                          raw_meta_path=raw_meta_path,
                                                                          entry_map=entry_map,
        )

    # Transfer the now-updated raw metadata files.
    for index, source_path in enumerate(raw_meta_files,start=1,):
        relative_path = (source_path.relative_to(source_root))

        destination_1 = (hdd_root_1 / relative_path)
        destination_2 = None

        if USE_HDD_2 and hdd_root_2 is not None:
            destination_2 = (hdd_root_2 / relative_path)

        logger.info("RAW META [%d/%d]: %s",index,len(raw_meta_files),relative_path,)

        result = (copy_source_to_backup_targets_and_hash(source=source_path,
                                                         destination_1=destination_1,
                                                         destination_2=destination_2,
                                                         logger=logger,
            )
        )

        entries.append(
            {
                "relative_path":relative_path.as_posix(),
                "size_bytes":int(result["size_bytes"]),
                "sha256":str(result["sha256"]),
            }
        )

    entries.sort(key=lambda entry: entry["relative_path"])

    manifest = {
        "manifest_version":2,
        "session_id":session_id,
        "skill_id":skill_id,
        "created_at":now_iso(),
        "hash_algorithm":HASH_ALGORITHM,
        "hashing_strategy":("source_hash_during_parallel_dual_copy" if USE_HDD_2 else "source_hash_during_single_hdd_copy"),
        "backup_configuration": {"hdd_1_enabled": True,
                                 "hdd_2_enabled":USE_HDD_2,
        },
        "files":entries,
        "source_deletion_policy": {"delete_only_after_hdd_1_verified":True,
                                   "delete_only_after_hdd_2_verified":USE_HDD_2,
                                   "verify_source_again_before_delete":True,
        },
        "retained_on_source": [path.relative_to(source_root).as_posix() for path in find_skill_logging_files(source_root,session_id,skill_id,)],
        "deletable_directories": [path.relative_to(source_root).as_posix() for path in deletable_dirs],
    }

    path = manifest_path(source_root,session_id,skill_id,)

    atomic_write_json(path,manifest,)

    logger.info("Manifest written: %s",path,)

    return manifest


def copy_dataset_from_manifest_to_backups(
    *,
    manifest: dict[str, Any],
    source_dataset_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path | None,
    logger: logging.Logger,
) -> None:
    """
    Resume or recover a transfer using an existing manifest.

    Existing manifest sizes and SHA-256 digests are treated as authoritative. Every source file is copied again to the enabled backup targets and must still match the stored manifest.

    :param manifest: Existing transfer manifest.
    :param source_dataset_root: Source dataset root.
    :param hdd_root_1: HDD 1 dataset root.
    :param hdd_root_2: Optional HDD 2 dataset root.
    :param logger: Transfer logger.
    """
    entries = manifest["files"]

    for index, entry in enumerate(entries,start=1,):
        relative_path = Path(entry["relative_path"])

        source = (source_dataset_root / relative_path)

        destination_1 = (hdd_root_1 / relative_path)
        destination_2 = None

        if USE_HDD_2 and hdd_root_2 is not None:
            destination_2 = (hdd_root_2 / relative_path)

        if not source.is_file():
            raise FileNotFoundError(f"Source file missing during resume transfer: {source}")

        logger.info("RESUME [%d/%d]: %s",index,len(entries),relative_path,)

        result = (copy_source_to_backup_targets_and_hash(source=source,
                                                         destination_1=destination_1,
                                                         destination_2=destination_2,
                                                         logger=logger,
            )
        )

        if int(result["size_bytes"]) != int(entry["size_bytes"]):
            raise RuntimeError(f"Source size differs from existing manifest. SSD SOURCE RETAINED: {source}")

        if result["sha256"] != entry["sha256"]:
            raise RuntimeError(f"Source SHA-256 differs from existing manifest. SSD SOURCE RETAINED: {source}")


def verify_dataset_against_manifest(
    root: Path,
    manifest: dict[str, Any],
    logger: logging.Logger,
    label: str,
) -> None:
    """
    Independently verify an entire dataset subset against its manifest.

    This function performs a complete SHA-256 read of every listed file. It is used for the critical final SSD verification immediately before source deletion.

    :param root: Dataset root containing the files to verify.
    :param manifest: Transfer manifest.
    :param logger: Transfer logger.
    :param label: Human-readable verification label used in log output.
    """
    entries = manifest["files"]
    logger.info("Full %s verification started.",label,)

    for index, entry in enumerate(entries,start=1,):
        path = (root / entry["relative_path"])

        if not path.is_file():
            raise RuntimeError(f"{label}: missing file: {path}")

        if path.stat().st_size != int(entry["size_bytes"]):
            raise RuntimeError(f"{label}: size mismatch: {path}")

        digest = sha256_file(path)

        if digest != entry["sha256"]:
            raise RuntimeError(f"{label}: SHA-256 mismatch: {path}")

        logger.info("%s verify [%d/%d]: OK",label,index,len(entries),)

    logger.info("%s FULLY VERIFIED.",label,)


def copy_manifest_to_target(
    source_root: Path,
    target_root: Path,
    session_id: str,
    skill_id: str,
) -> str:
    """
    Copy and verify the transfer manifest on one backup target.

    :param source_root:Source dataset root.
    :param target_root: Backup target root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.

    :return str: SHA-256 digest of the verified manifest.
    """
    source = manifest_path(source_root,session_id,skill_id,)

    destination = (target_root / ".transfer_manifests" / session_id / f"{skill_id}.json")
    destination.parent.mkdir(parents=True,exist_ok=True)

    temp_path = destination.with_name(destination.name + ".partial")

    if temp_path.exists():
        temp_path.unlink()

    shutil.copy2(source,temp_path,)
    source_hash = sha256_file(source)
    destination_hash = sha256_file(temp_path)

    if source_hash != destination_hash:
        raise RuntimeError(f"Manifest verification failed: {destination}")

    os.replace(temp_path,destination,)

    return source_hash


def write_target_complete_marker(
    target_root: Path,
    session_id: str,
    skill_id: str,
    manifest_sha256: str,
) -> None:
    """
    Write a verified-transfer completion marker on one backup target.

    :param target_root: Backup target root.
    :param session_id: Session identifier.
    :param skill_id: Skill identifier.
    :param manifest_sha256: Verified SHA-256 digest of the copied manifest.
    """

    marker = (target_root / ".transfer_complete" / session_id / f"{skill_id}.json" )

    atomic_write_json(marker,{"session_id":session_id,
                              "skill_id":skill_id,
                              "verified_at":now_iso(),
                              "manifest_sha256":manifest_sha256,
        },
    )


def sync_session_counter_snapshot(
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path | None,
    session_id: str,
    logger: logging.Logger,
) -> None:
    """
    Back up the current session run-counter snapshot.

    The original ``.run_counter.json`` always remains on the SSD. Because it may still change during an active acquisition session, up to three stable snapshot attempts are performed.

    :param source_root: Source dataset root.
    :param hdd_root_1: HDD 1 dataset root.
    :param hdd_root_2: Optional HDD 2 dataset root.
    :param session_id: Session identifier.
    :param logger: Transfer logger.
    """

    source = (source_root / "demonstration" / session_id / ".run_counter.json" )

    if not source.exists():
        return

    relative_path = (source.relative_to(source_root))

    destination_1 = (hdd_root_1 / relative_path)
    destination_2 = None

    if USE_HDD_2 and hdd_root_2 is not None:
        destination_2 = (hdd_root_2 / relative_path)

    for attempt in range(1,4,):
        try:
            logger.info("Backing up run counter (attempt %d/3).",attempt,)

            copy_source_to_backup_targets_and_hash(source=source,
                                                   destination_1=destination_1,
                                                   destination_2=destination_2,
                                                   logger=logger,
            )

            return

        except Exception as exc:
            logger.warning("Could not create stable run-counter snapshot: %s",exc,)

            time.sleep(0.1)

    # Failure to create a stable counter snapshot never makes the original counter eligible for deletion.
    logger.warning("Run-counter snapshot skipped after three failed attempts. Original SSD counter remains untouched.")


def delete_verified_source_data(
    source_root: Path,
    manifest: dict[str, Any],
    logger: logging.Logger,
) -> None:
    """
    Delete only source directories explicitly declared deletable in the manifest.

    Skill-level logging files are not part of the deletable directory list and therefore remain on the SSD.

    :param source_root: Source dataset root.
    :param manifest: Fully verified transfer manifest.
    :param logger: Transfer logger.
    """

    directories = [source_root / path for path in manifest.get("deletable_directories",[])]
    directories.sort(key=lambda path:len(path.parts),reverse=True,)

    for directory in directories:
        if not directory.exists():
            continue

        logger.info("Deleting VERIFIED source directory: %s",directory,)

        shutil.rmtree(directory)


def process_skill(
    *,
    source_root: Path,
    hdd_root_1: Path,
    hdd_root_2: Path | None,
    marker: Path,
    logger: logging.Logger,
    no_delete: bool,
) -> None:
    """
    Execute the complete transactional transfer for one completed skill.

    The transaction covers backup copying, independent target verification, manifest creation, final SSD verification, optional source deletion, completion-marker generation, and persistent state tracking.

    :param source_root: Source dataset root.
    :param hdd_root_1: HDD 1 dataset root.
    :param hdd_root_2: Optional HDD 2 dataset root.
    :param marker: Transfer-readiness marker for the completed skill.
    :param logger: Transfer logger.
    :param no_delete: If ``True``, perform all copying and verification but retain heavy source data on the SSD.
    """
    session_id,skill_id, = parse_marker(marker)

    logger.info("=" * 72)
    logger.info("Processing completed skill: %s / %s",session_id,skill_id,)
    logger.info("=" * 72)

    state_file = state_path(source_root,session_id,skill_id,)

    if state_file.exists():
        existing_state = load_json(state_file)

        if existing_state.get("state") == "COMPLETE":
            logger.info("Skill already completed. Skipping.")
            return

    # Transfer the completed skill to every enabled backup target.
    m_path = manifest_path(source_root,session_id,skill_id,)

    save_state(source_root,session_id,skill_id,("COPYING_TWO_HDDS" if USE_HDD_2 else "COPYING_HDD_1"),)

    transfer_start = (time.perf_counter())

    # Resume from an existing manifest when a prior transaction was interrupted.
    if m_path.exists():
        manifest = load_json(m_path)

        logger.info("Existing manifest loaded. Running recovery/resume transfer.")

        copy_dataset_from_manifest_to_backups(manifest=manifest,
                                              source_dataset_root=source_root,
                                              hdd_root_1=hdd_root_1,
                                              hdd_root_2=hdd_root_2,
                                              logger=logger,
        )

    # Otherwise build the manifest directly from the fresh transfer.
    else:
        manifest = (create_manifest_and_copy_to_backups(source_root=source_root,
                                                        hdd_root_1=hdd_root_1,
                                                        hdd_root_2=hdd_root_2,
                                                        session_id=session_id,
                                                        skill_id=skill_id,
                                                        logger=logger,
            )
        )

    transfer_elapsed_s = (time.perf_counter() - transfer_start)

    total_bytes = sum(int(entry["size_bytes"]) for entry in manifest["files"])
    total_gb = (total_bytes / 1_000_000_000.0)

    if USE_HDD_2:
        logger.info("TWO-HDD COPY+VERIFY COMPLETE: %.2f GB in %.1f s (%.2f min)",total_gb,transfer_elapsed_s,transfer_elapsed_s / 60.0,)
    else:
        logger.info("HDD 1 COPY+VERIFY COMPLETE: %.2f GB in %.1f s (%.2f min)",total_gb,transfer_elapsed_s,transfer_elapsed_s / 60.0,)

    # Copy, verify, and register the transfer manifest on HDD 1.
    hdd_1_manifest_hash = (copy_manifest_to_target(source_root,hdd_root_1,session_id,skill_id,))

    write_target_complete_marker(hdd_root_1,session_id,skill_id,hdd_1_manifest_hash,)

    # Repeat manifest verification and completion marking for HDD 2 when dual-HDD mode is enabled.
    if USE_HDD_2:
        if hdd_root_2 is None:
            raise RuntimeError("HDD 2 unexpectedly unavailable.")

        hdd_2_manifest_hash = (copy_manifest_to_target(source_root,hdd_root_2,session_id,skill_id,))
        write_target_complete_marker(hdd_root_2,session_id,skill_id,hdd_2_manifest_hash,)
        save_state(source_root,session_id,skill_id,"BOTH_HDDS_VERIFIED",)

    else:
        save_state(source_root,session_id,skill_id,"HDD_1_VERIFIED_HDD_2_DISABLED",)

    # Perform the critical final independent SSD verification. Any mismatch raises before the deletion stage and therefore leaves the source intact.
    final_source_start = (time.perf_counter())
    verify_dataset_against_manifest(source_root,manifest,logger,"SOURCE_FINAL",)
    final_source_elapsed = (time.perf_counter() - final_source_start)

    logger.info("FINAL SSD VERIFY COMPLETE: %.1f s (%.2f min)",final_source_elapsed,final_source_elapsed / 60.0,)

    if USE_HDD_2:
        verified_state = "BOTH_HDDS_AND_SOURCE_VERIFIED"
    else:
        verified_state = "HDD_1_AND_SOURCE_VERIFIED"

    save_state(source_root,session_id,skill_id,verified_state,)

    # Rehearsal mode stops after successful verification and deliberately retains all SSD source data.
    if no_delete:
        if USE_HDD_2:
            logger.warning("NO-DELETE mode active. Both HDD backups verified. SSD source retained.")
        else:
            logger.warning("NO-DELETE mode active. HDD 1 backup verified. SSD source retained.")

        save_state(source_root,session_id,skill_id,("BOTH_HDDS_VERIFIED_SOURCE_RETAINED" if USE_HDD_2 else "HDD_1_VERIFIED_SOURCE_RETAINED"),)

        return

    # Back up a current session-counter snapshot before deleting heavy source data. The original counter itself always remains on the SSD.
    sync_session_counter_snapshot(source_root=source_root,
                                  hdd_root_1=hdd_root_1,
                                  hdd_root_2=hdd_root_2,
                                  session_id=session_id,
                                  logger=logger,
    )

    # Delete only explicitly listed heavy source directories. Reaching this point requires successful verification of all enabled HDD targets and the final independent SSD verification.
    delete_verified_source_data(source_root,manifest,logger,)

    # Record successful completion locally on the source dataset.
    local_complete_marker = (source_root / "demonstration" / session_id / ".transfer_complete" / f"{skill_id}.json" )

    atomic_write_json(local_complete_marker,{
        "session_id":session_id,
        "skill_id":skill_id,
        "completed_at":now_iso(),
        "hdd_1_verified":True,
        "hdd_2_enabled":USE_HDD_2,
        "hdd_2_verified":USE_HDD_2,
        "source_final_verified":True,
        "source_heavy_data_deleted":True,
        },
    )

    # Consume the readiness marker only after the complete transaction, including verified source deletion, has succeeded.
    if marker.exists():
        marker.unlink()

    save_state(source_root,session_id,skill_id,"COMPLETE")

    logger.info("=" * 72)

    if USE_HDD_2:
        logger.info("SAFE DUAL-HDD TRANSFER COMPLETE: %s / %s",session_id,skill_id,)
    else:
        logger.info("SAFE SINGLE-HDD TRANSFER COMPLETE: %s / %s",session_id,skill_id,)

    logger.info("=" * 72)


def run_daemon(
    config: dict[str, Any],
    *,
    once: bool,
    no_delete: bool,
) -> None:
    """
    Run the transfer-marker processing loop.

    The daemon validates all configured storage roots, discovers readiness markers, and executes one complete transfer transaction per marker.

    :param config: Validated transfer configuration.
    :param once: If ``True``, process the markers currently available and exit.
    :param no_delete: If ``True``, retain source data after successful backup verification.
    """

    source_root = config["source_root"]
    hdd_root_1 = config["hdd_root_1"]
    hdd_root_2 = config["hdd_root_2"]
    poll_interval_s = config["poll_interval_s"]

    # Verify that the source dataset exists.
    if not source_root.exists():
        raise FileNotFoundError(f"Source dataset does not exist: {source_root}")

    # HDD 1 is mandatory in every transfer mode.
    if hdd_root_1.drive and not Path(hdd_root_1.drive + "\\").exists():
        raise FileNotFoundError(f"HDD 1 is not mounted: {hdd_root_1.drive}")

    hdd_root_1.mkdir(parents=True,exist_ok=True,)

    # Validate and initialize HDD 2 only when dual-HDD mode is enabled.
    if USE_HDD_2:
        if hdd_root_2 is None:
            raise RuntimeError("USE_HDD_2=True, but HDD 2 path is unavailable.")

        if hdd_root_2.drive and not Path(hdd_root_2.drive + "\\").exists():
            raise FileNotFoundError(f"HDD 2 is not mounted: {hdd_root_2.drive}")

        hdd_root_2.mkdir(parents=True,exist_ok=True,)

    # Initialize persistent and console logging.
    logger = configure_logging(source_root)
    logger.info("Safe transfer daemon started.")
    logger.info("SOURCE: %s",source_root,)
    logger.info("HDD 1 : %s",hdd_root_1,)

    if USE_HDD_2:
        logger.info("HDD 2 : %s",hdd_root_2,)
    else:
        logger.warning("HDD 2 : DISABLED")
    if no_delete:
        logger.warning("Running in NO-DELETE rehearsal mode.")

    # Poll for completed-skill markers until explicitly stopped or until the single-pass mode has finished.
    while True:
        markers = find_ready_markers(source_root)
        if not markers:
            if once:
                logger.info("No ready skills found.")

                return
            time.sleep(poll_interval_s)
            continue

        for marker in markers:
            try:
                process_skill(source_root=source_root,
                              hdd_root_1=hdd_root_1,
                              hdd_root_2=hdd_root_2,
                              marker=marker,
                              logger=logger,
                              no_delete=no_delete,
                )

            except KeyboardInterrupt:
                raise
            except Exception:

                # Any exception before verified source deletion leaves the heavy SSD source data retained.
                logger.exception("TRANSFER FAILED. SSD SOURCE HAS BEEN RETAINED.")

        if once:
            return

        time.sleep(poll_interval_s)


def main() -> int:
    """Run the safe completed-skill transfer service."""

    parser = argparse.ArgumentParser(description="Safely transfer completed foosball skills from SSD to one or two HDDs.")

    parser.add_argument("--paths",type=Path,default=Path("configs/paths_local.yaml"),)
    parser.add_argument("--once", action="store_true", help="Process currently available markers once and exit.", )
    parser.add_argument("--no-delete", action="store_true", help="Copy and SHA-256 verify enabled backup targets, but never delete SSD skill data.", )

    args = parser.parse_args()

    config = load_transfer_config(args.paths)

    run_daemon(config,once=args.once,no_delete=args.no_delete,)

    return 0


if __name__ == "__main__":

    raise SystemExit(
        main()
    )
