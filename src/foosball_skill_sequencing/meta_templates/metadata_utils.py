"""
Generic helper functions for processing-level metadata.

The module provides shared functionality for:
- JSON template loading and atomic writing,
- hierarchy ID handling,
- dataset-relative path generation,
- Git commit lookup,
- SHA-256 integrity metadata.
"""

from dataclasses import asdict, is_dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Iterable
from zoneinfo import ZoneInfo


PROCESSING_LEVEL_IDS = {
    "raw": 1,
    "trajectory": 2,
    "filtered": 3,
    "segmented": 4,
    "representation": 5,
}


def parse_session_index(
    session_id: str,
) -> int:
    """
    Extract the numerical index from a session identifier.

    :param session_id: identifier following the ``session-XX_...`` naming scheme.

    :return int: Numerical session index.
    """

    prefix = session_id.split("_",maxsplit=1,)[0]

    try:
        return int(prefix.removeprefix("session-"))

    except ValueError as exc:
        raise ValueError(f"Invalid session ID: {session_id}") from exc


def parse_skill_index(
    skill_id: str,
) -> int:
    """
    Extract the numerical index from a skill identifier.

    :param skill_id: Skill identifier following the ``skill_XXX`` naming scheme.

    :return int: Numerical skill index.
    """

    try:
        return int(skill_id.removeprefix("skill_"))

    except ValueError as exc:
        raise ValueError(f"Invalid skill ID: {skill_id}") from exc


def build_hierarchy_id(
    *,
    dataset_index: int,
    session_index: int,
    skill_index: int,
    run_index: int,
    processing_level: str,
) -> str:
    """
    Build the numerical dataset hierarchy identifier.

    The identifier encodes dataset, session, skill, run, and processing-level
    indices in the form ``DD_SS_SSS_RRR_PP``.

    :param dataset_index: Dataset index.
    :param session_index: Session index.
    :param skill_index: Skill index.
    :param run_index: Run index.
    :param processing_level: Processing-level name.

    :return str: Formatted hierarchy identifier.
    """

    try:
        level_index = PROCESSING_LEVEL_IDS[processing_level]

    except KeyError as exc:
        raise ValueError(f"Unknown processing level: {processing_level}") from exc

    return (
        f"{dataset_index:02d}_"
        f"{session_index:02d}_"
        f"{skill_index:03d}_"
        f"{run_index:03d}_"
        f"{level_index:02d}"
    )


def derive_hierarchy_id(
    source_hierarchy_id: str,
    processing_level: str,
) -> str:
    """
    Derive a hierarchy identifier for another processing level.

    Dataset, session, skill, and run indices are preserved from the source hierarchy identifier. Only the processing-level index is replaced.

    :param source_hierarchy_id: Existing hierarchy identifier from the preceding processing level.

    processing_level: Target processing-level name.

    :return str: Derived hierarchy identifier.
    """

    parts = str(source_hierarchy_id).split("_")

    if len(parts) != 5:
        raise ValueError(f"Invalid hierarchy_id: {source_hierarchy_id}")

    try:
        level_index = PROCESSING_LEVEL_IDS[processing_level]

    except KeyError as exc:
        raise ValueError(f"Unknown processing level: {processing_level}") from exc

    parts[-1] = f"{level_index:02d}"

    return "_".join(parts)


def load_json_template(
    path: Path,
) -> dict[str, Any]:
    """
    Load and validate a JSON metadata template.

    :param path: Path to the metadata template.

    :return dict[str, Any]: Parsed JSON object.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Metadata template not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data,dict):
        raise ValueError(f"Metadata template must contain a JSON object: {path}")

    return data


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """
    Write a JSON document atomically through a temporary file.

    The target file is replaced only after the complete JSON document has been written successfully.

    :param path: Target JSON path.
    :param payload: JSON-serializable dictionary to write.
    """

    path = Path(path)

    if not path.parent.is_dir():
        raise FileNotFoundError(f"Metadata target directory does not exist: {path.parent}")

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,delete=False,) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload,temp_file,indent=2,ensure_ascii=False)
            temp_file.write("\n")
            temp_file.flush()

        temp_path.replace(path)

    except Exception:
        if temp_path is not None:temp_path.unlink(missing_ok=True)
        raise


def to_mapping(
    value: Any,
) -> dict[str, Any]:
    """
    Convert a dataclass or dictionary to a plain dictionary.

    :param value: Dataclass instance or dictionary.

    :return dict[str, Any]: Plain dictionary representation.
    """

    if is_dataclass(value):
        return asdict(value)

    if isinstance(value,dict):
        return dict(value)

    raise TypeError(f"Expected dataclass or dict, got {type(value).__name__}.")


def relative_posix(
    path: Path,
    root: Path,
) -> str:
    """
    Return a root-relative path using POSIX separators.

    :param path: Path to convert.
    :param root: Root directory relative to which the path is stored.

    :return str: Root-relative path using forward slashes.
    """

    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def get_git_commit(
    repo_root: Path,
) -> str | None:
    """
    Return the current Git commit hash of the repository.

    :param repo_root: Repository root directory.

    :return str | None: Current commit hash, or ``None`` if it cannot be resolved.
    """

    try:
        result = subprocess.run(["git","rev-parse","HEAD",],cwd=Path(repo_root),check=True,capture_output=True,text=True)

    except (OSError,subprocess.CalledProcessError):
        return None

    commit = result.stdout.strip()

    return commit or None


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Compute the SHA-256 digest of a file without loading it entirely into memory.

    :param path: File to hash.
    :param chunk_size: Number of bytes read per iteration.

    :return str: Hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        while True:
            block = file.read(chunk_size)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def build_integrity_block(
    *,
    files: Iterable[Path],
    base_dir: Path,
    scope: str,
) -> dict[str, Any]:
    """
    Build a SHA-256 integrity block for a collection of processing files.

    Each unique file is represented by its path relative to ``base_dir``, file size, and SHA-256 digest. The metadata file containing this integrity block is intentionally excluded to avoid self-referential hashing.

    :param files: Files to include in the integrity block.
    :param base_dir: Base directory used to generate relative file paths.
    :param scope: Identifier describing the integrity scope.

    :return dict[str, Any]: Integrity metadata containing algorithm, generation timestamp, scope, and per-file checksums.
    """
    base_dir = Path(base_dir).resolve()

    entries = []

    unique_files = {Path(path).resolve()for path in files}

    for path in sorted(unique_files,key=lambda item:item.as_posix()):

        if not path.is_file():
            raise FileNotFoundError(f"Integrity input file not found: {path}")

        entries.append({
            "path": path.relative_to(base_dir).as_posix(),
            "size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            }
        )

    return {
        "algorithm": "sha256",
        "generated_at": datetime.now( tz=ZoneInfo("Europe/Berlin")).isoformat(timespec="seconds"),
        "scope":str(scope),
        "files":entries,
    }
