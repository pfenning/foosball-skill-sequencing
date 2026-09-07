"""
Generic helper functions for processing-level metadata.

Shared functionality:
- JSON template loading / atomic writing
- hierarchy ID handling
- dataset-relative paths
- Git commit lookup
- SHA-256 integrity blocks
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
    """Extract the numerical session index."""

    prefix = session_id.split(
        "_",
        maxsplit=1,
    )[0]

    try:
        return int(
            prefix.removeprefix(
                "session-"
            )
        )

    except ValueError as exc:
        raise ValueError(
            f"Invalid session ID: {session_id}"
        ) from exc


def parse_skill_index(
    skill_id: str,
) -> int:
    """Extract the numerical skill index."""

    try:
        return int(
            skill_id.removeprefix(
                "skill_"
            )
        )

    except ValueError as exc:
        raise ValueError(
            f"Invalid skill ID: {skill_id}"
        ) from exc


def build_hierarchy_id(
    *,
    dataset_index: int,
    session_index: int,
    skill_index: int,
    run_index: int,
    processing_level: str,
) -> str:
    """Build dataset_session_skill_run_processing-level hierarchy ID."""

    try:
        level_index = PROCESSING_LEVEL_IDS[
            processing_level
        ]

    except KeyError as exc:
        raise ValueError(
            "Unknown processing level: "
            f"{processing_level}"
        ) from exc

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
    Keep dataset/session/skill/run indices from the preceding
    metadata file and replace only the processing-level index.
    """

    parts = str(
        source_hierarchy_id
    ).split("_")

    if len(parts) != 5:
        raise ValueError(
            f"Invalid hierarchy_id: {source_hierarchy_id}"
        )

    try:
        level_index = PROCESSING_LEVEL_IDS[
            processing_level
        ]

    except KeyError as exc:
        raise ValueError(
            "Unknown processing level: "
            f"{processing_level}"
        ) from exc

    parts[-1] = f"{level_index:02d}"

    return "_".join(
        parts
    )


def load_json_template(
    path: Path,
) -> dict[str, Any]:
    """Load a JSON metadata template."""

    path = Path(
        path
    )

    if not path.is_file():
        raise FileNotFoundError(
            f"Metadata template not found: {path}"
        )

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            "Metadata template must contain "
            f"a JSON object: {path}"
        )

    return data


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """Write JSON through a temporary file."""

    path = Path(
        path
    )

    if not path.parent.is_dir():
        raise FileNotFoundError(
            "Metadata target directory "
            f"does not exist: {path.parent}"
        )

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as temp_file:

            temp_path = Path(
                temp_file.name
            )

            json.dump(
                payload,
                temp_file,
                indent=2,
                ensure_ascii=False,
            )

            temp_file.write(
                "\n"
            )

            temp_file.flush()

        temp_path.replace(
            path
        )

    except Exception:

        if temp_path is not None:
            temp_path.unlink(
                missing_ok=True
            )

        raise


def to_mapping(
    value: Any,
) -> dict[str, Any]:
    """Convert a dataclass or dictionary to a plain dictionary."""

    if is_dataclass(
        value
    ):
        return asdict(
            value
        )

    if isinstance(
        value,
        dict,
    ):
        return dict(
            value
        )

    raise TypeError(
        "Expected dataclass or dict, "
        f"got {type(value).__name__}."
    )


def relative_posix(
    path: Path,
    root: Path,
) -> str:
    """Return a root-relative path using forward slashes."""

    return (
        Path(path)
        .resolve()
        .relative_to(
            Path(root).resolve()
        )
        .as_posix()
    )


def get_git_commit(
    repo_root: Path,
) -> str | None:
    """Return the current Git commit hash."""

    try:
        result = subprocess.run(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=Path(
                repo_root
            ),
            check=True,
            capture_output=True,
            text=True,
        )

    except (
        OSError,
        subprocess.CalledProcessError,
    ):
        return None

    commit = result.stdout.strip()

    return commit or None


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate SHA-256 without loading the complete file
    into memory.
    """

    digest = hashlib.sha256()

    with Path(path).open(
        "rb"
    ) as file:

        while True:

            block = file.read(
                chunk_size
            )

            if not block:
                break

            digest.update(
                block
            )

    return digest.hexdigest()


def build_integrity_block(
    *,
    files: Iterable[Path],
    base_dir: Path,
    scope: str,
) -> dict[str, Any]:
    """
    Build the same SHA-256 structure used by the RAW metadata.

    The metadata file itself is intentionally not included because
    it contains this integrity block.
    """

    base_dir = Path(
        base_dir
    ).resolve()

    entries = []

    unique_files = {
        Path(path).resolve()
        for path in files
    }

    for path in sorted(
        unique_files,
        key=lambda item:
            item.as_posix(),
    ):

        if not path.is_file():
            raise FileNotFoundError(
                f"Integrity input file not found: {path}"
            )

        entries.append(
            {
                "path":
                    path.relative_to(
                        base_dir
                    ).as_posix(),

                "size_bytes":
                    int(
                        path.stat().st_size
                    ),

                "sha256":
                    sha256_file(
                        path
                    ),
            }
        )

    return {
        "algorithm":
            "sha256",

        "generated_at":
            datetime.now(
                tz=ZoneInfo(
                    "Europe/Berlin"
                )
            ).isoformat(
                timespec="seconds"
            ),

        "scope":
            str(
                scope
            ),

        "files":
            entries,
    }

# """
# Generic helper functions for processing-level metadata.
#
# This module contains only functionality shared by several metadata writers:
# - JSON template loading
# - atomic JSON writing
# - hierarchy ID generation
# - dataset-relative paths
# - Git commit lookup
# """
#
# from dataclasses import asdict, is_dataclass
# import json
# from pathlib import Path
# import subprocess
# import tempfile
# from typing import Any
#
#
# # =============================================================================
# # Dataset hierarchy
# # =============================================================================
#
# PROCESSING_LEVEL_IDS = {
#     "raw": 1,
#     "trajectory": 2,
#     "filtered": 3,
#     "trimmed": 4,
#     "dmp": 5,
# }
#
#
# def parse_session_index(
#     session_id: str,
# ) -> int:
#     """
#     Extract the numerical session index.
#
#     Example
#     -------
#     session-03_2026-08-17 -> 3
#     """
#     prefix = session_id.split(
#         "_",
#         maxsplit=1,
#     )[0]
#
#     try:
#         return int(
#             prefix.removeprefix(
#                 "session-"
#             )
#         )
#
#     except ValueError as exc:
#         raise ValueError(
#             f"Invalid session ID: {session_id}"
#         ) from exc
#
#
# def parse_skill_index(
#     skill_id: str,
# ) -> int:
#     """
#     Extract the numerical skill index.
#
#     Example
#     -------
#     skill_004 -> 4
#     """
#     try:
#         return int(
#             skill_id.removeprefix(
#                 "skill_"
#             )
#         )
#
#     except ValueError as exc:
#         raise ValueError(
#             f"Invalid skill ID: {skill_id}"
#         ) from exc
#
#
# def build_hierarchy_id(
#     *,
#     dataset_index: int,
#     session_index: int,
#     skill_index: int,
#     run_index: int,
#     processing_level: str,
# ) -> str:
#     """
#     Build the numerical dataset hierarchy ID.
#
#     Format
#     ------
#     dataset_session_skill_run_processing-level
#
#     Example
#     -------
#     01_03_004_002_01
#     """
#     try:
#         processing_level_index = (
#             PROCESSING_LEVEL_IDS[
#                 processing_level
#             ]
#         )
#
#     except KeyError as exc:
#         raise ValueError(
#             "Unknown processing level: "
#             f"{processing_level}"
#         ) from exc
#
#     return (
#         f"{dataset_index:02d}_"
#         f"{session_index:02d}_"
#         f"{skill_index:03d}_"
#         f"{run_index:03d}_"
#         f"{processing_level_index:02d}"
#     )
#
#
# # =============================================================================
# # JSON handling
# # =============================================================================
#
# def load_json_template(
#     path: Path,
# ) -> dict[str, Any]:
#     """Load a JSON metadata template."""
#     path = Path(path)
#
#     if not path.is_file():
#         raise FileNotFoundError(
#             f"Metadata template not found: {path}"
#         )
#
#     data = json.loads(
#         path.read_text(
#             encoding="utf-8"
#         )
#     )
#
#     if not isinstance(data, dict):
#         raise ValueError(
#             "Metadata template must contain "
#             f"a JSON object: {path}"
#         )
#
#     return data
#
#
# def atomic_write_json(
#     path: Path,
#     payload: dict[str, Any],
# ) -> None:
#     """
#     Write JSON through a temporary file.
#
#     The target file is replaced only after the complete JSON
#     document has been written.
#     """
#     path = Path(path)
#
#     if not path.parent.is_dir():
#         raise FileNotFoundError(
#             "Metadata target directory "
#             f"does not exist: {path.parent}"
#         )
#
#     temp_path = None
#
#     try:
#         with tempfile.NamedTemporaryFile(
#             mode="w",
#             encoding="utf-8",
#             dir=path.parent,
#             delete=False,
#         ) as temp_file:
#
#             temp_path = Path(
#                 temp_file.name
#             )
#
#             json.dump(
#                 payload,
#                 temp_file,
#                 indent=2,
#                 ensure_ascii=False,
#             )
#
#             temp_file.write("\n")
#             temp_file.flush()
#
#         temp_path.replace(
#             path
#         )
#
#     except Exception:
#         if temp_path is not None:
#             temp_path.unlink(
#                 missing_ok=True
#             )
#
#         raise
#
#
# # =============================================================================
# # Conversion / paths
# # =============================================================================
#
# def to_mapping(
#     value: Any,
# ) -> dict[str, Any]:
#     """Convert a dataclass or dictionary to a plain dictionary."""
#
#     if is_dataclass(value):
#         return asdict(value)
#
#     if isinstance(value, dict):
#         return dict(value)
#
#     raise TypeError(
#         "Expected dataclass or dict, "
#         f"got {type(value).__name__}."
#     )
#
#
# def relative_posix(
#     path: Path,
#     root: Path,
# ) -> str:
#     """
#     Return a dataset-relative path using forward slashes.
#
#     This keeps stored paths platform-independent.
#     """
#     return (
#         Path(path)
#         .resolve()
#         .relative_to(
#             Path(root).resolve()
#         )
#         .as_posix()
#     )
#
#
# # =============================================================================
# # Software provenance
# # =============================================================================
#
# def get_git_commit(
#     repo_root: Path,
# ) -> str | None:
#     """
#     Return the current Git commit hash.
#
#     Returns None if the repository state cannot be resolved.
#     """
#     try:
#         result = subprocess.run(
#             [
#                 "git",
#                 "rev-parse",
#                 "HEAD",
#             ],
#             cwd=Path(repo_root),
#             check=True,
#             capture_output=True,
#             text=True,
#         )
#
#     except (
#         OSError,
#         subprocess.CalledProcessError,
#     ):
#         return None
#
#     commit = result.stdout.strip()
#
#     return commit or None