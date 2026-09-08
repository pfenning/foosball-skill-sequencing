"""
Utilities for handling repository and dataset paths.

This module defines path-related configuration models and provides helper
functions for locating repository directories and loading the machine-specific
dataset root.
"""

import yaml
from pathlib import Path
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field, AliasChoices


class LocalDataPath(BaseModel):
    """Configuration of the local dataset root."""

    model_config = ConfigDict(extra="forbid")
    data_root: Path

class ArtifactsSubfolders(BaseModel):
    """Configuration of subfolders within the artifacts directory."""

    model_config = ConfigDict(extra="forbid")
    calibration_path: str


class SubfolderDef(BaseModel):
    """Definition of a subfolder relative to the repository or data root."""

    model_config = ConfigDict(extra="forbid")
    path_from_root: str = Field(validation_alias=AliasChoices("path_from_root", "path_from_data_root"))


class ArtifactsDef(SubfolderDef):
    """Configuration of the artifacts directory and its subfolders."""

    model_config = ConfigDict(extra="forbid")
    subfolders: ArtifactsSubfolders


class Subfolders(BaseModel):
    """Collection of the main configured repository and dataset subfolders."""

    model_config = ConfigDict(extra="forbid")
    artifacts: ArtifactsDef
    derived: SubfolderDef
    processed: SubfolderDef
    raw: SubfolderDef



def find_repo_root(start: Optional[Path] = None) -> Path:
    """Find the repository root by searching upwards for the ``configs`` directory.

    Args:
        start: Optional directory from which to start the search. If omitted,
            the current working directory is used.

    Returns:
        Path to the detected repository root.

    Raises:
        FileNotFoundError: If no repository root is found within twelve
            parent-directory levels.
    """
    p = (start or Path.cwd()).resolve()
    for _ in range(12):
        if (p / "configs").is_dir():
            return p
        p = p.parent
    raise FileNotFoundError("Could not find repo root (missing 'configs/' directory).")



def project_root() -> Path:
    """Return the repository root based on the location of this module."""
    return Path(__file__).resolve().parents[3]


def configs_dir() -> Path:
    """Return the repository's configuration directory."""
    return project_root() / "configs"


def artifacts_dir() -> Path:
    """Return the repository's artifacts directory."""
    return project_root() / "artifacts"


def ensure_dir(p: Path) -> None:
    """Create the given directory, including missing parent directories."""
    p.mkdir(parents=True, exist_ok=True)


def calibration_artifacts_dir() -> Path:
    """Return the directory containing calibration artifacts."""
    # Calibration results are stored centrally below artifacts/calibrations/.
    return artifacts_dir() / "calibrations"


def registry_dir() -> Path:
    """Return the directory containing artifact registry files."""
    return artifacts_dir() / "registry"


def active_calibration_pointer_path() -> Path:
    """Return the path to the file identifying the currently active calibration."""
    return registry_dir() / "active_calibration_pointer.json"


def load_paths_local() -> dict:
    """Load the machine-specific path configuration from ``paths_local.yaml``."""
    p = configs_dir() / "paths_local.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


class PathsLocalConfig(BaseModel):
    """Validated configuration containing the machine-specific dataset root."""

    model_config = ConfigDict(extra="forbid")
    data_root: Path = Field(...)

    @staticmethod
    def load(config_path: Path) -> "PathsLocalConfig":
        """Load the dataset root from a local YAML configuration.

        Several structures are supported because the layout of
        ``paths_local.yaml`` changed during development.

        Args:
            config_path: Path to the local YAML configuration file.

        Returns:
            Validated path configuration containing ``data_root``.

        Raises:
            KeyError: If none of the supported ``data_root`` entries exists.
        """
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        # Current format: data_root is defined directly at the top level.
        if isinstance(payload, dict) and "data_root" in payload:
            return PathsLocalConfig(data_root=Path(payload["data_root"]))

        # Earlier format: data_root is nested below local_data_path.
        if isinstance(payload, dict) and "local_data_path" in payload:
            ldp = payload["local_data_path"]
            if isinstance(ldp, dict) and "data_root" in ldp:
                return PathsLocalConfig(data_root=Path(ldp["data_root"]))

        # Legacy format: data_root is nested below local_repo_image.
        if isinstance(payload, dict) and "local_repo_image" in payload:
            lri = payload["local_repo_image"]
            if isinstance(lri, dict) and "data_root" in lri:
                return PathsLocalConfig(data_root=Path(lri["data_root"]))

        raise KeyError(
            f"paths_local.yaml enthält kein 'data_root' (weder top-level noch unter local_data_path/local_repo_image): {config_path}")