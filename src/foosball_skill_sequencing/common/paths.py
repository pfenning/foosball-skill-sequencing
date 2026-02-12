from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, AliasChoices


# ---------- Pydantic Models matching paths_local.yaml ----------

class LocalDataPath(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_root: Path


class ArtifactsSubfolders(BaseModel):
    model_config = ConfigDict(extra="forbid")
    calibration_path: str


class SubfolderDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # akzeptiert beide Namen in YAML: path_from_root ODER path_from_data_root
    path_from_root: str = Field(validation_alias=AliasChoices("path_from_root", "path_from_data_root"))


class ArtifactsDef(SubfolderDef):
    model_config = ConfigDict(extra="forbid")
    subfolders: ArtifactsSubfolders


class Subfolders(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifacts: ArtifactsDef
    derived: SubfolderDef
    processed: SubfolderDef
    raw: SubfolderDef

#
# class PathsLocalConfig(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#     local_data_path: LocalDataPath
#     subfolders: Subfolders
#

# ---------- Repo Root + Loader ----------

def find_repo_root(start: Optional[Path] = None) -> Path:
    p = (start or Path.cwd()).resolve()
    for _ in range(12):
        if (p / "configs").is_dir():
            return p
        p = p.parent
    raise FileNotFoundError("Could not find repo root (missing 'configs/' directory).")


# def load_paths_local(repo_root: Optional[Path] = None) -> PathsLocalConfig:
#     root = repo_root or find_repo_root()
#     path = root / "configs" / "paths_local.yaml"
#     if not path.exists():
#         raise FileNotFoundError(f"paths_local.yaml not found: {path}")
#
#     with path.open("r", encoding="utf-8") as f:
#         data: Any = yaml.safe_load(f) or {}
#
#     cfg = PathsLocalConfig.model_validate(data)
#
#     # Normalize data_root to an absolute path
#     cfg = cfg.model_copy(
#         update={
#             "local_data_path": cfg.local_data_path.model_copy(
#                 update={"data_root": cfg.local_data_path.data_root.expanduser().resolve()}
#             )
#         }
#     )
#     return cfg


# ---------- Path helpers ----------


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def configs_dir() -> Path:
    return project_root() / "configs"


def artifacts_dir() -> Path:
    return project_root() / "artifacts"


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def calibration_artifacts_dir() -> Path:
    # gemäß README_turnover.md: artifacts/calibrations/
    return artifacts_dir() / "calibrations"


def registry_dir() -> Path:
    return artifacts_dir() / "registry"


def active_calibration_pointer_path() -> Path:
    return registry_dir() / "active_calibration_pointer.json"


def load_paths_local() -> dict:
    p = configs_dir() / "paths_local.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


# ----------------------------------
# --- Erweriterung für CV (muss noch mit oben angepasst werden)
# ----------------------------------

class PathsLocalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data_root: Path = Field(...)

    @staticmethod
    def load(config_path: Path) -> "PathsLocalConfig":
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        # 1) Direkt
        if isinstance(payload, dict) and "data_root" in payload:
            return PathsLocalConfig(data_root=Path(payload["data_root"]))

        # 2) Verschachtelt: local_data_path.data_root
        if isinstance(payload, dict) and "local_data_path" in payload:
            ldp = payload["local_data_path"]
            if isinstance(ldp, dict) and "data_root" in ldp:
                return PathsLocalConfig(data_root=Path(ldp["data_root"]))

        # 3) Legacy/Varianten: local_repo_image.data_root
        if isinstance(payload, dict) and "local_repo_image" in payload:
            lri = payload["local_repo_image"]
            if isinstance(lri, dict) and "data_root" in lri:
                return PathsLocalConfig(data_root=Path(lri["data_root"]))

        raise KeyError(
            f"paths_local.yaml enthält kein 'data_root' (weder top-level noch unter local_data_path/local_repo_image): {config_path}")
