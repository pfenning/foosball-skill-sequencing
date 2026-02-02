from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
import yaml
import os

class LegacyPaths(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cv_statedetection_py: Path = Field(..., description="Path to CV_statedetection.py")
    cv_functions_py: Path = Field(..., description="Path to cv_functions.py")


class LegacyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    legacy: LegacyPaths

def resolve_rel(p: str | Path, base: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p).resolve()

def load_legacy_config(configs_dir: Path) -> LegacyConfig:
    """
    Loads configs/legacy.yaml from a configs directory.
    Resolves relative paths against repo root (assumed: current working directory).
    """
    configs_dir = configs_dir.resolve()
    cfg_path = configs_dir / "legacy.yaml"
    project_root = configs_dir.parent   # repo root, wenn configs_dir = <repo>/configs

    # print(f"Loading legacy config from {configs_dir}")
    # cfg_path = (configs_dir / "legacy.yaml").resolve()
    # print(f"config path: {cfg_path}")

    payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = LegacyConfig(**payload)

    # cfg.legacy.cv_statedetection_py = Path(cfg.legacy.cv_statedetection_py).resolve()
    # cfg.legacy.cv_functions_py = Path(cfg.legacy.cv_functions_py).resolve()

    cfg.legacy.cv_statedetection_py = resolve_rel(cfg.legacy.cv_statedetection_py, project_root)
    cfg.legacy.cv_functions_py = resolve_rel(cfg.legacy.cv_functions_py, project_root)

    # print("cwd:", os.getcwd())
    # print("resolved:", cfg.legacy.cv_statedetection_py)

    if not cfg.legacy.cv_statedetection_py.exists():
        raise FileNotFoundError(f"Legacy file not found: {cfg.legacy.cv_statedetection_py}")
    if not cfg.legacy.cv_functions_py.exists():
        raise FileNotFoundError(f"Legacy file not found: {cfg.legacy.cv_functions_py}")

    return cfg
