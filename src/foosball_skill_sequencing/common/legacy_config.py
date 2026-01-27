from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field
import yaml


class LegacyPaths(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cv_statedetection_py: Path = Field(..., description="Path to CV_statedetection.py")
    cv_functions_py: Path = Field(..., description="Path to cv_functions.py")


class LegacyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: str
    legacy: LegacyPaths


def load_legacy_config(configs_dir: Path) -> LegacyConfig:
    """
    Loads configs/legacy.yaml from a configs directory.
    Resolves relative paths against repo root (assumed: current working directory).
    """
    cfg_path = (configs_dir / "legacy.yaml").resolve()
    payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = LegacyConfig(**payload)

    cfg.legacy.cv_statedetection_py = Path(cfg.legacy.cv_statedetection_py).resolve()
    cfg.legacy.cv_functions_py = Path(cfg.legacy.cv_functions_py).resolve()

    if not cfg.legacy.cv_statedetection_py.exists():
        raise FileNotFoundError(f"Legacy file not found: {cfg.legacy.cv_statedetection_py}")
    if not cfg.legacy.cv_functions_py.exists():
        raise FileNotFoundError(f"Legacy file not found: {cfg.legacy.cv_functions_py}")

    return cfg
