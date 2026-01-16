from pathlib import Path
import json


from pydantic import BaseModel, Field, ConfigDict
from typing import Dict, List, Optional, Literal



# HIER Pfad-config-Objekt


# HIER camera-config-Objekt







#### pfad in config (.json) abspeichern und zugreifen

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# CONFIG_DIR = PROJECT_ROOT / "configs"
config_path = PROJECT_ROOT / "configs" / "paths_local.json"

with config_path.open("r", encoding="utf-8") as f:
    cfg = json.load(f)

data_root = Path(cfg["local_repo_image"]["data_root"]) # Path(str)

raw = cfg["local_repo_image"]["data_root"]
# print("raw:", raw)
# print("repr:", repr(raw))
# print("exists:", Path(raw).exists())

runs_dir = data_root / cfg["local_repo_image"].get("runs_subdir", "runs")
runs_dir.mkdir(exist_ok=True) # runs_dir.mkdir(parents=True, exist_ok=True)
# print(runs_dir, runs_dir.exists())



