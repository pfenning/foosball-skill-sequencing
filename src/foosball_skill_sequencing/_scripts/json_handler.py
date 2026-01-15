from pathlib import Path
import json

from pydantic import BaseModel, Field, ConfigDict
from typing import Dict, List, Optional, Literal

"""config lesen"""
def load_config(path: str):
    config = json.loads(Path(path).read_text())
    print(config)
    print(config["save_data"]["trajectories_expert"])
    return config

'''config erweitern'''
def write_config(config, path, key:str, input):
    config[key]=input

    Path(path).write_text(
        json.dumps(config, ensure_ascii=False, indent=4) + "\n",
        encoding="utf-8",
    )

"""
pydantic objekt
"""
# class


'''test'''
# path = "C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\config\\paths.json"
# config = load_config(path)
# write_config(config, path)










# def find_repo_root(start: Path | None = None) -> Path:
#     start = (start or Path.cwd().resolve())
#
#     markers = {".git", "pyproject.toml"} # "setup.cfg"
#
#     for p in [start, *start.parents]:
#         if any((p / m).exists() for m in markers):
#             return p
#     raise FileNotFoundError(f"Repo root not found: {start}")
#
# repo_root = find_repo_root()
# config_path = repo_root / "config" / "paths.json"
# print("repo_root", repo_root) # repo_root C:\Users\(name)\PycharmProjects\(repo-name)
# print("config_path", config_path) # config_path C:\Users\(name)\PycharmProjects\(repo-name)\config\paths.json
