import os
from pathlib import Path

'''
path of repository root
    C:\Users\(name)\PycharmProjects\(repo-name)
'''
def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd().resolve())
    markers = {".git", "pyproject.toml"} # "setup.cfg"
    for p in [start, *start.parents]:
        if any((p / m).exists() for m in markers):
            return p
    raise FileNotFoundError(f"Repo root not found: {start}")

'''create file-path from repo-path'''
# def create_file_path(file_path: str):
#     repo_path = find_repo_root()
#     return (repo_path / file_path)


'''test'''
# repo_root = find_repo_root()
# config_path = repo_root / "config" / "paths.json"
file_path_ = create_file_path("config/paths.json")
print("repo_root", repo_root) # repo_root C:\Users\(name)\PycharmProjects\(repo-name)
print("config_path", file_path_) # config_path C:\Users\(name)\PycharmProjects\(repo-name)\config\paths.json

'''andere Idee'''
# PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CONFIG_DIR = PROJECT_ROOT / "config"
#
# config_path = CONFIG_DIR / "paths.json"