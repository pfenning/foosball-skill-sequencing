import yaml
from pathlib import Path
from typing import Any


def load_data_root_paths(config_path):
    """
    loads local and network paths from yaml configuration file
    """
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))

    # local dataset-root
    local_root = Path(config['local_dataset_path']['local_root']).resolve()
    # TODO -- network dataset-root (where the final dataset will be pushed onto?)
    # network_root = Path(config['network_dataset_path']['network_root']).resolve()

    return local_root #,  network_root


# creates new folder-directories  # (old: _ensure_dir() )
def ensure_directory(p: Path) -> Path:
    """
    creates a directory and all missing parent directories if they don't exist yet
    """
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path