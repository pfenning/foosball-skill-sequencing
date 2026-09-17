import yaml
from pathlib import Path


def load_data_root_paths(config_path):
    """
    Load the configured dataset root paths from a YAML file.

    :param config_path: Path to the YAML configuration file.

    :return Path: Resolved local dataset root path.
    """
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))

    # Resolve the local dataset root.
    local_root = Path(config['local_dataset_path']['local_root']).resolve()

    # TODO: Add support for a network dataset root if the finalized dataset is transferred to a separate network location.
    # network_root = Path(config['network_dataset_path']['network_root']).resolve()

    return local_root #,  network_root


def ensure_directory(p: Path) -> Path:
    """
    Create a directory and any missing parent directories if necessary.

    :param p: Directory path to create.

    :return Path: Created or already existing directory path.
    """
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path