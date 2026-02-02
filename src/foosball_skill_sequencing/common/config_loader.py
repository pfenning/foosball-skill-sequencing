from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import yaml


@dataclass(frozen=True)
class ActiveConfigResolution:
    """
    Resolution result for one config domain (e.g., 'camera', 'cv', ...).
    """
    domain: str
    active_file: Path              # configs/<domain>/active.yaml
    resolved_file: Path            # configs/<domain>/<use>.yaml OR active.yaml if inline
    mode: str                      # "pointer" | "inline"


@dataclass(frozen=True)
class DomainConfigSelection:
    """
    Final selection used for a run (either active or override).
    """
    domain: str
    source: str                    # "active" | "override"
    active_file: Optional[Path]    # None only if configs/<domain>/active.yaml missing and strict=False
    resolved_file: Path            # file actually loaded


def _read_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_active_in_dir(config_dir: Path) -> ActiveConfigResolution:
    """
    Resolve configs/<domain>/active.yaml.

    - If active.yaml contains {use: "<file>.yaml"} -> resolved_file is that file.
    - Otherwise -> resolved_file is active.yaml itself (inline config).
    """
    config_dir = config_dir.resolve()
    domain = config_dir.name
    active_file = config_dir / "active.yaml"

    if not active_file.exists():
        raise FileNotFoundError(f"Missing active.yaml in: {config_dir}")

    data = _read_yaml(active_file)

    # Pointer mode
    if isinstance(data, dict) and "use" in data:
        target = (config_dir / str(data["use"])).resolve()
        if not target.exists():
            raise FileNotFoundError(
                f"{active_file} points to '{data['use']}', but it does not exist in {config_dir}"
            )
        return ActiveConfigResolution(
            domain=domain,
            active_file=active_file,
            resolved_file=target,
            mode="pointer",
        )

    # Inline mode
    return ActiveConfigResolution(
        domain=domain,
        active_file=active_file.resolve(),
        resolved_file=active_file.resolve(),
        mode="inline",
    )


def select_domain_config(
    configs_root: Path,
    domain: str,
    *,
    override_filename: Optional[str] = None,
    strict_active: bool = True,
) -> DomainConfigSelection:
    """
    Select the config file for a given domain.

    - If override_filename is provided, it will be used (configs/<domain>/<override_filename>).
    - Otherwise, configs/<domain>/active.yaml will be resolved.

    strict_active:
      - if True: missing active.yaml raises
      - if False: missing active.yaml -> error unless override provided

    Returns:
      DomainConfigSelection including the 'source' ("active"|"override") for run logging.
    """
    configs_root = configs_root.resolve()
    domain_dir = (configs_root / domain).resolve()
    print(f"domain_dir: {domain_dir}")
    if not domain_dir.exists():
        raise FileNotFoundError(f"Domain directory not found: {domain_dir}")

    active_file = domain_dir / "active.yaml"

    if override_filename:
        override_path = (domain_dir / override_filename).resolve()
        if not override_path.exists():
            raise FileNotFoundError(f"Override config not found: {override_path}")
        if override_path.suffix.lower() not in {".yaml", ".yml"}:
            raise ValueError(f"Override must be a YAML file, got: {override_path.name}")

        return DomainConfigSelection(
            domain=domain,
            source="override",
            active_file=active_file if active_file.exists() else None,
            resolved_file=override_path,
        )

    # Default: active
    if not active_file.exists():
        if strict_active:
            raise FileNotFoundError(f"Missing active.yaml for domain '{domain}' in: {domain_dir}")
        raise FileNotFoundError(f"Missing active.yaml for domain '{domain}' and no override provided: {domain_dir}")

    res = resolve_active_in_dir(domain_dir)
    return DomainConfigSelection(
        domain=domain,
        source="active",
        active_file=res.active_file,
        resolved_file=res.resolved_file,
    )




# def resolve_all_active_configs(configs_root: Path, *, strict: bool = True) -> dict[str, ActiveConfigResolution]:
#     """
#     Resolve active.yaml for all first-level subdirectories of configs_root.
#
#     strict=True:
#       - any subdir without active.yaml raises
#     strict=False:
#       - subdirs without active.yaml are skipped
#
#     Returns:
#       {"camera": ActiveConfigResolution(...), "cv": ...}
#     """
#     configs_root = configs_root.resolve()
#     if not configs_root.exists():
#         raise FileNotFoundError(f"configs_root not found: {configs_root}")
#     if not configs_root.is_dir():
#         raise NotADirectoryError(f"configs_root is not a directory: {configs_root}")
#
#     out: dict[str, ActiveConfigResolution] = {}
#
#     for sub in sorted([p for p in configs_root.iterdir() if p.is_dir()]):
#         try:
#             res = resolve_active_in_dir(sub)
#         except FileNotFoundError:
#             if strict:
#                 raise
#             continue
#         out[res.domain] = res
#
#     if strict and not out:
#         raise RuntimeError(f"No active.yaml files resolved under: {configs_root}")
#
#     return out


