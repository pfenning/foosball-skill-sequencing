from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Heuristik: finde das Repo-Root, das den Ordner 'metadata' enthält.

    - In deinem Workflow wird run_acquisition.py typischerweise aus dem Repo-Root gestartet.
    - Falls nicht: laufen wir .../scripts -> .../ (Parents) hoch.
    """
    if start is None:
        start = Path.cwd()
    p = start.resolve()

    for cand in [p] + list(p.parents):
        if (cand / "metadata").is_dir() and (cand / "src").is_dir():
            return cand
    # Fallback: cwd
    return p


def _copy_if_missing(src: Path, dst: Path) -> bool:
    """Kopiert src -> dst, wenn dst nicht existiert. Liefert True falls kopiert."""
    if dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def deploy_global_metadata_templates(*, repo_root: Path, data_root: Path) -> None:
    """Legt globale Metadaten-Templates unter data/metadata/ ab (einmalig)."""
    src_dir = Path(repo_root) / "metadata"
    dst_dir = Path(data_root) / "metadata"
    dst_dir.mkdir(parents=True, exist_ok=True)

    # optional: nur kopieren, wenn die Dateien im repo_root existieren
    for fname in ["metadata_core.yaml", "metadata_extended.yaml", "README_metadata.md"]:
        s = src_dir / fname
        if s.exists():
            _copy_if_missing(s, dst_dir / fname)


def deploy_session_metadata_template(*, repo_root: Path, session_meta_yaml: Path) -> None:
    """Kopiert session_metadata.yaml in data/metadata/session_.../, falls fehlt."""
    src = Path(repo_root) / "metadata" / "session_metadata.yaml"
    if src.exists():
        _copy_if_missing(src, session_meta_yaml)


# def deploy_skill_metadata_template(*, repo_root: Path, skill_meta_yaml: Path) -> None:
#     """Kopiert skill_specific_metadata.yaml in data/metadata/session.../<skill>/, falls fehlt."""
#     # Dein Repo hat aktuell 'skill_specific.yaml' (legacy). Wir unterstützen beide.
#     src_dir = Path(repo_root) / "metadata"
#     for fname in ["skill_specific_metadata.yaml", "skill_specific.yaml", "skill_specific.yml"]:
#         src = src_dir / fname
#         if src.exists():
#             _copy_if_missing(src, skill_meta_yaml)
#             return

def deploy_skill_metadata_template(*, repo_root: Path, skill_meta_yaml: Path) -> None:
    """
    Kopiert ein Skill-Template nach data/metadata/<session>/<skill>/<skill-id>_metadata.yaml,
    falls die Zieldatei noch nicht existiert.

    Unterstützt legacy Template-Namen im Repo: skill_specific_metadata.yaml / skill_specific.yaml / .yml
    """
    # 0) Legacy-Migration im Zielordner:
    # Falls noch eine alte Zieldatei "skill_specific_metadata.yaml" existiert, aber der neue Name nicht,
    # dann umbenennen -> verhindert Doppeldateien.
    legacy_target = skill_meta_yaml.parent / "skill_specific_metadata.yaml"
    if legacy_target.exists() and not skill_meta_yaml.exists():
        legacy_target.replace(skill_meta_yaml)

    # 1) Template aus Repo kopieren (copy-if-missing)
    src_dir = Path(repo_root) / "metadata"
    for fname in ["skill_specific_metadata.yaml", "skill_specific.yaml", "skill_specific.yml"]:
        src = src_dir / fname
        if src.exists():
            _copy_if_missing(src, skill_meta_yaml)
            return

    raise FileNotFoundError(
        f"Kein Skill-Template im Repo gefunden in {src_dir}. "
        "Erwartet eines von: skill_specific_metadata.yaml, skill_specific.yaml, skill_specific.yml"
    )


def deploy_run_metadata_template(*, repo_root: Path, run_meta_yaml: Path) -> None:
    """Kopiert run_specific_metadata.yaml nach <run-id>_metadata.yaml, falls fehlt."""
    src_dir = Path(repo_root) / "metadata"
    for fname in ["run_specific_metadata.yaml", "run_specific_metadata.yml", "run_specific_metadata.yaml"]:
        src = src_dir / fname
        if src.exists():
            _copy_if_missing(src, run_meta_yaml)
            return
