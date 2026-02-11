"""Metadata template deployment.

Dieses Package enthält Hilfsfunktionen, um YAML-Skelette aus <repo-root>/metadata/
zur Laufzeit in die entsprechende data/metadata/... Struktur zu kopieren.
"""

from .writers import (
    deploy_global_metadata_templates,
    deploy_session_metadata_template,
    deploy_skill_metadata_template,
    deploy_run_metadata_template,
)
