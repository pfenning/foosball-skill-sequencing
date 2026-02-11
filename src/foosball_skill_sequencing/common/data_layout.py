"""foosball_skill_sequencing.common.data_layout

Zweck
-----
Dieses Modul kapselt das gewünschte Daten-Layout und liefert für gegebene
Session/Skill/Run deterministisch die zugehörigen Pfade.

Layout (Soll)
------------
data/
├─ raw/
│  └─ session_YYYY-MM-DD/
│     └─ <skill-id>/
│        └─ <run-id>/
│           ├─ raw_chunks/
│           └─ frames.csv
├─ derived/
│  └─ session_YYYY-MM-DD/
│     └─ <skill-id>/
│        └─ <run-id>/
│           ├─ rod_cv_logs/
│           │  ├─ rod01_cv_log.csv
│           │  └─ ...
│           ├─ rod_cv_plots/
│           │  ├─ <run-id>_rod01.png
│           │  └─ qc_like_legacy.pdf
│           └─ qc_results_for_plotting.csv
└─ metadata/
   └─ session_YYYY-MM-DD/
      ├─ session_metadata.yaml
      └─ <skill-id>/
         ├─ skill_specific_metadata.yaml
         └─ <run-id>_metadata.yaml

Hinweis zur Skill-Auswahl
-------------------------
Damit --new-skill ohne zusätzliche Nutzerinteraktion funktioniert, wird ein
kleiner Session-State (JSON) im metadata/session_... Ordner geführt. Dieser
State ist *intern* und nicht Teil der wissenschaftlichen Metadaten.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional, Tuple


# -------------------------
#   Dataclasses: Paths
# -------------------------


@dataclass(frozen=True)
class RawRunPaths:
    run_dir: Path

    @property
    def raw_chunks_dir(self) -> Path:
        return self.run_dir / "raw_chunks"

    @property
    def frames_csv(self) -> Path:
        return self.run_dir / "frames.csv"


@dataclass(frozen=True)
class DerivedRunPaths:
    run_dir: Path

    @property
    def rod_cv_logs_dir(self) -> Path:
        return self.run_dir / "rod_cv_logs"

    @property
    def rod_cv_plots_dir(self) -> Path:
        return self.run_dir / "rod_cv_plots"

    @property
    def qc_results_csv(self) -> Path:
        return self.run_dir / "qc_results_for_plotting.csv"

    @property
    def qc_results_json(self) -> Path:
        # optional (legacy / debugging)
        return self.run_dir / "qc_results_for_plotting.json"

    @property
    def qc_pdf(self) -> Path:
        return self.rod_cv_plots_dir / "qc_like_legacy.pdf"


@dataclass(frozen=True)
class MetadataPaths:
    session_dir: Path
    skill_dir: Path

    @property
    def session_metadata_yaml(self) -> Path:
        return self.session_dir / "session_metadata.yaml"

    @property
    def skill_specific_yaml(self) -> Path:
        return self.skill_dir / "skill_specific_metadata.yaml"

    def run_metadata_yaml(self, run_id: str) -> Path:
        return self.skill_dir / f"{run_id}_metadata.yaml"


@dataclass(frozen=True)
class RunLayout:
    data_root: Path
    session_id: str
    skill_id: str
    run_id: str
    raw: RawRunPaths
    derived: DerivedRunPaths
    meta: MetadataPaths


# -------------------------
#   Helpers
# -------------------------


def _normalize_session_id(session_id: Optional[str]) -> str:
    if session_id is None or str(session_id).strip() == "":
        return f"session_{date.today().isoformat()}"
    s = str(session_id).strip()
    return s if s.startswith("session_") else f"session_{s}"


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _session_dirs(data_root: Path, session_id: str) -> Tuple[Path, Path, Path]:
    raw_s = data_root / "raw" / session_id
    derived_s = data_root / "derived" / session_id
    meta_s = data_root / "metadata" / session_id
    return raw_s, derived_s, meta_s


def _state_path(meta_session_dir: Path) -> Path:
    # intern, bewusst "hidden" -> nicht wissenschaftliche Metadaten
    return meta_session_dir / ".session_state.json"


def ensure_session_skeleton(data_root: Path, session_id: Optional[str] = None) -> str:
    """Erstellt die Session-Top-Level-Ordner (raw/derived/metadata) falls nötig."""
    sid = _normalize_session_id(session_id)
    raw_s, derived_s, meta_s = _session_dirs(Path(data_root), sid)
    _ensure_dir(raw_s)
    _ensure_dir(derived_s)
    _ensure_dir(meta_s)
    return sid


def get_active_skill_id(data_root: Path, session_id: str) -> Optional[str]:
    """Liest den aktuell aktiven Skill aus dem Session-State (falls vorhanden)."""
    _, _, meta_s = _session_dirs(Path(data_root), session_id)
    p = _state_path(meta_s)
    if not p.exists():
        return None
    try:
        payload = json.loads(p.read_text(encoding="utf-8"))
        skill_id = payload.get("active_skill_id")
        return str(skill_id) if skill_id else None
    except Exception:
        return None


def _next_skill_id(meta_session_dir: Path) -> str:
    p = _state_path(meta_session_dir)
    counter = 0
    if p.exists():
        try:
            payload = json.loads(p.read_text(encoding="utf-8"))
            counter = int(payload.get("skill_counter", 0))
        except Exception:
            counter = 0
    counter += 1
    return f"skill_{counter:03d}"


def select_skill_id(
    *,
    data_root: Path,
    session_id: str,
    new_skill: bool,
    explicit_skill_id: Optional[str] = None,
) -> str:
    """Bestimmt/erstellt den Skill-Kontext für nachfolgende Runs.

    Regeln:
    - Wenn explicit_skill_id gesetzt ist: dieser wird verwendet (und aktiv gesetzt).
    - Wenn new_skill=True: neuer Skill wird erzeugt (skill_001, skill_002, ...).
    - Wenn new_skill=False: vorhandener active_skill_id wird wiederverwendet;
      falls keiner existiert, wird skill_001 erzeugt.
    """
    sid = _normalize_session_id(session_id)
    raw_s, derived_s, meta_s = _session_dirs(Path(data_root), sid)
    _ensure_dir(raw_s)
    _ensure_dir(derived_s)
    _ensure_dir(meta_s)

    if explicit_skill_id:
        skill_id = str(explicit_skill_id).strip()
    else:
        current = get_active_skill_id(Path(data_root), sid)
        if new_skill or not current:
            skill_id = _next_skill_id(meta_s)
        else:
            skill_id = current

    # persist state
    state = {}
    if _state_path(meta_s).exists():
        try:
            state = json.loads(_state_path(meta_s).read_text(encoding="utf-8"))
        except Exception:
            state = {}

    # update skill_counter if pattern skill_###
    if skill_id.startswith("skill_"):
        try:
            n = int(skill_id.split("_", 1)[1])
            state["skill_counter"] = max(int(state.get("skill_counter", 0)), n)
        except Exception:
            pass

    state["active_skill_id"] = skill_id
    _state_path(meta_s).write_text(json.dumps(state, indent=2), encoding="utf-8")

    # ensure skill dirs exist
    _ensure_dir(raw_s / skill_id)
    _ensure_dir(derived_s / skill_id)
    _ensure_dir(meta_s / skill_id)

    return skill_id


def build_run_layout(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    create: bool = True,
) -> RunLayout:
    """Erzeugt alle relevanten Pfade für einen Run.

    Wenn create=True werden die notwendigen Ordner angelegt (ohne Dateien).
    """
    sid = _normalize_session_id(session_id)
    raw_s, derived_s, meta_s = _session_dirs(Path(data_root), sid)

    raw_run = raw_s / skill_id / run_id
    derived_run = derived_s / skill_id / run_id
    meta_skill = meta_s / skill_id

    raw = RawRunPaths(run_dir=raw_run)
    derived = DerivedRunPaths(run_dir=derived_run)
    meta = MetadataPaths(session_dir=meta_s, skill_dir=meta_skill)

    if create:
        _ensure_dir(raw_run)
        _ensure_dir(raw.raw_chunks_dir)
        _ensure_dir(derived_run)
        _ensure_dir(derived.rod_cv_logs_dir)
        _ensure_dir(derived.rod_cv_plots_dir)
        _ensure_dir(meta_s)
        _ensure_dir(meta_skill)

    return RunLayout(
        data_root=Path(data_root),
        session_id=sid,
        skill_id=skill_id,
        run_id=run_id,
        raw=raw,
        derived=derived,
        meta=meta,
    )


def infer_layout_from_run_dir(run_dir: Path) -> RunLayout:
    """Inferiert Session/Skill/Run aus einem Pfad innerhalb von data/raw/... oder data/derived/...."""
    p = Path(run_dir).resolve()

    parts = p.parts
    # Suche nach "raw" oder "derived" Segment
    idx = None
    kind = None
    for i in range(len(parts) - 1):
        if parts[i] in ("raw", "derived"):
            kind = parts[i]
            idx = i
            break
    if idx is None or kind is None:
        raise ValueError(f"run_dir liegt nicht unter .../data/raw oder .../data/derived: {p}")

    # Erwartet: <data_root>/raw/<session>/<skill>/<run>
    # bzw.     <data_root>/derived/<session>/<skill>/<run>
    try:
        data_root = Path(*parts[:idx])
        session_id = parts[idx + 1]
        skill_id = parts[idx + 2]
        run_id = parts[idx + 3]
    except Exception as e:
        raise ValueError(f"Unerwartete Run-Pfadstruktur: {p}") from e

    return build_run_layout(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
        run_id=run_id,
        create=False,
    )
