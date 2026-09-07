from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import json
import re
import tempfile
from zoneinfo import ZoneInfo
from time import sleep


# ----------------------------
# Constants / helpers
# ----------------------------

_LEGACY_RUN_DATE_PREFIX = re.compile(r"^(?P<date>\d{4}-\d{2}-\d{2})[_-].*$")


def _now() -> datetime:
    return datetime.now(tz=ZoneInfo("Europe/Berlin"))

#
# def _ensure_dir(p: Path) -> Path:
#     p.mkdir(parents=True, exist_ok=True)
#     return p






# def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
#     """
#     Atomic JSON write: write to temp file in same dir, then replace.
#     Works well on Windows for typical cases.
#     """
#     _ensure_dir(path.parent)
#     data = json.dumps(payload, indent=2, sort_keys=True)
#     with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=str(path.parent), delete=False) as tf:
#         tmp = Path(tf.name)
#         tf.write(data)
#         tf.flush()
#     tmp.replace(path)


# def _read_json(path: Path) -> Optional[Dict[str, Any]]:
#     if not path.exists():
#         return None
#     return json.loads(path.read_text(encoding="utf-8"))


def _find_data_root_from_path(p: Path) -> Path:
    """
    Tries to infer <repo-root>/data from an absolute path that contains ".../data/...".
    If not found, fall back to p.parents[1] for .../data/raw/<run> cases.
    """
    parts = p.resolve().parts
    if "data" in parts:
        idx = parts.index("data")
        return Path(*parts[: idx + 1])
    # fallback: assume p = .../data/raw/<run> => parents[1] = .../data
    return p.parents[1]


def _legacy_session_from_run_id(run_id: str) -> str:
    m = _LEGACY_RUN_DATE_PREFIX.match(run_id)
    if m:
        return f"session_{m.group('date')}"
    return "session_legacy"


def _default_session_id() -> str:
    return f"session_{_now():%Y-%m-%d}"





# def _format_skill_id(index_1based: int) -> str:
#     """
#     Default format (stable): skill_001, skill_002, ...
#     (Dein Wunsch mit HH_MM_SS ist bewusst *nicht* aktiviert, weil du es erstmal
#     nicht anpassen wolltest.)
#     """
#     return f"skill_{index_1based:03d}"


# ----------------------------
# Dataclasses
# ----------------------------

@dataclass
class RunLayout:
    """
    Canonical mapping for all paths belonging to a run.

    raw run dir is either:
      - new layout:  data/raw/session_X/<skill>/<run>/
      - legacy:      data/raw/<run>/
        (in that case we still write derived/metadata to new layout locations,
         but raw_run_dir remains the legacy folder.)
    """

    data_root: Path
    session_id: str
    skill_id: str
    run_id: str

    # raw
    raw_run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path

    # derived
    derived_run_dir: Path
    rod_cv_logs_dir: Path
    rod_cv_plots_dir: Path
    qc_results_csv: Path
    qc_results_json: Path  # optional usage, but path is defined

    # metadata
    metadata_session_dir: Path
    metadata_skill_dir: Path
    metadata_run_yaml: Path
    metadata_session_yaml: Path
    metadata_skill_yaml: Path

    # internal state files (session-level)
    session_state_path: Path
    run_counter_path: Path

    @property
    def raw(self) -> RawPaths:
        return RawPaths(
            run_dir=self.raw_run_dir,
            raw_chunks_dir=self.raw_chunks_dir,
            frames_csv=self.frames_csv,
        )

    @property
    def derived(self) -> DerivedPaths:
        return DerivedPaths(
            run_dir=self.derived_run_dir,
            rod_cv_logs_dir=self.rod_cv_logs_dir,
            rod_cv_plots_dir=self.rod_cv_plots_dir,
            qc_results_csv=self.qc_results_csv,
            qc_results_json=self.qc_results_json,
        )

    @property
    def metadata(self) -> MetadataPaths:
        return MetadataPaths(
            session_dir=self.metadata_session_dir,
            skill_dir=self.metadata_skill_dir,
            session_yaml=self.metadata_session_yaml,
            skill_yaml=self.metadata_skill_yaml,
            run_yaml=self.metadata_run_yaml,
        )

    def ensure_dirs(self) -> None:
        _ensure_dir(self.raw_run_dir)
        _ensure_dir(self.raw_chunks_dir)
        _ensure_dir(self.derived_run_dir)
        _ensure_dir(self.rod_cv_logs_dir)
        _ensure_dir(self.rod_cv_plots_dir)
        _ensure_dir(self.metadata_session_dir)
        _ensure_dir(self.metadata_skill_dir)


@dataclass(frozen=True)
class RawPaths:
    run_dir: Path
    raw_chunks_dir: Path
    frames_csv: Path


@dataclass(frozen=True)
class DerivedPaths:
    run_dir: Path
    rod_cv_logs_dir: Path
    rod_cv_plots_dir: Path
    qc_results_csv: Path
    qc_results_json: Path


@dataclass(frozen=True)
class MetadataPaths:
    session_dir: Path
    skill_dir: Path
    session_yaml: Path
    skill_yaml: Path
    run_yaml: Path


# @dataclass
# class SessionState:
#     """
#     Internal session steering:
#       - active skill id
#       - how many skills created so far
#     """
#     active_skill_id: str = ""
#     skill_count_total: int = 0
#
#     @classmethod
#     def from_dict(cls, d: Dict[str, Any]) -> "SessionState":
#         return cls(
#             active_skill_id=str(d.get("active_skill_id", "")),
#             skill_count_total=int(d.get("skill_count_total", 0)),
#         )
#
#     def to_dict(self) -> Dict[str, Any]:
#         return {
#             "active_skill_id": self.active_skill_id,
#             "skill_count_total": self.skill_count_total,
#         }


# @dataclass
# class RunCounter:
#     """
#     Counts for a session.
#       - session_run_count: total runs recorded in the session
#       - skill_run_count: runs in the *currently active* skill
#       - skill_count_total: total skills created in the session
#     """
#     session_run_count: int = 0
#     skill_run_count: int = 0
#     skill_count_total: int = 0
#
#     @classmethod
#     def from_dict(cls, d: Dict[str, Any]) -> "RunCounter":
#         return cls(
#             session_run_count=int(d.get("session_run_count", 0)),
#             skill_run_count=int(d.get("skill_run_count", 0)),
#             skill_count_total=int(d.get("skill_count_total", 0)),
#         )
#
#     def to_dict(self) -> Dict[str, Any]:
#         return {
#             "session_run_count": self.session_run_count,
#             "skill_run_count": self.skill_run_count,
#             "skill_count_total": self.skill_count_total,
#         }









# ----------------------------
# Session skeleton + state
# ----------------------------

def ensure_session_skeleton(data_root: Path, session_id: Optional[str] = None) -> Path:
    """
    Ensures the top-level session folders exist in raw/derived/metadata.
    Returns the session_dir under metadata (useful for state files).
    """
    data_root = data_root.resolve()
    session_id = session_id or _default_session_id()

    _ensure_dir(data_root / "raw" / session_id)  ### TODO: raw -> "demonstration"
    _ensure_dir(data_root / "derived" / session_id)  ### TODO: _ensure_dir(data_root / "derived"
    meta_session_dir = _ensure_dir(data_root / "metadata" / session_id)  ### TODO: WEG DAMIT! metadaten müssen später an files direkt angeknüpft werden

    return meta_session_dir  ### TODO: AUSKOMMENTIEREN? bruacht keinen eigenen Ordner mehr! # wird von run_acqu ignoriert


# def _session_state_path(data_root: Path, session_id: str) -> Path:
#     return data_root / "metadata" / session_id / ".session_state.json"


# def _run_counter_path(data_root: Path, session_id: str) -> Path:
#     return data_root / "metadata" / session_id / ".run_counter.json"


# def load_session_state(data_root: Path, session_id: str) -> SessionState:
#     path = _session_state_path(data_root, session_id)
#     d = json.loads(path.read_text(encoding="utf-8"))
#     if d is None:
#         return SessionState()
#     return SessionState.from_dict(d)


# def save_session_state(data_root: Path, session_id: str, state: SessionState) -> None:
#     path = _session_state_path(data_root, session_id)
#     _atomic_write_json(path, state.to_dict())


# def load_run_counter(data_root: Path, session_id: str) -> RunCounter:
#     path = _run_counter_path(data_root, session_id)
#     d = json.loads(path.read_text(encoding="utf-8"))
#     if d is None:
#         return RunCounter()
#     return RunCounter.from_dict(d)


# def save_run_counter(data_root: Path, session_id: str, counter: RunCounter) -> None:
#     path = _run_counter_path(data_root, session_id)
#     _atomic_write_json(path, counter.to_dict())


# def bump_counter_on_new_skill(data_root: Path, session_id: str) -> RunCounter:
#     """
#     Called only when a new skill is *actually created*.
#     """
#     c = load_run_counter(data_root, session_id)
#     c.skill_run_count = 0
#     c.skill_count_total += 1
#     save_run_counter(data_root, session_id, c)
#     return c
#
#
# def bump_counter_on_new_run(data_root: Path, session_id: str) -> RunCounter:
#     """
#     Called per new run.
#     """
#     c = load_run_counter(data_root, session_id)
#     c.session_run_count += 1
#     c.skill_run_count += 1
#     save_run_counter(data_root, session_id, c)
#     return c


# ----------------------------
# Skill selection / creation
# ----------------------------
def select_skill_context(
    *,
    data_root: Path,
    session_id: str,
    skill_id: Optional[str] = None,
    explicit_skill_id: Optional[str] = None,
    new_skill: bool = False,
) -> Tuple[str, bool]:
    """
    Determines the active skill id.

    Returns:
      (skill_id, created_new_skill)

    Rules:
      - If an explicit skill id is given: set active skill to that value (no auto-create).
      - If new_skill is True: create a new incremental skill and set it active.
      - Else: use existing active skill; if none exists, auto-create skill_001.
    """
    # Erstellt metaden- und derived-pfade!! (return value is ignored by design, braucht hier nicht den metadaten-pfad!)
    data_root = data_root.resolve()
    ensure_session_skeleton(data_root, session_id)

    state = load_session_state(data_root, session_id)  ### ? lädt indizes usw?
    created_new = False  # wird ausgegeben, wenn neuer Skill erstellt wird

    # Backwards-compat for older call-sites
    if explicit_skill_id is not None:  # wenn skill-id vorgegeben wird, wird die skill-id hierauf explizit gesetzt
        skill_id = explicit_skill_id

    # explicit override wenn skill_id auch übergeben wird
    if skill_id:
        state.active_skill_id = str(skill_id)
        save_session_state(data_root, session_id, state)  # ? speichert den Session-Zustand??
        return state.active_skill_id, False

    # wenn neuer Skill "gefordert"
    if new_skill:
        next_index = state.skill_count_total + 1  # setzt Skill-count hoch
        new_id = _format_skill_id(next_index)  # erstellt skill_00x

        skill_parent = data_root / "raw" / session_id  ### TODO: raw -> "demonstration"
        while (skill_parent / new_id).exists():  ### ? erstellt schon direkt nächsten skill?? TODO: nötig?
            next_index += 1
            new_id = _format_skill_id(next_index)
            sleep(0.05)

        state.skill_count_total = next_index  # counter für session state
        state.active_skill_id = new_id  # übergibt skill-id von neu gefordertem skill
        save_session_state(data_root, session_id, state)  # speichert session-state unter metadata/session/.run_counter.json und metadata/session/.session_state.json

        created_new = True
        return state.active_skill_id, created_new  # übergibt neue skill-id

    # default: use active skill; if none, init skill_001  #### relevant für oflline CV
    if not state.active_skill_id:
        state.skill_count_total = max(state.skill_count_total, 1)
        state.active_skill_id = _format_skill_id(1)
        save_session_state(data_root, session_id, state)
        created_new = True

    return state.active_skill_id, created_new


# ----------------------------
# Layout builders / inference
# ----------------------------

def build_run_layout(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    ensure_dirs: bool = True,
    create: Optional[bool] = None,
    raw_run_dir_override: Optional[Path] = None,
) -> RunLayout:

    """
    Constructs the canonical layout object for a run.

    raw_run_dir_override is essential for legacy runs:
      - raw files stay in legacy raw dir (data/raw/<run-id>)
      - derived/metadata go to new structure (session/skill/run)
    """
    data_root = data_root.resolve()

    # Backwards-compat: older call-sites use `create=...`
    if create is not None:
        ensure_dirs = bool(create)


    # raw run dir: new default
    new_raw_run_dir = data_root / "raw" / session_id / skill_id / run_id  ### TODO: raw -> demonstration
    raw_run_dir = raw_run_dir_override.resolve() if raw_run_dir_override else new_raw_run_dir

    raw_chunks_dir = raw_run_dir / "raw_chunks"
    frames_csv = raw_run_dir / "frames.csv"

    # derived
    # derived_run_dir = data_root / "derived" / session_id / skill_id / run_id  ### TODO: WEG
    # rod_cv_logs_dir = derived_run_dir / "rod_cv_logs"  ### TODO: WEG
    # rod_cv_plots_dir = derived_run_dir / "rod_cv_plots"  ### TODO: WEG
    # qc_results_csv = derived_run_dir / "qc_results_for_plotting.csv"  ### TODO: WEG
    # qc_results_json = derived_run_dir / "qc_results_for_plotting.json"  ### TODO: WEG
    ### TODO: NEU:
    derived_run_dir = data_root / "derived" / "trajectory" / skill_id / run_id  # NEU
    rod_cv_logs_dir = derived_run_dir / "artifacts" / "state_detection"  # NEU
    rod_cv_plots_dir = derived_run_dir / "artifacts" / "in_session_qc" / "rod_cv_plots" # NEU
    qc_results_csv = derived_run_dir / "artifacts" / "in_session_qc" / "qc_results_for_plotting.csv" # NEU
    qc_results_json = derived_run_dir / "artifacts" / "in_session_qc" / "qc_results_for_plotting.json" # NEU # TODO: das ist bei mir nicht da??, also weg??

    # metadata
    # metadata_session_dir = data_root / "metadata" / session_id  ### TODO: WEG
    # metadata_skill_dir = metadata_session_dir / skill_id   ### TODO: WEG
    # metadata_run_yaml = metadata_skill_dir / f"{run_id}_metadata.yaml"  ### TODO: WEG
    # metadata_session_yaml = metadata_session_dir / f"{session_id}_metadata.yaml"  ### TODO: WEG, wird nicht mehr angelegt
    # metadata_skill_yaml = metadata_skill_dir / f"{skill_id}_metadata.yaml"  ### TODO: WEG
    # TODO: NEU:
    metadata_session_dir = data_root / "demonstration" / session_id  # NEU
    metadata_run_json = raw_run_dir / f"{run_id}_raw.meta.json"  # NEU
    metadata_skill_json = metadata_session_dir / "in_session_logging" / f"{skill_id}_logging_file.json"  # NEU, wird jetzt NEBEN alle skill-Ordner gelegt

    session_state_path = _session_state_path(data_root, session_id)  # passt glaub ich
    run_counter_path = _run_counter_path(data_root, session_id)  # passt glaub ich

    layout = RunLayout(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
        run_id=run_id,
        raw_run_dir=raw_run_dir,
        raw_chunks_dir=raw_chunks_dir,
        frames_csv=frames_csv,
        derived_run_dir=derived_run_dir,
        rod_cv_logs_dir=rod_cv_logs_dir,
        rod_cv_plots_dir=rod_cv_plots_dir,
        qc_results_csv=qc_results_csv,
        qc_results_json=qc_results_json,
        metadata_session_dir=metadata_session_dir,
        metadata_skill_dir=metadata_skill_dir,  # TODO
        metadata_run_yaml=metadata_run_yaml,  # TODO (hier sollen später noch cv-blocks geadded werden??
        metadata_session_yaml=metadata_session_yaml, # TODO
        metadata_skill_yaml=metadata_skill_yaml, # TODO
        session_state_path=session_state_path,
        run_counter_path=run_counter_path,
    )

    if ensure_dirs:
        layout.ensure_dirs()

    return layout


def infer_layout_from_run_dir(run_dir: Path) -> RunLayout:
    """
    Infers layout from a raw run_dir path.

    Supported:
      A) new:    .../data/raw/session_YYYY-MM-DD/<skill-id>/<run-id>/
      B) legacy: .../data/raw/<run-id>/
    """
    p = run_dir.resolve()
    parts = p.parts

    try:
        idx_raw = parts.index("raw")  ### TODO: raw -> "demonstration"
    except ValueError as e:
        raise ValueError(f"Kein 'raw' im Pfad gefunden: {p}") from e

    data_root = _find_data_root_from_path(p)

    # New layout detection: raw/session_*/skill/run
    # Need at least: raw + session + skill + run
    if len(parts) >= idx_raw + 4:
        candidate_session = parts[idx_raw + 1]
        if candidate_session.startswith("session_"):
            session_id = candidate_session
            skill_id = parts[idx_raw + 2]
            run_id = parts[idx_raw + 3]
            return build_run_layout(
                data_root=data_root,
                session_id=session_id,
                skill_id=skill_id,
                run_id=run_id,
                ensure_dirs=True,
                raw_run_dir_override=p,  # raw is already correct here
            )

    # Legacy: raw/<run-id>
    run_id = p.name
    session_id = _legacy_session_from_run_id(run_id)
    skill_id = "skill_legacy"

    return build_run_layout(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
        run_id=run_id,
        ensure_dirs=True,
        raw_run_dir_override=p,  # raw stays legacy
    )
