"""Run skill-specific grid searches for DMP hyperparameters."""

import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
import io
from itertools import product
import json
from pathlib import Path
import tempfile
from typing import Any

import pandas as pd
import yaml

from src.foosball_skill_sequencing.posthoc_processing.modeling.DMPs.fit_dmp_single import (
    fit_single_dmp,
)

# Repository and output paths.
REPO_ROOT = Path(__file__).resolve().parents[3]
DMP_CONFIG_PATH = REPO_ROOT / "configs" / "posthoc_processing" / "dmp_params.yaml"
AUXILIARY_DIRNAME = "_auxiliary"
GRID_SEARCH_DIRNAME = "dmp_grid_search"

# Skill-specific DMP search space.
NUM_RBFS_GRID = [10, 25, 50, 75, 100, 150, 200, 250, 500, 1000]
GAIN_SCALE_GRID = [2.5, 5.0, 10.0, 25.0]
TAU_SCALE_GRID = [1.0]
WEIGHT_SCALE_GRID = [1.0]
KERNEL_GRID = ["gaussian"]

PER_RUN_RESULTS_FILENAME = "grid_results_per_run.csv"
AGGREGATE_RESULTS_FILENAME = "skill_grid_aggregate.csv"

# Mapping from logging notation to canonical dataset rod prefixes.
BAR_TO_PREFIX = {
    "B1": "bar_1_b",
    "B2": "bar_2_b",
    "B3": "bar_3_b",
    "B5": "bar_5_b",
}


@dataclass(frozen=True)
class RunInput:
    """Describe one segmented trajectory used during grid search."""

    session_id: str
    skill_id: str
    run_id: str
    segmented_csv: Path


@dataclass(frozen=True)
class GridCandidate:
    """Describe one DMP hyperparameter combination."""

    num_rbfs: int
    gain_scale: float
    tau_scale: float
    weight_scale: float
    kernel: str

    @property
    def candidate_id(self) -> str:
        """Return a deterministic identifier for the candidate."""
        return (
            f"rbf{_fmt(self.num_rbfs)}_"
            f"gain{_fmt(self.gain_scale)}_"
            f"tau{_fmt(self.tau_scale)}_"
            f"ws{_fmt(self.weight_scale)}_"
            f"{self.kernel}"
        )


def _fmt(value: Any) -> str:
    """Convert a value into a file-name-safe identifier."""
    return str(value).replace(".", "p").replace("-", "m")


def _normalise_skill_id(value: str) -> str:
    """Convert a numeric or canonical skill identifier into ``skill_XXX``."""
    text = str(value).strip()
    if text.startswith("skill_"):
        text = text[len("skill_"):]
    try:
        number = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid skill identifier: {value!r}") from exc
    return f"skill_{number:03d}"


def _atomic_write_csv(dataframe: pd.DataFrame, path: Path) -> None:
    """Write a CSV atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    dataframe.to_csv(temporary_path, index=False)
    temporary_path.replace(path)


def _atomic_write_yaml(payload: dict[str, Any], path: Path) -> None:
    """Write a YAML document atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(payload,file,sort_keys=False,allow_unicode=True,width=10_000,)

    temporary_path.replace(path)


def _skill_logging_path(*, data_root: Path, session_id: str, skill_id: str) -> Path:
    """Return the canonical in-session logging path of one skill."""
    return (Path(data_root) / "demonstration" / session_id / "in_session_logging" / f"{skill_id}_logging_file.json")


def _normalise_bar_values(value: Any) -> list[str]:
    """Normalize ``bar_used`` from strings or explicit lists."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            for bar in _normalise_bar_values(item):
                if bar not in result:
                    result.append(bar)
        return result
    text = str(value).strip()
    if not text:
        return []
    result = []
    for part in text.replace(";", ",").split(","):
        bar = part.strip().upper()
        if bar and bar not in result:
            result.append(bar)
    return result


def read_relevant_rod(*, data_root: Path, session_id: str, skill_id: str) -> str:
    """
    Read the relevant rod from ``skill.bar_used`` in the skill logging file.

    Exactly one supported rod must be specified for the current DMP model.
    """
    logging_path = _skill_logging_path(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
    )
    if not logging_path.is_file():
        raise FileNotFoundError(f"Skill logging file not found: {logging_path}")
    logging = json.loads(logging_path.read_text(encoding="utf-8"))
    skill = logging.get("skill")
    if not isinstance(skill, dict):
        raise KeyError(f"Missing 'skill' object in logging file: {logging_path}")
    if "bar_used" not in skill:
        raise KeyError(f"Missing 'skill.bar_used' in logging file: {logging_path}")
    bars = _normalise_bar_values(skill["bar_used"])
    if len(bars) != 1:
        raise ValueError(f"The current DMP implementation expects exactly one relevant rod for {session_id}/{skill_id}, but skill.bar_used contains: {bars!r}")
    bar = bars[0]
    if bar not in BAR_TO_PREFIX:
        raise ValueError(f"Unsupported bar identifier {bar!r} in {logging_path}. Expected one of {sorted(BAR_TO_PREFIX)}.")
    return BAR_TO_PREFIX[bar]


def _segmented_skill_dir(*, data_root: Path, session_id: str, skill_id: str) -> Path:
    """Return the segmented-data directory of one skill."""
    return Path(data_root) / "derived" / session_id / "segmented" / skill_id


def discover_runs(*, data_root: Path, session_id: str, skill_id: str) -> list[RunInput]:
    """Discover all segmented runs available for one skill."""
    skill_dir = _segmented_skill_dir(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
    )
    if not skill_dir.is_dir():
        raise FileNotFoundError(f"Segmented skill directory not found: {skill_dir}")
    runs = []
    for run_dir in sorted(skill_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        run_id = run_dir.name
        segmented_csv = run_dir / f"{run_id}_segmented.csv"
        if not segmented_csv.is_file():
            continue
        runs.append(RunInput(session_id=session_id,skill_id=skill_id,run_id=run_id,segmented_csv=segmented_csv,))

    if not runs:
        raise RuntimeError(f"No segmented runs found for {session_id}/{skill_id}.")
    return runs


def discover_skills(*, data_root: Path, session_id: str) -> list[str]:
    """Discover all skills containing segmented trajectories."""
    segmented_root = Path(data_root) / "derived" / session_id / "segmented"
    if not segmented_root.is_dir():
        raise FileNotFoundError(f"Segmented session directory not found: {segmented_root}")
    return [path.name for path in sorted(segmented_root.glob("skill_*")) if path.is_dir() ]


def build_grid() -> list[GridCandidate]:
    """Build the complete Cartesian DMP parameter grid."""
    return [
        GridCandidate(
            num_rbfs=int(num_rbfs),
            gain_scale=float(gain_scale),
            tau_scale=float(tau_scale),
            weight_scale=float(weight_scale),
            kernel=str(kernel),
        )
        for num_rbfs, gain_scale, tau_scale, weight_scale, kernel in product(
            NUM_RBFS_GRID,
            GAIN_SCALE_GRID,
            TAU_SCALE_GRID,
            WEIGHT_SCALE_GRID,
            KERNEL_GRID,
        )
    ]


def _grid_search_root(data_root: Path) -> Path:
    """Return the auxiliary grid-search directory excluded from the final dataset."""
    return Path(data_root) / AUXILIARY_DIRNAME / GRID_SEARCH_DIRNAME


def _skill_output_dir(*, data_root: Path, session_id: str, skill_id: str) -> Path:
    """Return the auxiliary output directory of one skill."""
    return _grid_search_root(data_root) / session_id / skill_id


def _fit_candidate(
    *,
    run: RunInput,
    rod: str,
    candidate: GridCandidate,
    verbose_fit: bool,
) -> dict[str, Any]:
    """Evaluate one DMP candidate on one segmented trajectory."""
    row = {
        "session_id": run.session_id,
        "skill_id": run.skill_id,
        "run_id": run.run_id,
        "rod": rod,
        "candidate_id": candidate.candidate_id,
        "num_rbfs": candidate.num_rbfs,
        "gain_scale": candidate.gain_scale,
        "tau_scale": candidate.tau_scale,
        "weight_scale": candidate.weight_scale,
        "kernel": candidate.kernel,
        "success": False,
        "score_mean_nrmse": None,
        "translation_nrmse": None,
        "rotation_nrmse": None,
        "translation_rmse": None,
        "rotation_rmse": None,
        "translation_mae": None,
        "rotation_mae": None,
        "error": None,
    }
    try:
        with tempfile.TemporaryDirectory(prefix="dmp_grid_") as temporary_dir:
            fit_kwargs = {
                "input_csv": run.segmented_csv,
                "output_dir": Path(temporary_dir),
                "skill": run.skill_id,
                "bar_prefix": rod,
                "num_rbfs": candidate.num_rbfs,
                "kernel": candidate.kernel,
                "gain_scale": candidate.gain_scale,
                "tau_scale": candidate.tau_scale,
                "weight_scale": candidate.weight_scale,
                "make_plot": False,
            }
            if verbose_fit:
                result = fit_single_dmp(**fit_kwargs)
            else:
                output_buffer = io.StringIO()
                with redirect_stdout(output_buffer):
                    result = fit_single_dmp(**fit_kwargs)
        metrics = result["metrics"]
        translation = metrics["translation"]
        rotation = metrics["rotation"]
        row["score_mean_nrmse"] = float(metrics["score_mean_nrmse"])
        row["translation_nrmse"] = float(translation["nrmse"])
        row["rotation_nrmse"] = float(rotation["nrmse"])
        row["translation_rmse"] = float(translation["rmse"])
        row["rotation_rmse"] = float(rotation["rmse"])
        row["translation_mae"] = float(translation["mae"])
        row["rotation_mae"] = float(rotation["mae"])
        row["success"] = True
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _load_existing_results(path: Path) -> pd.DataFrame:
    """Load previously computed grid results when available."""
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def _successful_result_keys(dataframe: pd.DataFrame) -> set[tuple[str, str]]:
    """Return successful ``(run_id, candidate_id)`` result keys."""
    if dataframe.empty:
        return set()
    required = {"run_id", "candidate_id", "success"}
    if not required.issubset(dataframe.columns):
        return set()
    successful = dataframe[dataframe["success"].astype(str).str.lower().isin({"true", "1"})]
    return {(str(row["run_id"]), str(row["candidate_id"])) for _, row in successful.iterrows() }


def _replace_result_row(
    dataframe: pd.DataFrame,
    row: dict[str, Any],
) -> pd.DataFrame:
    """Replace a previous result for the same run/candidate pair."""
    if dataframe.empty:
        return pd.DataFrame([row])
    mask = (dataframe["run_id"].astype(str).eq(str(row["run_id"])) & dataframe["candidate_id"].astype(str).eq(str(row["candidate_id"])) )
    dataframe = dataframe.loc[~mask].copy()

    return pd.concat([dataframe, pd.DataFrame([row])], ignore_index=True)


def aggregate_results(
    results: pd.DataFrame,
    *,
    expected_runs: int,
) -> pd.DataFrame:
    """
    Aggregate candidate performance across all runs of one skill.

    A candidate is eligible only if it fitted successfully on every segmented
    run. Selection is based primarily on the median ``score_mean_nrmse``.
    """
    if results.empty:
        raise ValueError("Cannot aggregate empty grid-search results.")
    parameter_columns = [
        "candidate_id",
        "num_rbfs",
        "gain_scale",
        "tau_scale",
        "weight_scale",
        "kernel",
    ]
    rows = []
    for values, group in results.groupby(parameter_columns,sort=False,dropna=False,):
        (
            candidate_id,
            num_rbfs,
            gain_scale,
            tau_scale,
            weight_scale,
            kernel,
        ) = values
        successful = group[group["success"].astype(str).str.lower().isin({"true", "1"})]
        successful = successful.drop_duplicates(subset=["run_id"], keep="last")
        n_success = int(len(successful))
        eligible = n_success == expected_runs
        row = {
            "candidate_id": candidate_id,
            "num_rbfs": int(num_rbfs),
            "gain_scale": float(gain_scale),
            "tau_scale": float(tau_scale),
            "weight_scale": float(weight_scale),
            "kernel": str(kernel),
            "n_runs_total": int(expected_runs),
            "n_success": n_success,
            "eligible": eligible,
            "median_score_mean_nrmse": None,
            "mean_score_mean_nrmse": None,
            "std_score_mean_nrmse": None,
            "median_translation_nrmse": None,
            "median_rotation_nrmse": None,
            "max_score_mean_nrmse": None,
        }
        if n_success > 0:
            row["median_score_mean_nrmse"] = float(successful["score_mean_nrmse"].median())
            row["mean_score_mean_nrmse"] = float(successful["score_mean_nrmse"].mean())
            row["std_score_mean_nrmse"] = float(successful["score_mean_nrmse"].std(ddof=0))
            row["median_translation_nrmse"] = float(successful["translation_nrmse"].median())
            row["median_rotation_nrmse"] = float(successful["rotation_nrmse"].median())
            row["max_score_mean_nrmse"] = float(successful["score_mean_nrmse"].max())
        rows.append(row)
    aggregate = pd.DataFrame(rows)
    aggregate = aggregate.sort_values(
        by=[
            "eligible",
            "median_score_mean_nrmse",
            "num_rbfs",
            "gain_scale",
            "tau_scale",
            "weight_scale",
            "kernel",
        ],
        ascending=[False, True, True, True, True, True, True],
        na_position="last",
    ).reset_index(drop=True)
    return aggregate


def select_best_candidate(aggregate: pd.DataFrame) -> pd.Series:
    """Select the best candidate that succeeded on all skill runs."""
    eligible = aggregate[aggregate["eligible"].astype(bool)]
    if eligible.empty:
        raise RuntimeError("No DMP candidate succeeded on all runs.")
    return eligible.iloc[0]


def _load_dmp_config() -> dict[str, Any]:
    """Load the canonical DMP parameter configuration."""
    if not DMP_CONFIG_PATH.is_file():
        return {}
    with DMP_CONFIG_PATH.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file)
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ValueError(f"DMP configuration must contain a YAML mapping: {DMP_CONFIG_PATH}")
    return payload


def _sort_dmp_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the DMP configuration in deterministic session/skill order."""
    result = {}
    for session_id in sorted(payload):
        session = payload[session_id]
        if not isinstance(session, dict):
            result[session_id] = session
            continue
        result[session_id] = {
            skill_id: session[skill_id]
            for skill_id in sorted(session)
        }
    return result


def update_dmp_config(
    *,
    session_id: str,
    skill_id: str,
    selected: pd.Series,
) -> Path:
    """Store the selected skill-specific DMP parameters in the canonical config."""
    payload = _load_dmp_config()
    session = payload.setdefault(session_id, {})
    if not isinstance(session, dict):
        raise ValueError(f"Invalid existing session entry in {DMP_CONFIG_PATH}: {session_id}")
    session[skill_id] = {
        "num_rbfs": int(selected["num_rbfs"]),
        "gain_scale": float(selected["gain_scale"]),
        "tau_scale": float(selected["tau_scale"]),
        "weight_scale": float(selected["weight_scale"]),
        "kernel": str(selected["kernel"]),
    }
    payload = _sort_dmp_config(payload)
    _atomic_write_yaml(payload, DMP_CONFIG_PATH)
    return DMP_CONFIG_PATH


def run_skill_grid_search(
    *,
    data_root: Path,
    session_id: str,
    skill_id: str,
    verbose_fit: bool = False,
    restart: bool = False,
) -> dict[str, Any]:
    """Run and aggregate the complete DMP grid search for one skill."""
    rod = read_relevant_rod(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
    )
    runs = discover_runs(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
    )
    candidates = build_grid()
    output_dir = _skill_output_dir(
        data_root=data_root,
        session_id=session_id,
        skill_id=skill_id,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = output_dir / PER_RUN_RESULTS_FILENAME
    aggregate_path = output_dir / AGGREGATE_RESULTS_FILENAME
    if restart:
        per_run_path.unlink(missing_ok=True)
        aggregate_path.unlink(missing_ok=True)
    results = _load_existing_results(per_run_path)
    successful_keys = _successful_result_keys(results)
    total_fits = len(runs) * len(candidates)
    completed_successfully = len(successful_keys)
    print()
    print("=" * 90)
    print(f"DMP GRID SEARCH: {session_id} / {skill_id}")
    print("=" * 90)
    print(f"Rod from skill logging: {rod}")
    print(f"Runs:                   {len(runs)}")
    print(f"Candidates:             {len(candidates)}")
    print(f"Total fits:             {total_fits}")
    if completed_successfully:
        print(f"Already completed:      {completed_successfully}")
    print(f"Auxiliary output:        {output_dir}")
    print()
    progress = 0
    for candidate_index, candidate in enumerate(candidates, start=1):
        print(f"[CANDIDATE {candidate_index:02d}/{len(candidates):02d}] {candidate.candidate_id}")
        for run in runs:
            progress += 1
            key = (run.run_id, candidate.candidate_id)
            if key in successful_keys:
                print(f"  [{progress:04d}/{total_fits:04d}] {run.run_id} -> SKIP")
                continue
            print(f"  [{progress:04d}/{total_fits:04d}] {run.run_id}",end="",flush=True,)

            row = _fit_candidate(
                run=run,
                rod=rod,
                candidate=candidate,
                verbose_fit=verbose_fit,
            )
            results = _replace_result_row(results, row)
            results = results.sort_values(by=["candidate_id", "run_id"]).reset_index(drop=True)

            # Persist each result so interrupted searches can be resumed.
            _atomic_write_csv(results, per_run_path)
            if row["success"]:
                successful_keys.add(key)
                print(f" -> score={row['score_mean_nrmse']:.6f}")
            else:
                print(f" -> ERROR: {row['error']}")
    aggregate = aggregate_results(results, expected_runs=len(runs))
    _atomic_write_csv(aggregate, aggregate_path)
    selected = select_best_candidate(aggregate)
    config_path = update_dmp_config(
        session_id=session_id,
        skill_id=skill_id,
        selected=selected,
    )
    print()
    print("-" * 90)
    print(f"SELECTED DMP PARAMETERS: {skill_id}")
    print("-" * 90)
    print(f"Rod:          {rod}")
    print(f"num_rbfs:     {int(selected['num_rbfs'])}")
    print(f"gain_scale:   {float(selected['gain_scale'])}")
    print(f"tau_scale:    {float(selected['tau_scale'])}")
    print(f"weight_scale: {float(selected['weight_scale'])}")
    print(f"kernel:       {selected['kernel']}")
    print(f"median score: {float(selected['median_score_mean_nrmse']):.6f}")
    print()
    print(f"Config updated: {config_path}")
    print(f"Grid results:   {per_run_path}")
    print(f"Grid aggregate: {aggregate_path}")
    return {
        "session_id": session_id,
        "skill_id": skill_id,
        "rod": rod,
        "num_rbfs": int(selected["num_rbfs"]),
        "gain_scale": float(selected["gain_scale"]),
        "tau_scale": float(selected["tau_scale"]),
        "weight_scale": float(selected["weight_scale"]),
        "kernel": str(selected["kernel"]),
        "median_score_mean_nrmse": float(selected["median_score_mean_nrmse"]),
    }


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=("Run skill-specific DMP hyperparameter grid searches over segmented demonstration trajectories."))
    
    parser.add_argument("data_root",type=Path,help="Dataset root directory.",)
    parser.add_argument("--session",required=True,help="Session identifier, e.g. session-01_2026-08-24.",)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--skill",nargs="+",help="One or more skill identifiers, e.g. --skill 004 007 009.",)
    selection.add_argument("--all-skills",action="store_true",help=("Run the grid search for every skill with segmented data in the selected session."),)
    parser.add_argument("--verbose-fits",action="store_true",help="Show console output produced by each fit_single_dmp() call.",)
    parser.add_argument("--restart",action="store_true",help=("Discard existing auxiliary grid-search results and start the selected skill search from scratch."),)

    return parser.parse_args()


def main() -> None:
    """Run the requested DMP grid searches."""
    args = _parse_args()
    data_root = args.data_root.expanduser().resolve()
    session_id = str(args.session)
    if args.all_skills:
        skill_ids = discover_skills(data_root=data_root,session_id=session_id,)
    else:
        skill_ids = [_normalise_skill_id(value) for value in args.skill]
    if not skill_ids:
        raise RuntimeError("No skills selected for DMP grid search.")
    print(f"Dataset: {data_root}")
    print(f"Repository: {REPO_ROOT}")
    print(f"Session: {session_id}")
    print("Skills: " + ", ".join(skill_ids))
    print(f"Canonical DMP config: {DMP_CONFIG_PATH}")
    print(f"Grid size per skill: {len(build_grid())}")
    selected_configs = []
    for skill_id in skill_ids:
        selected = run_skill_grid_search(
            data_root=data_root,
            session_id=session_id,
            skill_id=skill_id,
            verbose_fit=bool(args.verbose_fits),
            restart=bool(args.restart),
        )
        selected_configs.append(selected)
    print()
    print("=" * 90)
    print("DMP GRID SEARCH COMPLETED")
    print("=" * 90)
    for config in selected_configs:
        print(
            f"{config['skill_id']}: "
            f"rod={config['rod']}, "
            f"rbfs={config['num_rbfs']}, "
            f"gain={config['gain_scale']}, "
            f"tau={config['tau_scale']}, "
            f"weight_scale={config['weight_scale']}, "
            f"kernel={config['kernel']}, "
            f"median_score={config['median_score_mean_nrmse']:.6f}"
        )


if __name__ == "__main__":
    main()