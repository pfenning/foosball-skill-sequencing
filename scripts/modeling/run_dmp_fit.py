import argparse
import itertools
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import yaml

from src.foosball_skill_sequencing.modeling.DMPs.fit_dmp_single import fit_single_dmp, yaml_safe


# ============================================================
# Grid manuell anpassen
# ============================================================

#     "n_basis": [10, 25, 50, 75, 100, 150, 200, 250],
#     "gain_scale": [2.5, 5.0, 10.0, 25.0, 50.0, 75.0],

DEFAULT_GRID = {
    "num_rbfs": [10, 25, 50, 75, 100, 150, 200, 250, 500, 1000],
    "gain_scale": [2.5, 5.0, 10.0, 25.0],
    "tau_scale": [1.0],
    "weight_scale": [1.0],
    "kernel": ["gaussian"],
}

DT = 1.0 / 250.0

MAKE_GRID_PLOTS = False
MAKE_FINAL_PLOTS = True

EPS = 1e-12


# ============================================================
# Hilfsfunktionen
# ============================================================

def write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            yaml_safe(data),
            f,
            sort_keys=False,
            allow_unicode=True,
        )


def iter_grid(grid: Dict[str, Iterable[Any]]) -> List[Dict[str, Any]]:
    keys = ["num_rbfs", "gain_scale", "tau_scale", "weight_scale", "kernel"]

    for key in keys:
        if key not in grid:
            raise ValueError(f"GRID enthält '{key}' nicht.")
        values = list(grid[key])
        if not values:
            raise ValueError(f"GRID['{key}'] ist leer.")
        grid[key] = values

    configs = []

    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = dict(zip(keys, values))
        configs.append({
            "num_rbfs": int(cfg["num_rbfs"]),
            "gain_scale": float(cfg["gain_scale"]),
            "tau_scale": float(cfg["tau_scale"]),
            "weight_scale": float(cfg["weight_scale"]),
            "kernel": str(cfg["kernel"]),
        })

    return configs


def candidate_id(cfg: Dict[str, Any]) -> str:
    def fmt(x: Any) -> str:
        return str(x).replace(".", "p").replace("-", "m")

    return (
        f"rbf{fmt(cfg['num_rbfs'])}_"
        f"gain{fmt(cfg['gain_scale'])}_"
        f"tau{fmt(cfg['tau_scale'])}_"
        f"ws{fmt(cfg['weight_scale'])}_"
        f"{cfg['kernel']}"
    )


def run_name(csv_path: Path) -> str:
    return csv_path.stem


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    scale = float(np.ptp(y_true))
    if scale <= EPS:
        scale = 1.0

    return float(rmse / scale)


def read_rollout_scores(rollout_csv: Path) -> Dict[str, float]:
    df = pd.read_csv(rollout_csv, sep=",", decimal=".")

    required = [
        "input_translation_m",
        "rollout_translation_m",
        "input_rotation_rad",
        "rollout_rotation_rad",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Rollout-CSV enthält nicht alle erwarteten Spalten: {missing}")

    input_translation = df["input_translation_m"].to_numpy(dtype=np.float64)
    rollout_translation = df["rollout_translation_m"].to_numpy(dtype=np.float64)

    input_rotation = df["input_rotation_rad"].to_numpy(dtype=np.float64)
    rollout_rotation = df["rollout_rotation_rad"].to_numpy(dtype=np.float64)

    nrmse_translation = compute_nrmse(input_translation, rollout_translation)
    nrmse_rotation = compute_nrmse(input_rotation, rollout_rotation)

    return {
        "nrmse_translation": nrmse_translation,
        "nrmse_rotation": nrmse_rotation,
        "score_mean_nrmse": float(np.mean([nrmse_translation, nrmse_rotation])),
    }


def config_from_row(row: pd.Series | Dict[str, Any]) -> Dict[str, Any]:
    return {
        "num_rbfs": int(row["num_rbfs"]),
        "gain_scale": float(row["gain_scale"]),
        "tau_scale": float(row["tau_scale"]),
        "weight_scale": float(row["weight_scale"]),
        "kernel": str(row["kernel"]),
    }


# ============================================================
# 1) Grid-Search pro Skill
# ============================================================

def run_grid_for_skill(
    skill_dir: Path,
    skill_grid_dir: Path,
    configs: List[Dict[str, Any]],
) -> pd.DataFrame:
    skill = skill_dir.name
    csv_files = sorted(skill_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"Keine CSV-Dateien in {skill_dir}")

    rows = []

    print(f"\n[INFO] Skill: {skill}")
    print(f"[INFO] Runs: {len(csv_files)}")
    print(f"[INFO] Grid-Kandidaten: {len(configs)}")

    for csv_path in csv_files:
        current_run = run_name(csv_path)

        print(f"[INFO] Grid-Run: {skill}/{current_run}")

        for cfg in configs:
            cid = candidate_id(cfg)
            candidate_dir = skill_grid_dir / f"{current_run}_grid" / cid

            row = {
                "skill": skill,
                "run": current_run,
                "csv": str(csv_path),
                "candidate_id": cid,
                "num_rbfs": cfg["num_rbfs"],
                "gain_scale": cfg["gain_scale"],
                "tau_scale": cfg["tau_scale"],
                "weight_scale": cfg["weight_scale"],
                "kernel": cfg["kernel"],
                "output_dir": str(candidate_dir),
            }

            try:
                metadata = fit_single_dmp(
                    input_csv=csv_path,
                    output_dir=candidate_dir,
                    skill=skill,
                    dt=DT,
                    num_rbfs=cfg["num_rbfs"],
                    kernel=cfg["kernel"],
                    gain_scale=cfg["gain_scale"],
                    tau_scale=cfg["tau_scale"],
                    weight_scale=cfg["weight_scale"],
                    make_plot=MAKE_GRID_PLOTS,
                )

                scores = read_rollout_scores(candidate_dir / "dmp_rollout.csv")

                row["failed"] = False

                row["rmse_translation_m"] = metadata["metrics"]["translation"]["rmse"]
                row["mae_translation_m"] = metadata["metrics"]["translation"]["mae"]
                row["rmse_rotation_rad"] = metadata["metrics"]["rotation"]["rmse"]
                row["mae_rotation_rad"] = metadata["metrics"]["rotation"]["mae"]

                row["nrmse_translation"] = scores["nrmse_translation"]
                row["nrmse_rotation"] = scores["nrmse_rotation"]
                row["score_mean_nrmse"] = scores["score_mean_nrmse"]

                row["bar_prefix"] = metadata["bar_prefix"]
                row["rotation_offset_applied"] = metadata["rotation_offset"]["applied"]
                row["rotation_offset_deg"] = metadata["rotation_offset"]["offset_deg"]

            except Exception as exc:
                row["failed"] = True
                row["rmse_translation_m"] = np.nan
                row["mae_translation_m"] = np.nan
                row["rmse_rotation_rad"] = np.nan
                row["mae_rotation_rad"] = np.nan
                row["nrmse_translation"] = np.nan
                row["nrmse_rotation"] = np.nan
                row["score_mean_nrmse"] = np.nan
                row["error"] = f"{type(exc).__name__}: {exc}"

                candidate_dir.mkdir(parents=True, exist_ok=True)

                write_yaml(
                    candidate_dir / "failed.yaml",
                    {
                        "skill": skill,
                        "run": current_run,
                        "csv": str(csv_path),
                        "candidate_id": cid,
                        "config": cfg,
                        "error": row["error"],
                    },
                )

                print(f"[ERROR] {skill}/{current_run}/{cid}: {row['error']}")

            rows.append(row)

    df = pd.DataFrame(rows)

    numeric_cols = [
        "num_rbfs",
        "gain_scale",
        "tau_scale",
        "weight_scale",
        "rmse_translation_m",
        "mae_translation_m",
        "rmse_rotation_rad",
        "mae_rotation_rad",
        "nrmse_translation",
        "nrmse_rotation",
        "score_mean_nrmse",
        "rotation_offset_deg",
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values(
        by=["failed", "score_mean_nrmse", "num_rbfs", "gain_scale"],
        ascending=[True, True, True, True],
        na_position="last",
    )

    skill_grid_dir.mkdir(parents=True, exist_ok=True)

    ranking_csv = skill_grid_dir / "grid_ranking_all_runs.csv"
    df.to_csv(ranking_csv, sep=",", decimal=".", index=False)

    return df


# ============================================================
# 2) Eine Parametereinstellung pro Skill wählen
# ============================================================

def select_skill_config(
    skill: str,
    grid_df: pd.DataFrame,
    skill_grid_dir: Path,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    group_cols = [
        "candidate_id",
        "num_rbfs",
        "gain_scale",
        "tau_scale",
        "weight_scale",
        "kernel",
    ]

    expected_runs = set(grid_df["run"].unique())
    successful = grid_df[grid_df["failed"] == False].copy()  # noqa: E712

    if successful.empty:
        raise RuntimeError(f"Für Skill {skill} ist kein Grid-Kandidat erfolgreich.")

    records = []

    for keys, group in successful.groupby(group_cols, dropna=False):
        candidate, num_rbfs, gain_scale, tau_scale, weight_scale, kernel = keys

        candidate_runs = set(group["run"].unique())

        # Kandidat muss für jeden Run dieses Skills erfolgreich sein.
        if candidate_runs != expected_runs:
            continue

        records.append({
            "skill": skill,
            "candidate_id": candidate,
            "num_rbfs": int(num_rbfs),
            "gain_scale": float(gain_scale),
            "tau_scale": float(tau_scale),
            "weight_scale": float(weight_scale),
            "kernel": str(kernel),
            "median_score_mean_nrmse": float(group["score_mean_nrmse"].median()),
        })

    if not records:
        raise RuntimeError(f"Für Skill {skill} war kein Kandidat auf allen Runs erfolgreich.")

    agg = pd.DataFrame(records)

    agg = agg.sort_values(
        by=[
            "median_score_mean_nrmse",
            "num_rbfs",
            "gain_scale",
        ],
        ascending=[True, True, True],
    )

    selected = agg.iloc[0].to_dict()
    selected_cfg = config_from_row(selected)

    aggregate_csv = skill_grid_dir / "skill_grid_aggregate.csv"
    selected_yaml = skill_grid_dir / "selected_skill_config.yaml"

    agg.to_csv(aggregate_csv, sep=",", decimal=".", index=False)

    write_yaml(
        selected_yaml,
        {
            "skill": skill,
            "selection_rule": {
                "valid_candidate": "candidate must be successful for every run of the skill",
                "primary_metric": "median_score_mean_nrmse",
                "tie_breakers": ["num_rbfs", "gain_scale"],
            },
            "selected_candidate_id": selected["candidate_id"],
            "selected_config": selected_cfg,
            "selected_metrics": selected,
            "aggregate_csv": str(aggregate_csv),
        },
    )

    # print(f"[OK] Skill-Auswahl: {skill}")
    # print(f"[OK] selected: {selected['candidate_id']}")
    # print(f"[OK] median_score_mean_nrmse: {selected['median_score_mean_nrmse']}")

    return selected_cfg, agg


# ============================================================
# 3) Finaler Re-Fit pro Skill mit genau einer Parametereinstellung
# ============================================================

def fit_final_skill(
    skill_dir: Path,
    output_skill_dir: Path,
    selected_cfg: Dict[str, Any],
) -> pd.DataFrame:
    skill = skill_dir.name
    csv_files = sorted(skill_dir.glob("*.csv"))

    rows = []

    output_skill_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Finaler Fit: {skill}")
    print(f"[INFO] Gewählte Config: {selected_cfg}")

    for csv_path in csv_files:
        current_run = run_name(csv_path)
        final_run_dir = output_skill_dir / current_run

        row = {
            "skill": skill,
            "run": current_run,
            "csv": str(csv_path),
            "output_dir": str(final_run_dir),
            "num_rbfs": selected_cfg["num_rbfs"],
            "gain_scale": selected_cfg["gain_scale"],
            "tau_scale": selected_cfg["tau_scale"],
            "weight_scale": selected_cfg["weight_scale"],
            "kernel": selected_cfg["kernel"],
        }

        try:
            metadata = fit_single_dmp(
                input_csv=csv_path,
                output_dir=final_run_dir,
                skill=skill,
                dt=DT,
                num_rbfs=selected_cfg["num_rbfs"],
                kernel=selected_cfg["kernel"],
                gain_scale=selected_cfg["gain_scale"],
                tau_scale=selected_cfg["tau_scale"],
                weight_scale=selected_cfg["weight_scale"],
                make_plot=MAKE_FINAL_PLOTS,
            )

            scores = read_rollout_scores(final_run_dir / "dmp_rollout.csv")

            row["failed"] = False
            row["rmse_translation_m"] = metadata["metrics"]["translation"]["rmse"]
            row["mae_translation_m"] = metadata["metrics"]["translation"]["mae"]
            row["rmse_rotation_rad"] = metadata["metrics"]["rotation"]["rmse"]
            row["mae_rotation_rad"] = metadata["metrics"]["rotation"]["mae"]
            row["nrmse_translation"] = scores["nrmse_translation"]
            row["nrmse_rotation"] = scores["nrmse_rotation"]
            row["score_mean_nrmse"] = scores["score_mean_nrmse"]
            row["bar_prefix"] = metadata["bar_prefix"]
            row["rotation_offset_applied"] = metadata["rotation_offset"]["applied"]
            row["rotation_offset_deg"] = metadata["rotation_offset"]["offset_deg"]

        except Exception as exc:
            row["failed"] = True
            row["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] Finaler Fit fehlgeschlagen: {skill}/{current_run}: {row['error']}")

        rows.append(row)

    final_df = pd.DataFrame(rows)

    final_summary_csv = output_skill_dir / "final_fits_summary.csv"
    final_df.to_csv(final_summary_csv, sep=",", decimal=".", index=False)

    write_yaml(
        output_skill_dir / "final_skill_summary.yaml",
        {
            "skill": skill,
            "selected_config": selected_cfg,
            "n_runs": int(len(csv_files)),
            "n_failed": int(final_df["failed"].sum()),
            "summary_csv": str(final_summary_csv),
        },
    )

    return final_df


# ============================================================
# Pipeline
# ============================================================

def run_pipeline(
    input_root: str | Path,
    grid_root: str | Path,
    output_root: str | Path,
    grid: Dict[str, Iterable[Any]] = DEFAULT_GRID,
) -> Dict[str, Any]:
    input_root = Path(input_root).resolve()
    grid_root = Path(grid_root).resolve()
    output_root = Path(output_root).resolve()

    grid_root.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)

    configs = iter_grid(dict(grid))

    skill_dirs = sorted([p for p in input_root.glob("skill_*") if p.is_dir()])

    if not skill_dirs:
        raise FileNotFoundError(f"Keine skill_*-Ordner gefunden in: {input_root}")

    all_grid_rows = []
    all_final_rows = []
    selected_configs = {}

    for skill_dir in skill_dirs:
        skill = skill_dir.name

        skill_grid_dir = grid_root / skill
        output_skill_dir = output_root / skill

        try:
            grid_df = run_grid_for_skill(
                skill_dir=skill_dir,
                skill_grid_dir=skill_grid_dir,
                configs=configs,
            )

            all_grid_rows.append(grid_df)

            selected_cfg, aggregate_df = select_skill_config(
                skill=skill,
                grid_df=grid_df,
                skill_grid_dir=skill_grid_dir,
            )

            selected_configs[skill] = selected_cfg

            final_df = fit_final_skill(
                skill_dir=skill_dir,
                output_skill_dir=output_skill_dir,
                selected_cfg=selected_cfg,
            )

            all_final_rows.append(final_df)

        except Exception as exc:
            print(f"[ERROR] Skill übersprungen: {skill}: {type(exc).__name__}: {exc}")

            write_yaml(
                skill_grid_dir / "skill_failed.yaml",
                {
                    "skill": skill,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )

    if all_grid_rows:
        all_grid_df = pd.concat(all_grid_rows, ignore_index=True)
    else:
        all_grid_df = pd.DataFrame()

    if all_final_rows:
        all_final_df = pd.concat(all_final_rows, ignore_index=True)
    else:
        all_final_df = pd.DataFrame()

    all_grid_csv = grid_root / "all_grid_results.csv"
    all_final_csv = output_root / "all_final_results.csv"

    all_grid_df.to_csv(all_grid_csv, sep=",", decimal=".", index=False)
    all_final_df.to_csv(all_final_csv, sep=",", decimal=".", index=False)

    write_yaml(
        grid_root / "grid_search_summary.yaml",
        {
            "input_root": str(input_root),
            "grid_root": str(grid_root),
            "output_root": str(output_root),
            "dt_s": float(DT),
            "grid": grid,
            "n_skills": int(len(skill_dirs)),
            "selected_configs_by_skill": selected_configs,
            "all_grid_results_csv": str(all_grid_csv),
        },
    )

    write_yaml(
        output_root / "final_dmp_dataset_summary.yaml",
        {
            "input_root": str(input_root),
            "grid_root": str(grid_root),
            "output_root": str(output_root),
            "dt_s": float(DT),
            "selected_configs_by_skill": selected_configs,
            "all_final_results_csv": str(all_final_csv),
            "note": "Alle Runs eines Skills wurden mit genau einer pro Skill ausgewählten DMP-Parametereinstellung final neu gefittet.",
        },
    )

    print("\n[OK] Pipeline abgeschlossen.")
    print("Grid-Root:", grid_root)
    print("Output-Root:", output_root)

    return {
        "grid_root": str(grid_root),
        "output_root": str(output_root),
        "selected_configs_by_skill": selected_configs,
    }


# ============================================================
# CLI
# ============================================================

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DMP-Grid-Search mit skill-weiter Parameterauswahl und finalem Re-Fit."
    )

    parser.add_argument("input_root", type=str)
    parser.add_argument("grid_root", type=str)
    parser.add_argument("output_root", type=str)

    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    run_pipeline(
        input_root=args.input_root,
        grid_root=args.grid_root,
        output_root=args.output_root,
        grid=DEFAULT_GRID,
    )


if __name__ == "__main__":
    main()




























# # """
# # run_dmp_fit.py
# # --------------
# # Batch-runs DMP hyper-parameter sweeps over all skill folders.
# #
# # Usage
# # -----
# #     python run_dmp_fit.py <input_root> <output_root> [--top-k 3] [--save-all]
# # """
# #
# # import os
# # import glob
# # import argparse
# # from datetime import datetime
# #
# # import numpy as np
# # import yaml
# #
# # from src.foosball_skill_sequencing.modeling.DMPs.fit_dmp_single import fit_single_dmp
# #
# #
# # # ---------------------------------------------------------------------------
# # # Skill → bar mapping
# # # ---------------------------------------------------------------------------
# # BAR_MAP: dict[str, str] = {
# #     "skill_004":  "bar_3_b",
# #     "skill_007":  "bar_3_b",
# #     "skill_0024": "bar_3_b",
# #     "skill_024":  "bar_3_b",
# #     "skill_025":  "bar_3_b",
# #     "skill_027":  "bar_3_b",
# #     "skill_009":  "bar_5_b",
# # }
# # DEFAULT_BAR = "bar_1_b"
# #
# #
# # def _save_yaml(data: dict, path: str) -> None:
# #     with open(path, "w", encoding="utf-8") as f:
# #         yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
# #
# #
# # def run_all_dmps(
# #     input_root:  str,
# #     output_root: str,
# #     top_k:       int  = 3,
# #     save_all:    bool = False,
# # ) -> None:
# #
# #     input_root  = os.path.abspath(input_root)
# #     output_root = os.path.abspath(output_root)
# #     os.makedirs(output_root, exist_ok=True)
# #
# #     summary: dict[str, list] = {}
# #
# #     skill_dirs = sorted(glob.glob(os.path.join(input_root, "skill_*")))
# #     if not skill_dirs:
# #         print(f"[WARN] No skill_* directories found under '{input_root}'")
# #         return
# #
# #     for skill_dir in skill_dirs:
# #         if not os.path.isdir(skill_dir):
# #             continue
# #
# #         skill_name = os.path.basename(skill_dir)
# #         bar_prefix = BAR_MAP.get(skill_name, DEFAULT_BAR)
# #
# #         csv_files = sorted(glob.glob(os.path.join(skill_dir, "*.csv")))
# #         if not csv_files:
# #             print(f"[WARN] No CSVs found in '{skill_dir}'")
# #             continue
# #
# #         print(f"\n{'='*60}")
# #         print(f"[INFO] Skill: {skill_name}  |  bar: {bar_prefix}  |  {len(csv_files)} CSV(s)")
# #         print(f"{'='*60}")
# #
# #         skill_summary: list[dict] = []
# #
# #         for csv_path in csv_files:
# #             csv_name = os.path.splitext(os.path.basename(csv_path))[0]
# #             run_dir  = os.path.join(output_root, skill_name, f"{csv_name}_run")
# #             os.makedirs(run_dir, exist_ok=True)
# #
# #             try:
# #                 top_results, _ = fit_single_dmp(
# #                     csv_path   = csv_path,
# #                     output_dir = run_dir,
# #                     bar_prefix = bar_prefix,
# #                     top_k      = top_k,
# #                     save_all   = save_all,
# #                 )
# #             except Exception as exc:
# #                 print(f"  [ERROR] Failed for '{csv_path}': {exc}")
# #                 continue
# #
# #             entry: dict = {
# #                 "csv":      os.path.basename(csv_path),
# #                 "run_dir":  run_dir,
# #                 "top_fits": [],
# #             }
# #             for rank, res in enumerate(top_results, start=1):
# #                 entry["top_fits"].append({
# #                     "rank":       rank,
# #                     "n_rbf":      int(res["n_rbf"]),
# #                     "gain_scale": float(res["gain_scale"]),
# #                     "tau_scale":  float(res["tau_scale"]),
# #                     "fit_rmse":   [float(v) for v in res["fit_rmse"]],
# #                     "fit_nrmse":  [float(v) for v in res["fit_nrmse"]],
# #                     "mean_nrmse": float(np.mean(res["fit_nrmse"])),
# #                 })
# #             skill_summary.append(entry)
# #
# #         summary[skill_name] = skill_summary
# #
# #     master = {
# #         "meta": {
# #             "timestamp":   datetime.now().isoformat(),
# #             "input_root":  input_root,
# #             "output_root": output_root,
# #             "n_skills":    len(summary),
# #             "top_k":       top_k,
# #             "software":    "Robust_NDPs_IsaacSim",
# #         },
# #         "details": summary,
# #     }
# #
# #     summary_path = os.path.join(output_root, "summary.yaml")
# #     _save_yaml(master, summary_path)
# #
# #     print(f"\n{'='*60}")
# #     print("All DMP sweeps completed.")
# #     print(f"Summary written to: {summary_path}")
# #     print(f"{'='*60}")
# #
# #
# # def _parse_args() -> argparse.Namespace:
# #     parser = argparse.ArgumentParser(
# #         description="Batch DMP hyper-parameter sweep over skill folders.",
# #         formatter_class=argparse.ArgumentDefaultsHelpFormatter,
# #     )
# #     parser.add_argument("input_root",  help="Root folder containing skill_* sub-folders")
# #     parser.add_argument("output_root", help="Root folder for all DMP outputs")
# #     parser.add_argument("--top-k",    type=int,  default=3)
# #     parser.add_argument("--save-all", action="store_true")
# #     return parser.parse_args()
# #
# #
# # if __name__ == "__main__":
# #     args = _parse_args()
# #     run_all_dmps(
# #         input_root  = args.input_root,
# #         output_root = args.output_root,
# #         top_k       = args.top_k,
# #         save_all    = args.save_all,
# #     )
#
#
#
#
#
# """
#
#     - Werden die runs zeitlich normalisiert??  --> DANN pro run ein DMP
#
#     - metadaten müssen deutlich ausführlicher werden
#
# """
#
# #
# # import os
# # import sys
# # import glob
# # import json
# # from datetime import datetime
# #
# # from foosball_skill_sequencing.modeling.DMPs.fit_dmp_single import fit_single_dmp
# #
# #
# # def run_all_dmps(input_root: str, output_root: str):
# #     """Run DMP fitting on all skill folders under input_root."""
# #
# #     bar_map = {
# #         "skill_004": "bar_3_b",
# #         "skill_007": "bar_3_b",
# #         "skill_0024": "bar_3_b",
# #         "skill_024": "bar_3_b",
# #         "skill_025": "bar_3_b",
# #         "skill_027": "bar_3_b",
# #         "skill_009": "bar_5_b",
# #     }
# #
# #     input_root = os.path.abspath(input_root)
# #     output_root = os.path.abspath(output_root)
# #     os.makedirs(output_root, exist_ok=True)
# #
# #     summary = {}
# #
# #     for skill_dir in sorted(glob.glob(os.path.join(input_root, "skill_*"))):
# #         skill_name = os.path.basename(skill_dir)
# #         if not os.path.isdir(skill_dir):
# #             continue
# #
# #         bar_prefix = bar_map.get(skill_name, "bar_1_b")
# #
# #         csv_files = sorted(glob.glob(os.path.join(skill_dir, "*.csv")))
# #         if not csv_files:
# #             print(f"[WARN] No CSVs found in {skill_dir}")
# #             continue
# #
# #         print(f"[INFO] Using {bar_prefix} for {skill_name}")
# #         skill_summary = []
# #
# #         for csv_path in csv_files:
# #             csv_name = os.path.splitext(os.path.basename(csv_path))[0]
# #             run_dir = os.path.join(output_root, skill_name, f"{csv_name}_run")
# #             os.makedirs(run_dir, exist_ok=True)
# #
# #             try:
# #                 meta, rollout_path = fit_single_dmp(csv_path, run_dir, bar_prefix)
# #                 skill_summary.append(meta)
# #             except Exception as e:
# #                 print(f"[ERROR] Failed {csv_path}: {e}")
# #
# #         summary[skill_name] = skill_summary
# #
# #     master_meta = {
# #         "timestamp": datetime.now().isoformat(),
# #         "input_root": input_root,
# #         "output_root": output_root,
# #         "n_skills": len(summary),
# #         "software": "Robust_NDPs_IsaacSim",
# #     }
# #
# #     with open(os.path.join(output_root, "summary.json"), "w") as f:
# #         json.dump({"meta": master_meta, "details": summary}, f, indent=2)
# #
# #     print("\nAll DMP fits completed.")
# #     print(f"Summary written to: {os.path.join(output_root, 'summary.json')}")
# #
# #
# # if __name__ == "__main__":
# #     if len(sys.argv) < 3:
# #         print("Usage: python run_dmp_fit.py <input_root_folder> <output_root_folder>")
# #         sys.exit(1)
# #
# #     input_folder = sys.argv[1]
# #     output_folder = sys.argv[2]
# #     run_all_dmps(input_folder, output_folder)
#
#
#
#
#
#
# import argparse
# import csv
# import glob
# import itertools
# import os
# import platform
# import sys
# from dataclasses import asdict
# from datetime import datetime, timezone
# from typing import Any, Dict, Iterable, List, Optional, Tuple
#
# import numpy as np
# import pandas as pd
# import yaml
#
# from src.foosball_skill_sequencing.modeling.DMPs.fit_dmp_single import (
#     DMPFitConfig,
#     candidate_id,
#     fit_single_dmp,
#     write_yaml,
#     yamlify,
# )
#
#
# BAR_MAP = {
#     "skill_004": "bar_3_b",
#     "skill_007": "bar_3_b",
#     "skill_0024": "bar_3_b",
#     "skill_024": "bar_3_b",
#     "skill_025": "bar_3_b",
#     "skill_027": "bar_3_b",
#     "skill_009": "bar_5_b",
# }
#
# # Default bewusst auf kurze Skill-Segmente abgestimmt.
# DEFAULT_GRID = {
#     "n_basis": [10, 25, 50, 75, 100, 150, 200, 250],
#     "gain_scale": [2.5, 5.0, 10.0, 25.0, 50.0, 75.0],
#     "tau_scale": [1.0],
#     "weight_scale": [1.0],
#     "kernel": ["gaussian"],
# }
#
#
# def utc_now() -> str:
#     return datetime.now(timezone.utc).isoformat()
#
#
# def read_yaml(path: str) -> Dict[str, Any]:
#     with open(path, "r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)
#     return data or {}
#
#
# def parse_int_list(value: str) -> List[int]:
#     return [int(v.strip()) for v in value.split(",") if v.strip()]
#
#
# def parse_float_list(value: str) -> List[float]:
#     return [float(v.strip()) for v in value.split(",") if v.strip()]
#
#
# def parse_str_list(value: str) -> List[str]:
#     return [str(v.strip()) for v in value.split(",") if v.strip()]
#
#
# def load_grid_from_yaml(path: str) -> Dict[str, List[Any]]:
#     grid = read_yaml(path)
#     required = ["n_basis", "gain_scale", "tau_scale", "weight_scale", "kernel"]
#     for key in required:
#         if key not in grid:
#             raise ValueError(f"Grid-YAML enthält '{key}' nicht: {path}")
#         if not isinstance(grid[key], list) or not grid[key]:
#             raise ValueError(f"Grid-YAML-Schlüssel '{key}' muss eine nicht-leere Liste sein.")
#     return grid
#
#
# def iter_configs(grid: Dict[str, Iterable[Any]]) -> List[DMPFitConfig]:
#     configs: List[DMPFitConfig] = []
#     for n_basis, gain_scale, tau_scale, weight_scale, kernel in itertools.product(
#         grid["n_basis"],
#         grid["gain_scale"],
#         grid["tau_scale"],
#         grid["weight_scale"],
#         grid["kernel"],
#     ):
#         configs.append(
#             DMPFitConfig(
#                 n_basis=int(n_basis),
#                 gain_scale=float(gain_scale),
#                 tau_scale=float(tau_scale),
#                 weight_scale=float(weight_scale),
#                 kernel=str(kernel),
#             )
#         )
#     return configs
#
#
# def config_from_row(row: pd.Series | Dict[str, Any]) -> DMPFitConfig:
#     return DMPFitConfig(
#         n_basis=int(row["n_basis"]),
#         kernel=str(row["kernel"]),
#         gain_scale=float(row["gain_scale"]),
#         tau_scale=float(row["tau_scale"]),
#         weight_scale=float(row["weight_scale"]),
#     )
#
#
# def ranking_row(
#     meta: Dict[str, Any],
#     skill_name: str,
#     run_name: str,
#     config: DMPFitConfig,
#     rank: Optional[int] = None,
#     candidate_index: Optional[int] = None,
#     output_dir: Optional[str] = None,
# ) -> Dict[str, Any]:
#     rmse = meta.get("fit_rmse", [np.nan, np.nan])
#     nrmse = meta.get("fit_nrmse", [np.nan, np.nan])
#     mae = meta.get("fit_mae", [np.nan, np.nan])
#     diagnostics = meta.get("diagnostics", {})
#
#     row = {
#         "rank": rank if rank is not None else "",
#         "skill": skill_name,
#         "run": run_name,
#         "source_file": meta.get("source_file"),
#         "candidate_id": meta.get("candidate_id"),
#         "score_mean_nrmse": meta.get("score_mean_nrmse"),
#         "rmse_translation_mm": rmse[0] if len(rmse) > 0 else np.nan,
#         "rmse_rotation_deg": rmse[1] if len(rmse) > 1 else np.nan,
#         "nrmse_translation": nrmse[0] if len(nrmse) > 0 else np.nan,
#         "nrmse_rotation": nrmse[1] if len(nrmse) > 1 else np.nan,
#         "mae_translation_mm": mae[0] if len(mae) > 0 else np.nan,
#         "mae_rotation_deg": mae[1] if len(mae) > 1 else np.nan,
#         "n_basis": config.n_basis,
#         "kernel": config.kernel,
#         "gain_scale": config.gain_scale,
#         "tau_scale": config.tau_scale,
#         "weight_scale": config.weight_scale,
#         "duration_s": meta.get("duration_s"),
#         "dt_mean_s": meta.get("dt_mean_s"),
#         "samples_per_basis": meta.get("samples_per_basis"),
#         "max_abs_weight": diagnostics.get("max_abs_weight"),
#         "mean_abs_weight": diagnostics.get("mean_abs_weight"),
#         "weight_l2_norm": diagnostics.get("weight_l2_norm"),
#         "bar_prefix": meta.get("bar_prefix"),
#         "candidate_index": candidate_index if candidate_index is not None else "",
#         "failed": False,
#     }
#     if output_dir is not None:
#         row["output_dir"] = output_dir
#     return row
#
#
# def failure_row(
#     exc: Exception,
#     skill_name: str,
#     run_name: str,
#     source_file: str,
#     config: DMPFitConfig,
#     candidate_index: int,
#     output_dir: Optional[str] = None,
# ) -> Dict[str, Any]:
#     row = {
#         "rank": "",
#         "skill": skill_name,
#         "run": run_name,
#         "source_file": os.path.basename(source_file),
#         "candidate_id": candidate_id(config),
#         "score_mean_nrmse": np.nan,
#         "rmse_translation_mm": np.nan,
#         "rmse_rotation_deg": np.nan,
#         "nrmse_translation": np.nan,
#         "nrmse_rotation": np.nan,
#         "mae_translation_mm": np.nan,
#         "mae_rotation_deg": np.nan,
#         "n_basis": config.n_basis,
#         "kernel": config.kernel,
#         "gain_scale": config.gain_scale,
#         "tau_scale": config.tau_scale,
#         "weight_scale": config.weight_scale,
#         "duration_s": np.nan,
#         "dt_mean_s": np.nan,
#         "samples_per_basis": np.nan,
#         "max_abs_weight": np.nan,
#         "mean_abs_weight": np.nan,
#         "weight_l2_norm": np.nan,
#         "bar_prefix": "",
#         "candidate_index": candidate_index,
#         "failed": True,
#         "error_type": type(exc).__name__,
#         "error_message": str(exc),
#     }
#     if output_dir is not None:
#         row["output_dir"] = output_dir
#     return row
#
#
# def fit_grid_for_run(
#     csv_path: str,
#     run_grid_dir: str,
#     skill_name: str,
#     bar_prefix: str,
#     configs: List[DMPFitConfig],
#     top_k: int = 3,
#     make_plots: bool = True,
#     compact_grid_metadata: bool = True,
# ) -> Dict[str, Any]:
#     os.makedirs(run_grid_dir, exist_ok=True)
#     candidates_dir = os.path.join(run_grid_dir, "candidates")
#     os.makedirs(candidates_dir, exist_ok=True)
#
#     run_name = os.path.splitext(os.path.basename(csv_path))[0]
#     print(f"[INFO] Grid-Fit: {skill_name}/{run_name} | Kandidaten={len(configs)} | bar={bar_prefix}")
#
#     evaluated: List[Dict[str, Any]] = []
#     failed: List[Dict[str, Any]] = []
#
#     for idx, cfg in enumerate(configs, start=1):
#         cid = candidate_id(cfg)
#         candidate_output_dir = os.path.join(candidates_dir, cid)
#         rel_out = os.path.relpath(candidate_output_dir, run_grid_dir).replace(os.sep, "/")
#
#         try:
#             meta, rollout_csv = fit_single_dmp(
#                 csv_path=csv_path,
#                 output_dir=candidate_output_dir,
#                 bar_prefix=bar_prefix,
#                 config=cfg,
#                 candidate_id_value=cid,
#                 save_outputs=True,
#                 make_plot=make_plots,
#                 include_large_arrays_in_metadata_yaml=not compact_grid_metadata,
#                 raise_on_nonfinite_metrics=True,
#             )
#             row = ranking_row(meta, skill_name, run_name, cfg, candidate_index=idx, output_dir=rel_out)
#             evaluated.append({"config": cfg, "meta": meta, "row": row, "candidate_index": idx, "rollout_csv": rollout_csv})
#
#         except Exception as exc:
#             print(f"[ERROR] Kandidat fehlgeschlagen: {skill_name}/{run_name}/{cid}: {type(exc).__name__}: {exc}")
#             row = failure_row(exc, skill_name, run_name, csv_path, cfg, idx, output_dir=rel_out)
#             failed.append(row)
#             os.makedirs(candidate_output_dir, exist_ok=True)
#             write_yaml(os.path.join(candidate_output_dir, "failed_candidate.yaml"), {
#                 "timestamp_utc": utc_now(),
#                 "skill": skill_name,
#                 "run": run_name,
#                 "source_file": os.path.abspath(csv_path),
#                 "candidate_id": cid,
#                 "candidate_index": idx,
#                 "config": asdict(cfg),
#                 "error_type": type(exc).__name__,
#                 "error_message": str(exc),
#             })
#
#     if not evaluated:
#         rows = failed
#         pd.DataFrame(rows).to_csv(os.path.join(run_grid_dir, "ranking_all_candidates.csv"), index=False)
#         write_yaml(os.path.join(run_grid_dir, "run_grid_summary.yaml"), {
#             "timestamp_utc": utc_now(),
#             "skill": skill_name,
#             "run": run_name,
#             "source_file": os.path.abspath(csv_path),
#             "n_candidates": len(configs),
#             "n_successful": 0,
#             "n_failed": len(failed),
#             "status": "all_failed",
#         })
#         raise RuntimeError(f"Kein DMP-Kandidat erfolgreich für {csv_path}")
#
#     evaluated.sort(key=lambda x: (
#         float(x["meta"].get("score_mean_nrmse", np.inf)),
#         int(x["config"].n_basis),
#         float(x["config"].gain_scale),
#     ))
#
#     ranking_rows: List[Dict[str, Any]] = []
#     for rank, item in enumerate(evaluated, start=1):
#         row = dict(item["row"])
#         row["rank"] = rank
#         ranking_rows.append(row)
#     ranking_rows.extend(failed)
#
#     ranking_csv = os.path.join(run_grid_dir, "ranking_all_candidates.csv")
#     pd.DataFrame(ranking_rows).to_csv(ranking_csv, index=False)
#
#     top_rows: List[Dict[str, Any]] = []
#     for rank, item in enumerate(evaluated[:top_k], start=1):
#         row = dict(item["row"])
#         row["rank"] = rank
#         top_rows.append(row)
#
#     best_csv = os.path.join(run_grid_dir, f"best_{top_k}_summary.csv")
#     pd.DataFrame(top_rows).to_csv(best_csv, index=False)
#     write_yaml(os.path.join(run_grid_dir, f"best_{top_k}_summary.yaml"), {
#         "timestamp_utc": utc_now(),
#         "skill": skill_name,
#         "run": run_name,
#         "source_file": os.path.abspath(csv_path),
#         "top_k": top_k,
#         "top_candidates": top_rows,
#     })
#     write_yaml(os.path.join(run_grid_dir, "run_grid_summary.yaml"), {
#         "timestamp_utc": utc_now(),
#         "skill": skill_name,
#         "run": run_name,
#         "source_file": os.path.abspath(csv_path),
#         "bar_prefix": bar_prefix,
#         "n_candidates": len(configs),
#         "n_successful": len(evaluated),
#         "n_failed": len(failed),
#         "ranking_csv": os.path.abspath(ranking_csv),
#         "best_summary_csv": os.path.abspath(best_csv),
#         "best_candidate": top_rows[0],
#     })
#
#     print(f"[OK] Grid-Run abgeschlossen: {skill_name}/{run_name} | beste NRMSE={top_rows[0]['score_mean_nrmse']:.6f}")
#     return {
#         "skill": skill_name,
#         "run": run_name,
#         "source_file": os.path.abspath(csv_path),
#         "bar_prefix": bar_prefix,
#         "n_candidates": len(configs),
#         "n_successful": len(evaluated),
#         "n_failed": len(failed),
#         "ranking_csv": os.path.abspath(ranking_csv),
#         "best_summary_csv": os.path.abspath(best_csv),
#         "rows": ranking_rows,
#     }
#
#
# def aggregate_skill_grid(
#     skill_name: str,
#     run_results: List[Dict[str, Any]],
#     skill_grid_dir: str,
#     min_success_rate: float = 0.8,
# ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
#     os.makedirs(skill_grid_dir, exist_ok=True)
#     n_runs_total = len(run_results)
#     all_rows: List[Dict[str, Any]] = []
#     for result in run_results:
#         all_rows.extend(result.get("rows", []))
#
#     if not all_rows:
#         raise RuntimeError(f"Keine Grid-Zeilen für Skill {skill_name} vorhanden.")
#
#     df = pd.DataFrame(all_rows)
#     for col in [
#         "rank", "score_mean_nrmse", "rmse_translation_mm", "rmse_rotation_deg",
#         "nrmse_translation", "nrmse_rotation", "mae_translation_mm", "mae_rotation_deg",
#         "n_basis", "gain_scale", "tau_scale", "weight_scale", "samples_per_basis",
#         "max_abs_weight", "mean_abs_weight", "weight_l2_norm",
#     ]:
#         if col in df.columns:
#             df[col] = pd.to_numeric(df[col], errors="coerce")
#
#     df_success = df[df["score_mean_nrmse"].notna()].copy()
#     if df_success.empty:
#         raise RuntimeError(f"Kein erfolgreicher Kandidat für Skill {skill_name}.")
#
#     group_cols = ["candidate_id", "n_basis", "kernel", "gain_scale", "tau_scale", "weight_scale"]
#     records: List[Dict[str, Any]] = []
#
#     for keys, g in df_success.groupby(group_cols, dropna=False):
#         cid, n_basis, kernel, gain_scale, tau_scale, weight_scale = keys
#         n_successful = int(len(g))
#         success_rate = float(n_successful / n_runs_total)
#         ranks = pd.to_numeric(g["rank"], errors="coerce")
#         top1_count = int((ranks == 1).sum())
#         top3_count = int((ranks <= 3).sum())
#
#         records.append({
#             "skill": skill_name,
#             "candidate_id": cid,
#             "n_basis": int(n_basis),
#             "kernel": str(kernel),
#             "gain_scale": float(gain_scale),
#             "tau_scale": float(tau_scale),
#             "weight_scale": float(weight_scale),
#             "n_runs_total": int(n_runs_total),
#             "n_successful": n_successful,
#             "n_failed": int(n_runs_total - n_successful),
#             "success_rate": success_rate,
#             "eligible_success_rate": bool(success_rate >= min_success_rate),
#             "top1_count": top1_count,
#             "top1_rate": float(top1_count / n_runs_total),
#             "top3_count": top3_count,
#             "top3_rate": float(top3_count / n_runs_total),
#             "median_score_mean_nrmse": float(g["score_mean_nrmse"].median()),
#             "mean_score_mean_nrmse": float(g["score_mean_nrmse"].mean()),
#             "std_score_mean_nrmse": float(g["score_mean_nrmse"].std(ddof=0)),
#             "max_score_mean_nrmse": float(g["score_mean_nrmse"].max()),
#             "median_rmse_translation_mm": float(g["rmse_translation_mm"].median()),
#             "median_rmse_rotation_deg": float(g["rmse_rotation_deg"].median()),
#             "median_nrmse_translation": float(g["nrmse_translation"].median()),
#             "median_nrmse_rotation": float(g["nrmse_rotation"].median()),
#             "median_weight_l2_norm": float(g["weight_l2_norm"].median()) if "weight_l2_norm" in g else np.nan,
#             "median_max_abs_weight": float(g["max_abs_weight"].median()) if "max_abs_weight" in g else np.nan,
#         })
#
#     agg = pd.DataFrame(records)
#     eligible = agg[agg["eligible_success_rate"]].copy()
#
#     if eligible.empty:
#         selection_pool = agg.sort_values(
#             by=["success_rate", "median_score_mean_nrmse", "mean_score_mean_nrmse", "std_score_mean_nrmse", "n_basis", "gain_scale"],
#             ascending=[False, True, True, True, True, True],
#         )
#         selection_status = "fallback_no_candidate_met_min_success_rate"
#     else:
#         selection_pool = eligible.sort_values(
#             by=["median_score_mean_nrmse", "mean_score_mean_nrmse", "std_score_mean_nrmse", "n_basis", "gain_scale"],
#             ascending=[True, True, True, True, True],
#         )
#         selection_status = "selected_from_candidates_meeting_min_success_rate"
#
#     selected = selection_pool.iloc[0].to_dict()
#     agg_sorted = agg.sort_values(
#         by=["eligible_success_rate", "median_score_mean_nrmse", "mean_score_mean_nrmse", "std_score_mean_nrmse", "n_basis", "gain_scale"],
#         ascending=[False, True, True, True, True, True],
#     )
#
#     agg_csv = os.path.join(skill_grid_dir, "skill_grid_aggregate.csv")
#     agg_sorted.to_csv(agg_csv, index=False)
#
#     write_yaml(os.path.join(skill_grid_dir, "skill_grid_aggregate.yaml"), {
#         "timestamp_utc": utc_now(),
#         "skill": skill_name,
#         "n_runs_total": n_runs_total,
#         "min_success_rate": min_success_rate,
#         "selection_rule": {
#             "primary_filter": "success_rate >= min_success_rate",
#             "primary_metric": "minimal median_score_mean_nrmse",
#             "tie_breakers": ["mean_score_mean_nrmse", "std_score_mean_nrmse", "n_basis", "gain_scale"],
#             "note": "Median is primary because it is more robust against outlier runs than arithmetic mean.",
#         },
#         "selection_status": selection_status,
#         "selected": selected,
#         "all_candidates": agg_sorted.to_dict(orient="records"),
#     })
#
#     write_yaml(os.path.join(skill_grid_dir, "selected_skill_config.yaml"), {
#         "timestamp_utc": utc_now(),
#         "skill": skill_name,
#         "selection_status": selection_status,
#         "selected_candidate_id": selected["candidate_id"],
#         "selected_config": {
#             "n_basis": int(selected["n_basis"]),
#             "kernel": str(selected["kernel"]),
#             "gain_scale": float(selected["gain_scale"]),
#             "tau_scale": float(selected["tau_scale"]),
#             "weight_scale": float(selected["weight_scale"]),
#         },
#         "selected_metrics": selected,
#     })
#
#     print(
#         f"[OK] Skill-Aggregation: {skill_name} | selected={selected['candidate_id']} | "
#         f"median_score={selected['median_score_mean_nrmse']:.6f} | success_rate={selected['success_rate']:.2f}"
#     )
#     return agg_sorted, selected
#
#
# def fit_final_skill_dmps(
#     skill_name: str,
#     csv_files: List[str],
#     output_skill_dir: str,
#     bar_prefix: str,
#     selected_config: DMPFitConfig,
#     make_plots: bool = True,
#     include_large_arrays_in_metadata_yaml: bool = True,
# ) -> List[Dict[str, Any]]:
#     os.makedirs(output_skill_dir, exist_ok=True)
#     final_rows: List[Dict[str, Any]] = []
#     cid = candidate_id(selected_config)
#
#     for csv_path in csv_files:
#         run_name = os.path.splitext(os.path.basename(csv_path))[0]
#         final_run_dir = os.path.join(output_skill_dir, f"{run_name}_final_dmp")
#         rel_out = os.path.relpath(final_run_dir, output_skill_dir).replace(os.sep, "/")
#
#         try:
#             meta, rollout_csv = fit_single_dmp(
#                 csv_path=csv_path,
#                 output_dir=final_run_dir,
#                 bar_prefix=bar_prefix,
#                 config=selected_config,
#                 candidate_id_value=cid,
#                 save_outputs=True,
#                 make_plot=make_plots,
#                 include_large_arrays_in_metadata_yaml=include_large_arrays_in_metadata_yaml,
#                 raise_on_nonfinite_metrics=True,
#             )
#             row = ranking_row(meta, skill_name, run_name, selected_config, rank=1, output_dir=rel_out)
#             row["status"] = "ok"
#             row["rollout_csv"] = rollout_csv
#             final_rows.append(row)
#         except Exception as exc:
#             print(f"[ERROR] Finaler Fit fehlgeschlagen: {skill_name}/{run_name}: {type(exc).__name__}: {exc}")
#             row = failure_row(exc, skill_name, run_name, csv_path, selected_config, -1, output_dir=rel_out)
#             row["status"] = "failed"
#             final_rows.append(row)
#
#     final_csv = os.path.join(output_skill_dir, "final_dmp_fits_summary.csv")
#     pd.DataFrame(final_rows).to_csv(final_csv, index=False)
#     write_yaml(os.path.join(output_skill_dir, "final_skill_summary.yaml"), {
#         "timestamp_utc": utc_now(),
#         "skill": skill_name,
#         "bar_prefix": bar_prefix,
#         "selected_candidate_id": cid,
#         "selected_config": asdict(selected_config),
#         "n_runs": len(csv_files),
#         "n_successful": int(sum(1 for r in final_rows if r.get("status") == "ok")),
#         "n_failed": int(sum(1 for r in final_rows if r.get("status") != "ok")),
#         "summary_csv": os.path.abspath(final_csv),
#         "runs": final_rows,
#     })
#     return final_rows
#
#
# def write_readme(output_root: str, grid_root: str, grid: Dict[str, Any], min_success_rate: float, top_k: int) -> None:
#     text = f"""# DMP-Modellierung: Grid-Analyse und finaler DMP-Datensatz
#
# Erzeugt am: {utc_now()}
#
# ## grid_root
# {os.path.abspath(grid_root)}
#
# Enthält alle ausgeführten Grid-Kandidaten für Ranking und Analyse.
#
# ## output_root
# {os.path.abspath(output_root)}
#
# Enthält den finalen DMP-Datensatz. Alle Runs eines Skills wurden mit derselben ausgewählten Skill-Konfiguration neu gefittet.
#
# ## Einheiten
# Keine SI-Umrechnung.
# - Translation: mm
# - Rotation: deg
# - q[:, 0] = translation [mm]
# - q[:, 1] = rotation [deg]
#
# ## Auswahlregel
# Ein Kandidat ist zulässig, wenn success_rate >= {min_success_rate}.
# Unter den zulässigen Kandidaten gewinnt der kleinste Median von score_mean_nrmse.
# Tie-Breaker: Mittelwert, Standardabweichung, n_basis, gain_scale.
#
# ## Top-{top_k}
# Pro Run werden best_{top_k}_summary.csv und best_{top_k}_summary.yaml im grid_root gespeichert.
#
# ## Parametergitter
# {yaml.safe_dump(yamlify(grid), sort_keys=False, allow_unicode=True)}
#
# ## SHA256
# Keine SHA256-Prüfsummen in dieser Version.
# """
#     with open(os.path.join(output_root, "README_DMP_MODELING.txt"), "w", encoding="utf-8") as f:
#         f.write(text)
#     with open(os.path.join(grid_root, "README_DMP_GRID_SEARCH.txt"), "w", encoding="utf-8") as f:
#         f.write(text)
#
#
# def run_pipeline(
#     input_root: str,
#     output_root: str,
#     grid_root: str,
#     grid: Optional[Dict[str, List[Any]]] = None,
#     top_k: int = 3,
#     min_success_rate: float = 0.8,
#     make_plots: bool = True,
#     compact_grid_metadata: bool = True,
#     compact_final_metadata: bool = False,
# ) -> Dict[str, Any]:
#     if grid is None:
#         grid = DEFAULT_GRID
#
#     input_root = os.path.abspath(input_root)
#     output_root = os.path.abspath(output_root)
#     grid_root = os.path.abspath(grid_root)
#     os.makedirs(output_root, exist_ok=True)
#     os.makedirs(grid_root, exist_ok=True)
#
#     if not (0.0 < min_success_rate <= 1.0):
#         raise ValueError("min_success_rate muss im Intervall (0, 1] liegen.")
#
#     configs = iter_configs(grid)
#     if top_k < 1 or top_k > len(configs):
#         raise ValueError(f"top_k muss zwischen 1 und Anzahl Grid-Kandidaten liegen. top_k={top_k}, n_candidates={len(configs)}")
#
#     skill_dirs = sorted(glob.glob(os.path.join(input_root, "skill_*")))
#     if not skill_dirs:
#         print(f"[WARN] Keine skill_*-Ordner gefunden in {input_root}")
#
#     all_grid_rows: List[Dict[str, Any]] = []
#     all_final_rows: List[Dict[str, Any]] = []
#     selected_configs: Dict[str, Any] = {}
#     pipeline_details: Dict[str, Any] = {}
#
#     for skill_dir in skill_dirs:
#         if not os.path.isdir(skill_dir):
#             continue
#
#         skill_name = os.path.basename(skill_dir)
#         bar_prefix = BAR_MAP.get(skill_name, "bar_1_b")
#         csv_files = sorted(glob.glob(os.path.join(skill_dir, "*.csv")))
#
#         if not csv_files:
#             print(f"[WARN] Keine CSVs gefunden in {skill_dir}")
#             continue
#
#         print(f"\n[INFO] Skill: {skill_name} | bar_prefix={bar_prefix} | runs={len(csv_files)}")
#         skill_grid_dir = os.path.join(grid_root, skill_name)
#         output_skill_dir = os.path.join(output_root, skill_name)
#         os.makedirs(skill_grid_dir, exist_ok=True)
#         os.makedirs(output_skill_dir, exist_ok=True)
#
#         run_results: List[Dict[str, Any]] = []
#
#         # 1) Grid-Search pro Run
#         for csv_path in csv_files:
#             run_name = os.path.splitext(os.path.basename(csv_path))[0]
#             run_grid_dir = os.path.join(skill_grid_dir, f"{run_name}_grid")
#             try:
#                 result = fit_grid_for_run(
#                     csv_path=csv_path,
#                     run_grid_dir=run_grid_dir,
#                     skill_name=skill_name,
#                     bar_prefix=bar_prefix,
#                     configs=configs,
#                     top_k=top_k,
#                     make_plots=make_plots,
#                     compact_grid_metadata=compact_grid_metadata,
#                 )
#                 run_results.append(result)
#                 all_grid_rows.extend(result.get("rows", []))
#             except Exception as exc:
#                 print(f"[ERROR] Grid-Run fehlgeschlagen: {csv_path}: {type(exc).__name__}: {exc}")
#                 os.makedirs(run_grid_dir, exist_ok=True)
#                 write_yaml(os.path.join(run_grid_dir, "run_failed.yaml"), {
#                     "timestamp_utc": utc_now(),
#                     "skill": skill_name,
#                     "run": run_name,
#                     "source_file": os.path.abspath(csv_path),
#                     "error_type": type(exc).__name__,
#                     "error_message": str(exc),
#                 })
#
#         if not run_results:
#             print(f"[ERROR] Keine erfolgreichen Grid-Runs für Skill {skill_name}; finaler Fit wird übersprungen.")
#             continue
#
#         # 2) Aggregation und Auswahl
#         _, selected = aggregate_skill_grid(skill_name, run_results, skill_grid_dir, min_success_rate=min_success_rate)
#         selected_cfg = config_from_row(selected)
#         selected_configs[skill_name] = {
#             "bar_prefix": bar_prefix,
#             "candidate_id": candidate_id(selected_cfg),
#             "config": asdict(selected_cfg),
#             "selection": selected,
#         }
#
#         # 3) Finale Re-Fits
#         final_rows = fit_final_skill_dmps(
#             skill_name=skill_name,
#             csv_files=csv_files,
#             output_skill_dir=output_skill_dir,
#             bar_prefix=bar_prefix,
#             selected_config=selected_cfg,
#             make_plots=make_plots,
#             include_large_arrays_in_metadata_yaml=not compact_final_metadata,
#         )
#         all_final_rows.extend(final_rows)
#
#         pipeline_details[skill_name] = {
#             "bar_prefix": bar_prefix,
#             "n_runs": len(csv_files),
#             "grid_dir": os.path.abspath(skill_grid_dir),
#             "output_dir": os.path.abspath(output_skill_dir),
#             "selected_candidate_id": candidate_id(selected_cfg),
#             "selected_config": asdict(selected_cfg),
#             "selection": selected,
#             "n_final_successful": int(sum(1 for r in final_rows if r.get("status") == "ok")),
#             "n_final_failed": int(sum(1 for r in final_rows if r.get("status") != "ok")),
#         }
#
#     all_grid_csv = os.path.join(grid_root, "all_grid_results.csv")
#     if all_grid_rows:
#         pd.DataFrame(all_grid_rows).to_csv(all_grid_csv, index=False)
#     else:
#         with open(all_grid_csv, "w", newline="", encoding="utf-8") as f:
#             csv.writer(f).writerow(["no_grid_results"])
#
#     all_final_csv = os.path.join(output_root, "all_final_dmp_results.csv")
#     if all_final_rows:
#         pd.DataFrame(all_final_rows).to_csv(all_final_csv, index=False)
#     else:
#         with open(all_final_csv, "w", newline="", encoding="utf-8") as f:
#             csv.writer(f).writerow(["no_final_results"])
#
#     write_yaml(os.path.join(grid_root, "grid_search_summary.yaml"), {
#         "timestamp_utc": utc_now(),
#         "input_root": input_root,
#         "grid_root": grid_root,
#         "output_root": output_root,
#         "top_k": top_k,
#         "min_success_rate": min_success_rate,
#         "grid": grid,
#         "n_grid_candidates": len(configs),
#         "selected_configs_by_skill": selected_configs,
#         "details": pipeline_details,
#         "all_grid_results_csv": os.path.abspath(all_grid_csv),
#     })
#
#     write_yaml(os.path.join(output_root, "final_dmp_dataset_summary.yaml"), {
#         "timestamp_utc": utc_now(),
#         "input_root": input_root,
#         "output_root": output_root,
#         "grid_root": grid_root,
#         "unit_policy": "raw_dataset_units_no_si_conversion",
#         "units": ["mm", "deg"],
#         "coordinate_order": "q[:, 0]=translation [mm], q[:, 1]=rotation [deg]",
#         "top_k": top_k,
#         "min_success_rate": min_success_rate,
#         "selection_rule": {
#             "primary_filter": "success_rate >= min_success_rate",
#             "primary_metric": "minimal median_score_mean_nrmse",
#             "tie_breakers": ["mean_score_mean_nrmse", "std_score_mean_nrmse", "n_basis", "gain_scale"],
#         },
#         "selected_configs_by_skill": selected_configs,
#         "details": pipeline_details,
#         "all_final_dmp_results_csv": os.path.abspath(all_final_csv),
#         "software": {
#             "script": str(os.path.basename(__file__)),
#             "python": str(sys.version),
#             "platform": str(platform.platform()),
#             "numpy": str(np.__version__),
#             "pandas": str(pd.__version__),
#             "pyyaml": str(yaml.__version__),
#         },
#         "fdm": {
#             "json_replaced_by_yaml": True,
#             "sha256_checksums": False,
#             "grid_search_artifacts": os.path.abspath(grid_root),
#             "final_dataset": os.path.abspath(output_root),
#         },
#     })
#
#     write_readme(output_root, grid_root, grid, min_success_rate, top_k)
#
#     print("\n[OK] DMP-Pipeline abgeschlossen.")
#     print(f"[OK] Finaler DMP-Datensatz: {output_root}")
#     print(f"[OK] Grid-/Ranking-Artefakte: {grid_root}")
#     return {"output_root": output_root, "grid_root": grid_root, "selected_configs_by_skill": selected_configs}
#
#
# def build_arg_parser() -> argparse.ArgumentParser:
#     parser = argparse.ArgumentParser(description="Zweistufige DMP-Gridanalyse und finaler Skill-DMP-Datensatz.")
#     parser.add_argument("input_root", type=str)
#     parser.add_argument("output_root", type=str)
#     parser.add_argument("grid_root", type=str)
#     parser.add_argument("--top-k", type=int, default=3)
#     parser.add_argument("--min-success-rate", type=float, default=0.8)
#     parser.add_argument("--grid-yaml", type=str, default=None)
#     parser.add_argument("--n-basis", type=str, default=None)
#     parser.add_argument("--gain-scale", type=str, default=None)
#     parser.add_argument("--tau-scale", type=str, default=None)
#     parser.add_argument("--weight-scale", type=str, default=None)
#     parser.add_argument("--kernel", type=str, default=None)
#     parser.add_argument("--no-plots", action="store_true")
#     parser.add_argument("--full-grid-metadata", action="store_true")
#     parser.add_argument("--compact-final-metadata", action="store_true")
#     return parser
#
#
# def main() -> None:
#     parser = build_arg_parser()
#     args = parser.parse_args()
#
#     if args.grid_yaml is not None:
#         grid = load_grid_from_yaml(args.grid_yaml)
#     else:
#         grid = dict(DEFAULT_GRID)
#
#     if args.n_basis is not None:
#         grid["n_basis"] = parse_int_list(args.n_basis)
#     if args.gain_scale is not None:
#         grid["gain_scale"] = parse_float_list(args.gain_scale)
#     if args.tau_scale is not None:
#         grid["tau_scale"] = parse_float_list(args.tau_scale)
#     if args.weight_scale is not None:
#         grid["weight_scale"] = parse_float_list(args.weight_scale)
#     if args.kernel is not None:
#         grid["kernel"] = parse_str_list(args.kernel)
#
#     run_pipeline(
#         input_root=args.input_root,
#         output_root=args.output_root,
#         grid_root=args.grid_root,
#         grid=grid,
#         top_k=args.top_k,
#         min_success_rate=args.min_success_rate,
#         make_plots=not args.no_plots,
#         compact_grid_metadata=not args.full_grid_metadata,
#         compact_final_metadata=args.compact_final_metadata,
#     )
#
#
# if __name__ == "__main__":
#     main()
