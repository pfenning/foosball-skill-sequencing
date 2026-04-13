from __future__ import annotations

import argparse
from pathlib import Path

from foosball_skill_sequencing.posthoc_processing.filtering.filter_kf_savgol import (
        filter_state_space_csv,
    )
from foosball_skill_sequencing.posthoc_processing.filtering.plot_kf_savgol import (
        plot_filter_results,
    )
#
# def _default_repo_root_from_file() -> Path:
#     # Erwartetes Layout:
#     # <repo>/scripts/posthoc_processing/run_filter_kf_savgol.py
#     return Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Wendet Kalman + Savitzky-Golay auf "
            "<run-id>_state_space_EXTENDED_UNFILTERED.csv an, "
            "speichert <run-id>_state_space_FILTERED.csv daneben "
            "und erzeugt Vergleichsplots."
        )
    )

    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Pfad zur <run-id>_state_space_EXTENDED_UNFILTERED.csv",
    )
    parser.add_argument(
        "--kalman-eta",
        type=float,
        default=10000.0,
        help="Kalman eta",
    )
    parser.add_argument(
        "--kalman-var",
        type=float,
        default=0.01,
        help="Kalman var",
    )
    parser.add_argument(
        "--savgol-window-length",
        type=int,
        default=21,
        help="Savitzky-Golay window length (ungerade bevorzugt)",
    )
    parser.add_argument(
        "--savgol-polyorder",
        type=int,
        default=3,
        help="Savitzky-Golay polyorder",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Plots nicht interaktiv anzeigen",
    )

    return parser.parse_args()

def run_filtering_for_run(
    *,
    input_csv: Path,
    kalman_eta: float,
    kalman_var: float,
    savgol_window_length: int,
    savgol_polyorder: int,
    no_show: bool,
) -> tuple[Path, list[Path]]:
    output_csv = filter_state_space_csv(
        input_csv=input_csv,
        kalman_eta=kalman_eta,
        kalman_var=kalman_var,
        savgol_window_length=savgol_window_length,
        savgol_polyorder=savgol_polyorder,
        output_csv=None,
    )

    plot_paths = plot_filter_results(
        filtered_csv=output_csv,
        save_dir=output_csv.parent,
        show=not no_show,
    )

    return output_csv, plot_paths


def main() -> int:
    args = parse_args()

    input_csv = args.input_csv.resolve()

    output_csv = filter_state_space_csv(
        input_csv=input_csv,
        kalman_eta=args.kalman_eta,
        kalman_var=args.kalman_var,
        savgol_window_length=args.savgol_window_length,
        savgol_polyorder=args.savgol_polyorder,
        output_csv=None,
    )

    plot_paths = plot_filter_results(
        filtered_csv=output_csv,
        save_dir=output_csv.parent,
        show=not args.no_show,
    )

    print(f"Gefilterte CSV gespeichert: {output_csv}")
    for p in plot_paths:
        print(f"Plot gespeichert: {p}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())