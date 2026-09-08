
import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foosball_skill_sequencing.posthoc_processing.filtering.filter_kf_savgol import (
    KalmanParams,
    SavGolParams,
    _compute_dt_seconds,
    _differentiate_backward,
    _apply_savgol,
    _read_csv_auto,
    _run_kalman_filter_1d,
    _to_numeric_series,
    _validate_columns,
)

# untrimmed jet
TARGET_COLUMNS = (
    "ball_x_mm",
    "ball_y_mm",
    "bar_3_b_y_trans_mm",
    "bar_3_b_angle_combined_unwrapped_deg",
)

# # trimmed, jet
# TARGET_COLUMNS = (
#     "ball_x_mm_unfiltered",
#     "ball_y_mm_unfiltered",
#     "bar_3_b_y_trans_mm_unfiltered",
#     "bar_3_b_angle_combined_unwrapped_deg_unfiltered",
# )

# trimmed, tic-tac
# TARGET_COLUMNS = (
#     "ball_x_mm_unfiltered",
#     "ball_y_mm_unfiltered",
#     "bar_5_b_y_trans_mm_unfiltered",
#     "bar_5_b_angle_combined_unwrapped_deg_unfiltered",
# )

META_COLUMNS_PREFERRED = (
    "frame_idx",
    "chunk_id",
    "index_in_chunk",
    "ts_cam_ns",
    "delta_cam_ns",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep über Kalman- und Savitzky-Golay-Parameter für ausgewählte "
            "Signale. Verwendet die Kalman- und SavGol-Implementierung aus "
            "filter_kf_savgol.py."
        )
    )

    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Pfad zur Eingabe-CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Zielordner für CSVs und Plots",
    )

    parser.add_argument(
        "--kalman-eta-values",
        type=float,
        nargs="+",
        # default=[1.0, 10.0, 100.0, 1000.0],
        default=[1.0, 1000.0], # GOOD
        help="Liste der Kalman-eta-Werte",
    )
    parser.add_argument(
        "--kalman-var-values",
        type=float,
        nargs="+",
        # default=[0.01, 0.1, 1.0, 10.0],
        default=[1.0, 10.0],# GOOD
        help="Liste der Kalman-var-Werte",
    )
    parser.add_argument(
        "--savgol-window-length-values",
        type=int,
        nargs="+",
        # default=[7, 17, 21],
        default=[7, 17],# GOOD
        help="Liste der Savitzky-Golay window_length-Werte",
    )
    parser.add_argument(
        "--savgol-polyorder-values",
        type=int,
        nargs="+",
        # default=[2, 3, 4, 5],
        default=[2, 4],# 4 GOOD
        help="Liste der Savitzky-Golay polyorder-Werte",
    )

    return parser.parse_args()


def _slug_float(value: float) -> str:
    return str(value).replace(".", "p")


def _combo_name(
    kalman_eta: float,
    kalman_var: float,
    savgol_window_length: int,
    savgol_polyorder: int,
) -> str:
    return (
        f"kf_eta_{_slug_float(kalman_eta)}"
        f"__kf_var_{_slug_float(kalman_var)}"
        f"__sg_wl_{savgol_window_length}"
        f"__sg_po_{savgol_polyorder}"
    )


def _build_time_axis_seconds(delta_cam_ns: np.ndarray) -> np.ndarray:
    delta_s = np.asarray(delta_cam_ns, dtype=float) * 1e-9
    invalid = ~np.isfinite(delta_s) | (delta_s < 0.0)
    delta_s[invalid] = 0.0

    t_s = np.zeros(len(delta_s), dtype=float)
    if len(delta_s) > 1:
        t_s[1:] = np.cumsum(delta_s[1:])
    return t_s


def _filter_one_column(
    raw: np.ndarray,
    delta_cam_ns: np.ndarray,
    kalman_eta: float,
    kalman_var: float,
    savgol_window_length: int,
    savgol_polyorder: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kalman_params = KalmanParams(
        eta=float(kalman_eta),
        var=float(kalman_var),
    )
    sg_params = SavGolParams(
        window_length=int(savgol_window_length),
        polyorder=int(savgol_polyorder),
    )

    dt_s = _compute_dt_seconds(delta_cam_ns)

    kf_pos = _run_kalman_filter_1d(
        measurements=raw,
        delta_cam_ns=delta_cam_ns,
        kalman_params=kalman_params,
    )
    smooth_pos = _apply_savgol(kf_pos, sg_params)
    vel = _differentiate_backward(smooth_pos, dt_s)
    acc = _differentiate_backward(vel, dt_s)

    return kf_pos, smooth_pos, vel, acc


def _build_reduced_output_df(
    df_in: pd.DataFrame,
    selected_columns: tuple[str, ...],
    kalman_eta: float,
    kalman_var: float,
    savgol_window_length: int,
    savgol_polyorder: int,
) -> pd.DataFrame:
    df_work = df_in.copy()

    _validate_columns(df_work, ("delta_cam_ns", *selected_columns))

    df_work["delta_cam_ns"] = _to_numeric_series(df_work["delta_cam_ns"])
    for col in selected_columns:
        df_work[col] = _to_numeric_series(df_work[col])

    delta_cam_ns = df_work["delta_cam_ns"].to_numpy(dtype=float)
    dt_s = _compute_dt_seconds(delta_cam_ns)

    meta_cols = [c for c in META_COLUMNS_PREFERRED if c in df_work.columns]
    df_out = df_work.loc[:, meta_cols].copy()

    for col in selected_columns:
        raw = df_work[col].to_numpy(dtype=float)

        kf_pos, smooth_pos, vel, acc = _filter_one_column(
            raw=raw,
            delta_cam_ns=delta_cam_ns,
            kalman_eta=kalman_eta,
            kalman_var=kalman_var,
            savgol_window_length=savgol_window_length,
            savgol_polyorder=savgol_polyorder,
        )

        raw_vel = _differentiate_backward(raw, dt_s)

        df_out[f"{col}_unfiltered"] = raw
        df_out[f"{col}_unfiltered_vel"] = raw_vel
        df_out[f"{col}_kf"] = kf_pos
        df_out[f"{col}_filtered"] = smooth_pos
        df_out[f"{col}_vel"] = vel
        df_out[f"{col}_acc"] = acc

    return df_out

# def _build_reduced_output_df(
#     df_in: pd.DataFrame,
#     selected_columns: tuple[str, ...],
#     kalman_eta: float,
#     kalman_var: float,
#     savgol_window_length: int,
#     savgol_polyorder: int,
# ) -> pd.DataFrame:
#     df_work = df_in.copy()
#
#     _validate_columns(df_work, ("delta_cam_ns", *selected_columns))
#
#     df_work["delta_cam_ns"] = _to_numeric_series(df_work["delta_cam_ns"])
#     for col in selected_columns:
#         df_work[col] = _to_numeric_series(df_work[col])
#
#     delta_cam_ns = df_work["delta_cam_ns"].to_numpy(dtype=float)
#
#     meta_cols = [c for c in META_COLUMNS_PREFERRED if c in df_work.columns]
#     df_out = df_work.loc[:, meta_cols].copy()
#
#     for col in selected_columns:
#         raw = df_work[col].to_numpy(dtype=float)
#
#         kf_pos, smooth_pos, vel, acc = _filter_one_column(
#             raw=raw,
#             delta_cam_ns=delta_cam_ns,
#             kalman_eta=kalman_eta,
#             kalman_var=kalman_var,
#             savgol_window_length=savgol_window_length,
#             savgol_polyorder=savgol_polyorder,
#         )
#
#         df_out[f"{col}_unfiltered"] = raw
#         df_out[f"{col}_kf"] = kf_pos
#         df_out[f"{col}_filtered"] = smooth_pos
#         df_out[f"{col}_vel"] = vel
#         df_out[f"{col}_acc"] = acc
#
#     return df_out

def _plot_selected_signals(
    df_filtered: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    if "delta_cam_ns" in df_filtered.columns:
        t_s = _build_time_axis_seconds(
            pd.to_numeric(df_filtered["delta_cam_ns"], errors="coerce").to_numpy(dtype=float)
        )
    else:
        t_s = np.arange(len(df_filtered), dtype=float)

    fig, axes = plt.subplots(
        nrows=len(TARGET_COLUMNS),
        ncols=2,
        figsize=(18, 12),
        sharex=True,
    )

    if len(TARGET_COLUMNS) == 1:
        axes = np.array([axes])

    for row_idx, col in enumerate(TARGET_COLUMNS):
        ax_pos = axes[row_idx, 0]
        ax_der = axes[row_idx, 1]

        raw_col = f"{col}_unfiltered"
        raw_vel_col = f"{col}_unfiltered_vel"
        kf_col = f"{col}_kf"
        filt_col = f"{col}_filtered"
        vel_col = f"{col}_vel"
        # acc_col = f"{col}_acc"

        raw = pd.to_numeric(df_filtered[raw_col], errors="coerce").to_numpy(dtype=float)
        raw_vel = pd.to_numeric(df_filtered[raw_vel_col], errors="coerce").to_numpy(dtype=float)
        kf = pd.to_numeric(df_filtered[kf_col], errors="coerce").to_numpy(dtype=float)
        filt = pd.to_numeric(df_filtered[filt_col], errors="coerce").to_numpy(dtype=float)
        vel = pd.to_numeric(df_filtered[vel_col], errors="coerce").to_numpy(dtype=float)
        # acc = pd.to_numeric(df_filtered[acc_col], errors="coerce").to_numpy(dtype=float)

        # linke Spalte: Position
        ax_pos.plot(t_s, raw, label="raw", linewidth=1.0, alpha=0.7)
        ax_pos.plot(t_s, kf, label="kalman", linewidth=1.0, alpha=0.9)
        ax_pos.plot(t_s, filt, label="kalman+savgol", linewidth=1.4)

        ax_pos.set_ylabel(col)
        ax_pos.grid(True)
        ax_pos.legend(loc="best")
        ax_pos.set_title(f"{col} – Position")

        # rechte Spalte: Ableitungen
        ax_der.plot(t_s, raw_vel, label="raw vel", linewidth=1.0, alpha=0.7)
        ax_der.plot(t_s, vel, label="filtered vel", linewidth=1.2)
        # ax_der.plot(t_s, acc, label="filtered acc", linewidth=1.2)

        ax_der.grid(True)
        ax_der.legend(loc="best")
        ax_der.set_title(f"{col} – Ableitungen")

    axes[-1, 0].set_xlabel("t [s]")
    axes[-1, 1].set_xlabel("t [s]")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


# def _plot_selected_signals(
#     df_filtered: pd.DataFrame,
#     output_path: Path,
#     title: str,
# ) -> None:
#     if "delta_cam_ns" in df_filtered.columns:
#         t_s = _build_time_axis_seconds(
#             pd.to_numeric(df_filtered["delta_cam_ns"], errors="coerce").to_numpy(dtype=float)
#         )
#     else:
#         t_s = np.arange(len(df_filtered), dtype=float)
#
#     fig, axes = plt.subplots(
#         nrows=len(TARGET_COLUMNS),
#         ncols=2,
#         figsize=(18, 12),
#         sharex=True,
#     )
#
#     if len(TARGET_COLUMNS) == 1:
#         axes = np.array([axes])
#
#     for row_idx, col in enumerate(TARGET_COLUMNS):
#         ax_pos = axes[row_idx, 0]
#         ax_der = axes[row_idx, 1]
#
#         raw_col = f"{col}_unfiltered"
#         kf_col = f"{col}_kf"
#         filt_col = f"{col}_filtered"
#         vel_col = f"{col}_vel"
#         acc_col = f"{col}_acc"
#
#         raw = pd.to_numeric(df_filtered[raw_col], errors="coerce").to_numpy(dtype=float)
#         kf = pd.to_numeric(df_filtered[kf_col], errors="coerce").to_numpy(dtype=float)
#         filt = pd.to_numeric(df_filtered[filt_col], errors="coerce").to_numpy(dtype=float)
#         vel = pd.to_numeric(df_filtered[vel_col], errors="coerce").to_numpy(dtype=float)
#         acc = pd.to_numeric(df_filtered[acc_col], errors="coerce").to_numpy(dtype=float)
#
#         # linke Spalte: Position
#         ax_pos.plot(t_s, raw, label="raw", linewidth=1.0, alpha=0.7)
#         ax_pos.plot(t_s, kf, label="kalman", linewidth=1.0, alpha=0.9)
#         ax_pos.plot(t_s, filt, label="kalman+savgol", linewidth=1.4)
#
#         ax_pos.set_ylabel(col)
#         ax_pos.grid(True)
#         ax_pos.legend(loc="best")
#         ax_pos.set_title(f"{col} – Position")
#
#         # rechte Spalte: Ableitungen
#         ax_der.plot(t_s, vel, label="vel", linewidth=1.2)
#         # ax_der.plot(t_s, acc, label="acc", linewidth=1.2)
#
#         ax_der.grid(True)
#         ax_der.legend(loc="best")
#         ax_der.set_title(f"{col} – Ableitungen")
#
#     axes[-1, 0].set_xlabel("t [s]")
#     axes[-1, 1].set_xlabel("t [s]")
#
#     fig.suptitle(title)
#     fig.tight_layout()
#     fig.savefig(output_path, dpi=150)
#     plt.close(fig)


def main() -> int:
    args = parse_args()

    input_csv = args.input_csv.resolve()
    output_dir = args.output_dir.resolve()

    if not input_csv.exists():
        raise FileNotFoundError(f"Eingabe-CSV nicht gefunden: {input_csv}")

    output_dir.mkdir(parents=True, exist_ok=True)

    df_in = _read_csv_auto(input_csv)
    _validate_columns(df_in, ("delta_cam_ns", *TARGET_COLUMNS))

    combinations = itertools.product(
        args.kalman_eta_values,
        args.kalman_var_values,
        args.savgol_window_length_values,
        args.savgol_polyorder_values,
    )

    for kalman_eta, kalman_var, sg_wl, sg_po in combinations:
        combo_name = _combo_name(
            kalman_eta=kalman_eta,
            kalman_var=kalman_var,
            savgol_window_length=sg_wl,
            savgol_polyorder=sg_po,
        )

        print("=" * 100)
        print(f"[RUN] {combo_name}")

        try:
            df_filtered = _build_reduced_output_df(
                df_in=df_in,
                selected_columns=TARGET_COLUMNS,
                kalman_eta=kalman_eta,
                kalman_var=kalman_var,
                savgol_window_length=sg_wl,
                savgol_polyorder=sg_po,
            )
        except Exception as exc:
            print(f"[SKIP] Kombination fehlgeschlagen: {combo_name}")
            print(f"       Grund: {exc}")
            continue

        output_csv = output_dir / f"{input_csv.stem}__{combo_name}__selected_filtered.csv"
        df_filtered.to_csv(output_csv, sep=",", decimal=".", index=False)

        output_plot = output_dir / f"{input_csv.stem}__{combo_name}__selected_plot.png"
        _plot_selected_signals(
            df_filtered=df_filtered,
            output_path=output_plot,
            title=combo_name,
        )

        print(f"CSV gespeichert:  {output_csv}")
        print(f"Plot gespeichert: {output_plot}")

    print("=" * 100)
    print("Fertig.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



 # verschiedene Kalman und Savgol-Filter finden
#
# import argparse
# import itertools
# from pathlib import Path
#
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
#
# from foosball_skill_sequencing._posthoc_processing.filtering.filter_kf_savgol import (
#     KalmanParams,
#     SavGolParams,
#     _compute_dt_seconds,
#     _differentiate_backward,
#     _apply_savgol,
#     _read_csv_auto,
#     _run_kalman_filter_1d,
#     _to_numeric_series,
#     _validate_columns,
# )
#
#
# # TARGET_COLUMNS = (
# #     "ball_x_mm",
# #     "ball_y_mm",
# #     "bar_3_b_y_trans_mm",
# #     "bar_3_b_angle_combined_unwrapped_deg",
# # )
#
# TARGET_COLUMNS = (
#     "ball_x_mm_unfiltered",
#     "ball_y_mm_unfiltered",
#     "bar_5_b_y_trans_mm_unfiltered",
#     "bar_5_b_angle_combined_unwrapped_deg_unfiltered",
# )
#
# META_COLUMNS_PREFERRED = (
#     "frame_idx",
#     "chunk_id",
#     "index_in_chunk",
#     "ts_cam_ns",
#     "delta_cam_ns",
# )
#
#
# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description=(
#             "Sweep über Kalman- und Savitzky-Golay-Parameter für ausgewählte "
#             "Signale. Verwendet die Kalman- und SavGol-Implementierung aus "
#             "filter_kf_savgol.py."
#         )
#     )
#
#     parser.add_argument(
#         "--input-csv",
#         type=Path,
#         required=True,
#         help="Pfad zur Eingabe-CSV",
#     )
#     parser.add_argument(
#         "--output-dir",
#         type=Path,
#         required=True,
#         help="Zielordner für CSVs und Plots",
#     )
#
#     parser.add_argument(
#         "--kalman-eta-values",
#         type=float,
#         nargs="+",
#         default=[1000.0, 5000.0, 10000.0],
#         help="Liste der Kalman-eta-Werte",
#     )
#     parser.add_argument(
#         "--kalman-var-values",
#         type=float,
#         nargs="+",
#         default=[0.001, 0.01, 0.1],
#         help="Liste der Kalman-var-Werte",
#     )
#     parser.add_argument(
#         "--savgol-window-length-values",
#         type=int,
#         nargs="+",
#         default=[11, 21, 31],
#         help="Liste der Savitzky-Golay window_length-Werte",
#     )
#     parser.add_argument(
#         "--savgol-polyorder-values",
#         type=int,
#         nargs="+",
#         default=[2, 3],
#         help="Liste der Savitzky-Golay polyorder-Werte",
#     )
#
#     return parser.parse_args()
#
#
# def _slug_float(value: float) -> str:
#     return str(value).replace(".", "p")
#
#
# def _combo_name(
#     kalman_eta: float,
#     kalman_var: float,
#     savgol_window_length: int,
#     savgol_polyorder: int,
# ) -> str:
#     return (
#         f"kf_eta_{_slug_float(kalman_eta)}"
#         f"__kf_var_{_slug_float(kalman_var)}"
#         f"__sg_wl_{savgol_window_length}"
#         f"__sg_po_{savgol_polyorder}"
#     )
#
#
# def _build_time_axis_seconds(delta_cam_ns: np.ndarray) -> np.ndarray:
#     delta_s = np.asarray(delta_cam_ns, dtype=float) * 1e-9
#     invalid = ~np.isfinite(delta_s) | (delta_s < 0.0)
#     delta_s[invalid] = 0.0
#
#     t_s = np.zeros(len(delta_s), dtype=float)
#     if len(delta_s) > 1:
#         t_s[1:] = np.cumsum(delta_s[1:])
#     return t_s
#
#
# def _filter_one_column(
#     raw: np.ndarray,
#     delta_cam_ns: np.ndarray,
#     kalman_eta: float,
#     kalman_var: float,
#     savgol_window_length: int,
#     savgol_polyorder: int,
# ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#     kalman_params = KalmanParams(
#         eta=float(kalman_eta),
#         var=float(kalman_var),
#     )
#     sg_params = SavGolParams(
#         window_length=int(savgol_window_length),
#         polyorder=int(savgol_polyorder),
#     )
#
#     dt_s = _compute_dt_seconds(delta_cam_ns)
#
#     kf_pos = _run_kalman_filter_1d(
#         measurements=raw,
#         delta_cam_ns=delta_cam_ns,
#         kalman_params=kalman_params,
#     )
#     smooth_pos = _apply_savgol(kf_pos, sg_params)
#     vel = _differentiate_backward(smooth_pos, dt_s)
#     acc = _differentiate_backward(vel, dt_s)
#
#     return kf_pos, smooth_pos, vel, acc
#
#
# def _build_reduced_output_df(
#     df_in: pd.DataFrame,
#     selected_columns: tuple[str, ...],
#     kalman_eta: float,
#     kalman_var: float,
#     savgol_window_length: int,
#     savgol_polyorder: int,
# ) -> pd.DataFrame:
#     df_work = df_in.copy()
#
#     _validate_columns(df_work, ("delta_cam_ns", *selected_columns))
#
#     df_work["delta_cam_ns"] = _to_numeric_series(df_work["delta_cam_ns"])
#     for col in selected_columns:
#         df_work[col] = _to_numeric_series(df_work[col])
#
#     delta_cam_ns = df_work["delta_cam_ns"].to_numpy(dtype=float)
#
#     meta_cols = [c for c in META_COLUMNS_PREFERRED if c in df_work.columns]
#     df_out = df_work.loc[:, meta_cols].copy()
#
#     for col in selected_columns:
#         raw = df_work[col].to_numpy(dtype=float)
#
#         kf_pos, smooth_pos, vel, acc = _filter_one_column(
#             raw=raw,
#             delta_cam_ns=delta_cam_ns,
#             kalman_eta=kalman_eta,
#             kalman_var=kalman_var,
#             savgol_window_length=savgol_window_length,
#             savgol_polyorder=savgol_polyorder,
#         )
#
#         df_out[f"{col}_unfiltered"] = raw
#         df_out[f"{col}_kf"] = kf_pos
#         df_out[f"{col}_filtered"] = smooth_pos
#         df_out[f"{col}_vel"] = vel
#         df_out[f"{col}_acc"] = acc
#
#     return df_out
#
#
# def _plot_selected_signals(
#     df_filtered: pd.DataFrame,
#     output_path: Path,
#     title: str,
# ) -> None:
#     if "delta_cam_ns" in df_filtered.columns:
#         t_s = _build_time_axis_seconds(
#             pd.to_numeric(df_filtered["delta_cam_ns"], errors="coerce").to_numpy(dtype=float)
#         )
#     else:
#         t_s = np.arange(len(df_filtered), dtype=float)
#
#     fig, axes = plt.subplots(
#         nrows=len(TARGET_COLUMNS),
#         ncols=1,
#         figsize=(14, 12),
#         sharex=True,
#     )
#
#     if len(TARGET_COLUMNS) == 1:
#         axes = [axes]
#
#     for ax, col in zip(axes, TARGET_COLUMNS):
#         raw_col = f"{col}_unfiltered"
#         kf_col = f"{col}_kf"
#         filt_col = f"{col}_filtered"
#
#         ax.plot(
#             t_s,
#             pd.to_numeric(df_filtered[raw_col], errors="coerce").to_numpy(dtype=float),
#             label="raw",
#             linewidth=1.0,
#             alpha=0.7,
#         )
#         ax.plot(
#             t_s,
#             pd.to_numeric(df_filtered[kf_col], errors="coerce").to_numpy(dtype=float),
#             label="kalman",
#             linewidth=1.0,
#             alpha=0.9,
#         )
#         ax.plot(
#             t_s,
#             pd.to_numeric(df_filtered[filt_col], errors="coerce").to_numpy(dtype=float),
#             label="kalman+savgol",
#             linewidth=1.4,
#         )
#
#         ax.set_ylabel(col)
#         ax.grid(True)
#         ax.legend(loc="best")
#
#     axes[-1].set_xlabel("t [s]")
#     fig.suptitle(title)
#     fig.tight_layout()
#     fig.savefig(output_path, dpi=150)
#     plt.close(fig)
#
#
# def main() -> int:
#     args = parse_args()
#
#     input_csv = args.input_csv.resolve()
#     output_dir = args.output_dir.resolve()
#
#     if not input_csv.exists():
#         raise FileNotFoundError(f"Eingabe-CSV nicht gefunden: {input_csv}")
#
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     df_in = _read_csv_auto(input_csv)
#     _validate_columns(df_in, ("delta_cam_ns", *TARGET_COLUMNS))
#
#     combinations = itertools.product(
#         args.kalman_eta_values,
#         args.kalman_var_values,
#         args.savgol_window_length_values,
#         args.savgol_polyorder_values,
#     )
#
#     for kalman_eta, kalman_var, sg_wl, sg_po in combinations:
#         combo_name = _combo_name(
#             kalman_eta=kalman_eta,
#             kalman_var=kalman_var,
#             savgol_window_length=sg_wl,
#             savgol_polyorder=sg_po,
#         )
#
#         print("=" * 100)
#         print(f"[RUN] {combo_name}")
#
#         try:
#             df_filtered = _build_reduced_output_df(
#                 df_in=df_in,
#                 selected_columns=TARGET_COLUMNS,
#                 kalman_eta=kalman_eta,
#                 kalman_var=kalman_var,
#                 savgol_window_length=sg_wl,
#                 savgol_polyorder=sg_po,
#             )
#         except Exception as exc:
#             print(f"[SKIP] Kombination fehlgeschlagen: {combo_name}")
#             print(f"       Grund: {exc}")
#             continue
#
#         output_csv = output_dir / f"{input_csv.stem}__{combo_name}__selected_filtered.csv"
#         df_filtered.to_csv(output_csv, sep=",", decimal=".", index=False)
#
#         output_plot = output_dir / f"{input_csv.stem}__{combo_name}__selected_plot.png"
#         _plot_selected_signals(
#             df_filtered=df_filtered,
#             output_path=output_plot,
#             title=combo_name,
#         )
#
#         print(f"CSV gespeichert:  {output_csv}")
#         print(f"Plot gespeichert: {output_plot}")
#
#     print("=" * 100)
#     print("Fertig.")
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())
#
# #
# #
# #
# # import argparse
# # import itertools
# # from pathlib import Path
# #
# # import numpy as np
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # from scipy.signal import savgol_filter
# #
# #
# # TARGET_COLUMNS = [
# #     "ball_x_mm",
# #     "ball_y_mm",
# #     "bar_3_b_y_trans_mm",
# #     "bar_3_b_angle_combined_unwrapped_deg",
# # ]
# #
# #
# # def parse_args() -> argparse.Namespace:
# #     parser = argparse.ArgumentParser(
# #         description=(
# #             "Iteriert über verschiedene Kalman- und Savitzky-Golay-"
# #             "Parameterkombinationen, filtert ausgewählte Spalten einer CSV "
# #             "und speichert pro Kombination eine gefilterte CSV sowie einen Plot."
# #         )
# #     )
# #
# #     parser.add_argument(
# #         "--input-csv",
# #         type=Path,
# #         required=True,
# #         help="Pfad zur Eingabe-CSV",
# #     )
# #     parser.add_argument(
# #         "--output-dir",
# #         type=Path,
# #         required=True,
# #         help="Pfad zum Ausgabeordner für gefilterte CSVs und Plots",
# #     )
# #
# #     parser.add_argument(
# #         "--kalman-eta-values",
# #         type=float,
# #         nargs="+",
# #         default=[1000.0, 5000.0, 10000.0],
# #         help="Liste von Kalman-eta-Werten",
# #     )
# #     parser.add_argument(
# #         "--kalman-var-values",
# #         type=float,
# #         nargs="+",
# #         default=[0.001, 0.01, 0.1],
# #         help="Liste von Kalman-var-Werten",
# #     )
# #     parser.add_argument(
# #         "--savgol-window-length-values",
# #         type=int,
# #         nargs="+",
# #         default=[7, 11, 21],
# #         help="Liste von Savitzky-Golay window_length-Werten (ungerade)",
# #     )
# #     parser.add_argument(
# #         "--savgol-polyorder-values",
# #         type=int,
# #         nargs="+",
# #         default=[2, 3, 4],
# #         help="Liste von Savitzky-Golay polyorder-Werten",
# #     )
# #
# #     return parser.parse_args()
# #
# #
# # def ensure_required_columns(df: pd.DataFrame) -> None:
# #     required = set(TARGET_COLUMNS) | {"delta_cam_ns"}
# #     missing = sorted(required - set(df.columns))
# #     if missing:
# #         raise ValueError(
# #             "Die Eingabe-CSV enthält nicht alle benötigten Spalten. "
# #             f"Fehlend: {missing}"
# #         )
# #
# #
# # def build_time_axis_seconds(df: pd.DataFrame) -> np.ndarray:
# #     """
# #     Erzeugt eine Zeitachse in Sekunden aus delta_cam_ns.
# #     t[0] = 0
# #     t[i] = Summe(delta_cam_ns[1..i]) * 1e-9
# #     """
# #     delta_ns = pd.to_numeric(df["delta_cam_ns"], errors="coerce").to_numpy(dtype=float)
# #
# #     if len(delta_ns) == 0:
# #         return np.array([], dtype=float)
# #
# #     delta_s = delta_ns * 1e-9
# #     t = np.zeros(len(delta_s), dtype=float)
# #     if len(delta_s) > 1:
# #         t[1:] = np.cumsum(delta_s[1:])
# #
# #     return t
# #
# #
# # def interpolate_nans(y: np.ndarray) -> np.ndarray:
# #     """
# #     Füllt NaNs für die Filterung per linearer Interpolation auf.
# #     Randbereiche werden mit dem jeweils nächsten gültigen Wert extrapoliert.
# #     Falls alle Werte NaN sind, bleibt das Array unverändert.
# #     """
# #     y = np.asarray(y, dtype=float)
# #     out = y.copy()
# #
# #     finite_mask = np.isfinite(out)
# #     if not np.any(finite_mask):
# #         return out
# #
# #     x = np.arange(len(out), dtype=float)
# #     out[~finite_mask] = np.interp(x[~finite_mask], x[finite_mask], out[finite_mask])
# #     return out
# #
# #
# # def restore_original_nans(filtered: np.ndarray, raw: np.ndarray) -> np.ndarray:
# #     out = np.asarray(filtered, dtype=float).copy()
# #     raw = np.asarray(raw, dtype=float)
# #     out[~np.isfinite(raw)] = np.nan
# #     return out
# #
# #
# # def kalman_filter_1d(z: np.ndarray, eta: float, var: float) -> np.ndarray:
# #     """
# #     Einfacher 1D-Kalman-Filter mit Random-Walk-Modell:
# #         x_k = x_{k-1} + w
# #         z_k = x_k + v
# #     eta ~ Prozessrauschen
# #     var ~ Messrauschen
# #     """
# #     z = np.asarray(z, dtype=float)
# #
# #     if len(z) == 0:
# #         return z.copy()
# #
# #     z_filled = interpolate_nans(z)
# #
# #     x_est = np.zeros_like(z_filled, dtype=float)
# #     p_est = np.zeros_like(z_filled, dtype=float)
# #
# #     # Initialisierung
# #     x_est[0] = z_filled[0]
# #     p_est[0] = 1.0
# #
# #     q = float(eta)
# #     r = float(var)
# #
# #     for k in range(1, len(z_filled)):
# #         # Prediction
# #         x_pred = x_est[k - 1]
# #         p_pred = p_est[k - 1] + q
# #
# #         # Update
# #         k_gain = p_pred / (p_pred + r)
# #         x_est[k] = x_pred + k_gain * (z_filled[k] - x_pred)
# #         p_est[k] = (1.0 - k_gain) * p_pred
# #
# #     return restore_original_nans(x_est, z)
# #
# #
# # def apply_savgol(y: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
# #     y = np.asarray(y, dtype=float)
# #
# #     if len(y) == 0:
# #         return y.copy()
# #
# #     if window_length <= 0:
# #         raise ValueError("window_length muss > 0 sein.")
# #     if window_length % 2 == 0:
# #         raise ValueError("window_length muss ungerade sein.")
# #     if polyorder < 0:
# #         raise ValueError("polyorder muss >= 0 sein.")
# #     if polyorder >= window_length:
# #         raise ValueError("polyorder muss kleiner als window_length sein.")
# #
# #     # Falls die Zeitreihe kürzer ist als das Fenster, Kombination überspringen
# #     if len(y) < window_length:
# #         raise ValueError(
# #             f"window_length={window_length} ist größer als die Signal-Länge={len(y)}."
# #         )
# #
# #     y_filled = interpolate_nans(y)
# #     y_sg = savgol_filter(
# #         y_filled,
# #         window_length=window_length,
# #         polyorder=polyorder,
# #         mode="interp",
# #     )
# #     return restore_original_nans(y_sg, y)
# #
# #
# # def filter_selected_columns(
# #     df: pd.DataFrame,
# #     kalman_eta: float,
# #     kalman_var: float,
# #     savgol_window_length: int,
# #     savgol_polyorder: int,
# # ) -> pd.DataFrame:
# #     out_df = df.copy()
# #
# #     for col in TARGET_COLUMNS:
# #         raw = pd.to_numeric(out_df[col], errors="coerce").to_numpy(dtype=float)
# #
# #         y_kf = kalman_filter_1d(raw, eta=kalman_eta, var=kalman_var)
# #         y_kf_sg = apply_savgol(
# #             y_kf,
# #             window_length=savgol_window_length,
# #             polyorder=savgol_polyorder,
# #         )
# #
# #         out_df[col] = y_kf_sg
# #
# #     return out_df
# #
# #
# # def combo_name(
# #     kalman_eta: float,
# #     kalman_var: float,
# #     savgol_window_length: int,
# #     savgol_polyorder: int,
# # ) -> str:
# #     def fmt_float(x: float) -> str:
# #         return str(x).replace(".", "p")
# #
# #     return (
# #         f"kf_eta_{fmt_float(kalman_eta)}"
# #         f"__kf_var_{fmt_float(kalman_var)}"
# #         f"__sg_wl_{savgol_window_length}"
# #         f"__sg_po_{savgol_polyorder}"
# #     )
# #
# #
# # def plot_comparison(
# #     raw_df: pd.DataFrame,
# #     filtered_df: pd.DataFrame,
# #     t_s: np.ndarray,
# #     title: str,
# #     output_path: Path,
# # ) -> None:
# #     fig, axes = plt.subplots(
# #         nrows=len(TARGET_COLUMNS),
# #         ncols=1,
# #         figsize=(14, 10),
# #         sharex=True,
# #     )
# #
# #     if len(TARGET_COLUMNS) == 1:
# #         axes = [axes]
# #
# #     for ax, col in zip(axes, TARGET_COLUMNS):
# #         raw = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=float)
# #         filt = pd.to_numeric(filtered_df[col], errors="coerce").to_numpy(dtype=float)
# #
# #         ax.plot(t_s, raw, label="raw", linewidth=1.0, alpha=0.8)
# #         ax.plot(t_s, filt, label="filtered", linewidth=1.5)
# #         ax.set_ylabel(col)
# #         ax.grid(True)
# #         ax.legend(loc="best")
# #
# #     axes[-1].set_xlabel("t [s]")
# #     fig.suptitle(title)
# #     fig.tight_layout()
# #     fig.savefig(output_path, dpi=150)
# #     plt.close(fig)
# #
# #
# # def main() -> int:
# #     args = parse_args()
# #
# #     input_csv = args.input_csv.resolve()
# #     output_dir = args.output_dir.resolve()
# #     output_dir.mkdir(parents=True, exist_ok=True)
# #
# #     if not input_csv.exists():
# #         raise FileNotFoundError(f"Eingabe-CSV nicht gefunden: {input_csv}")
# #
# #     raw_df = pd.read_csv(input_csv)
# #     ensure_required_columns(raw_df)
# #
# #     t_s = build_time_axis_seconds(raw_df)
# #     base_name = input_csv.stem
# #
# #     combinations = itertools.product(
# #         args.kalman_eta_values,
# #         args.kalman_var_values,
# #         args.savgol_window_length_values,
# #         args.savgol_polyorder_values,
# #     )
# #
# #     for kalman_eta, kalman_var, sg_wl, sg_po in combinations:
# #         # Ungültige SavGol-Kombinationen überspringen
# #         if sg_wl % 2 == 0:
# #             print(
# #                 f"[SKIP] window_length={sg_wl} ist gerade und daher ungültig."
# #             )
# #             continue
# #         if sg_po >= sg_wl:
# #             print(
# #                 f"[SKIP] polyorder={sg_po} muss kleiner als window_length={sg_wl} sein."
# #             )
# #             continue
# #         if len(raw_df) < sg_wl:
# #             print(
# #                 f"[SKIP] window_length={sg_wl} ist größer als die Signal-Länge={len(raw_df)}."
# #             )
# #             continue
# #
# #         name = combo_name(
# #             kalman_eta=kalman_eta,
# #             kalman_var=kalman_var,
# #             savgol_window_length=sg_wl,
# #             savgol_polyorder=sg_po,
# #         )
# #
# #         combo_dir = output_dir / name
# #         combo_dir.mkdir(parents=True, exist_ok=True)
# #
# #         print("=" * 100)
# #         print(f"[RUN] {name}")
# #
# #         filtered_df = filter_selected_columns(
# #             df=raw_df,
# #             kalman_eta=kalman_eta,
# #             kalman_var=kalman_var,
# #             savgol_window_length=sg_wl,
# #             savgol_polyorder=sg_po,
# #         )
# #
# #         output_csv = combo_dir / f"{base_name}__filtered__{name}.csv"
# #         filtered_df.to_csv(output_csv, index=False)
# #
# #         output_plot = combo_dir / f"{base_name}__plot__{name}.png"
# #         plot_comparison(
# #             raw_df=raw_df,
# #             filtered_df=filtered_df,
# #             t_s=t_s,
# #             title=name,
# #             output_path=output_plot,
# #         )
# #
# #         print(f"CSV gespeichert:  {output_csv}")
# #         print(f"Plot gespeichert: {output_plot}")
# #
# #     print("=" * 100)
# #     print("Fertig.")
# #
# #     return 0
# #
# #
# # if __name__ == "__main__":
# #     raise SystemExit(main())