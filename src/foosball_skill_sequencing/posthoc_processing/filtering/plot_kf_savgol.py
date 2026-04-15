from __future__ import annotations

from pathlib import Path
from math import ceil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .filter_kf_savgol import TARGET_COLUMNS, _read_csv_auto, _to_numeric_series


def _build_time_axis(df: pd.DataFrame) -> np.ndarray:
    if "delta_cam_ns" not in df.columns:
        return np.arange(len(df), dtype=float)

    delta_cam_ns = _to_numeric_series(df["delta_cam_ns"]).to_numpy(dtype=float)
    dt_s = delta_cam_ns * 1e-9
    invalid = ~np.isfinite(dt_s) | (dt_s <= 0.0)
    dt_s[invalid] = 1.0 / 250.0

    t = np.zeros(len(dt_s), dtype=float)
    if len(dt_s) > 1:
        t[1:] = np.cumsum(dt_s[1:])
    return t


def plot_filter_results(
    filtered_csv: str | Path,
    save_dir: str | Path | None = None,
    show: bool = True,
) -> list[Path]:
    filtered_csv = Path(filtered_csv).resolve()
    df = _read_csv_auto(filtered_csv)

    for col in ["delta_cam_ns", *TARGET_COLUMNS]:
        if col in df.columns:
            df[col] = _to_numeric_series(df[col])

    time_s = _build_time_axis(df)

    output_dir = Path(save_dir).resolve() if save_dir is not None else filtered_csv.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []

    ncols = 2
    nrows = ceil(len(TARGET_COLUMNS) / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, 3.8 * nrows), squeeze=False)
    axes_flat = axes.flatten()

    for ax, col in zip(axes_flat, TARGET_COLUMNS):
        raw_col = f"{col}_unfiltered"
        kf_col = f"{col}_kf"

        if raw_col in df.columns:
            ax.plot(
                time_s,
                _to_numeric_series(df[raw_col]).to_numpy(dtype=float),
                label="unfiltered",
            )

        # if kf_col in df.columns:
        #     ax.plot(
        #         time_s,
        #         _to_numeric_series(df[kf_col]).to_numpy(dtype=float),
        #         label="kalman",
        #     )

        if col in df.columns:
            ax.plot(
                time_s,
                _to_numeric_series(df[col]).to_numpy(dtype=float),
                label="kf+savgol",
            )

        ax.set_title(col)
        ax.set_xlabel("time [s]")
        ax.grid(True)
        ax.legend()

    for j in range(len(TARGET_COLUMNS), len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle("Vergleich ungefiltert vs. Kalman vs. Kalman+SavGol", fontsize=14)
    fig.tight_layout()

    overview_path = output_dir / f"{filtered_csv.stem}_filter_comparison_overview.png"
    fig.savefig(overview_path, dpi=150, bbox_inches="tight")
    saved_paths.append(overview_path)

    if show:
        plt.show()
    else:
        plt.close(fig)

    return saved_paths