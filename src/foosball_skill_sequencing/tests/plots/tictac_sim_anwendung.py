from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_template import (
    setup_thesis_matplotlib,
    new_figure,
    save_figure,
    save_standalone_legend,
    style_axis,
    set_time_ticks,
    COLORS,
    LINEWIDTHS,
)


# ============================================================
# 0) Template laden
# ============================================================

setup_thesis_matplotlib()


# ============================================================
# 1) Globale Einstellungen
# ============================================================

OUTPUT_DIR = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Verteidigung\Graphiken usw\Folie-16_Sim-Anwendung\tic-tac"
)

TIME_REFERENCE_COLUMN = "t_s"
N_TIME_TICKS_FULL = 5
N_TIME_TICKS_SUBFIG = 4

# Optional globale x-Achse
# None -> vollständige t_s-Zeitbasis
X_LIMIT_S: Optional[Tuple[float, float]] = None

# Optionale y-Limits
TRANSLATION_Y_LIMIT: Optional[Tuple[float, float]] = None
BALL_X_Y_LIMIT: Optional[Tuple[float, float]] = None
BALL_Y_Y_LIMIT: Optional[Tuple[float, float]] = None


# ============================================================
# 2) Dateien
# ============================================================

# Zeitreferenz: enthält t_s
DMP_OFFLINE_ROLLOUT_FILE = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\k5_tic_tac\2026-02-12_17-53-59_DMP_offline_rollout_after_sim.csv"
)

# Simulationslog
SIM_LOG_FILE = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\k5_tic_tac\2026-02-12_17-53-59_SIM_log.csv"
)


# ============================================================
# 3) Spalten
# ============================================================

# Translation der Stange
SRC_TRANSLATION_COLUMN = "src_prismatic_pos"
POST_TRANSLATION_COLUMN = "post_rod_prismatic_pos"

# Ballposition x
SRC_BALL_X_COLUMN = "src_ball_pos_x"
POST_BALL_X_COLUMN = "post_ball_x"

# Ballposition y
SRC_BALL_Y_COLUMN = "src_ball_pos_y"
POST_BALL_Y_COLUMN = "post_ball_y"


# ============================================================
# 4) Labels und Farben
# ============================================================

# SRC_LABEL = "Trajektorie"
# POST_LABEL = "DMP-Anwendung"
#
# SRC_COLOR = COLORS["raw"]
# POST_COLOR = COLORS["blue"]
#
# SRC_LINEWIDTH = LINEWIDTHS["raw"]
# POST_LINEWIDTH = LINEWIDTHS["main"]

SRC_LABEL = "Rohtrajektorie"
POST_LABEL = "DMP-Anwendung"

SRC_COLOR =  "#ff950e"      # dunkles Grau
POST_COLOR = "#25698A"     # dunkles Blau

SRC_LINEWIDTH = LINEWIDTHS["raw"]
POST_LINEWIDTH = LINEWIDTHS["main"]


# ============================================================
# 5) Datenstrukturen
# ============================================================

@dataclass
class CurveSpec:
    path: Path
    column: str
    label: str
    color: str
    linewidth: float
    zorder: int


@dataclass
class PlotSpec:
    output_name: str
    title: str
    ylabel: str
    width: str
    aspect: str
    n_time_ticks: int
    ylim: Optional[Tuple[float, float]]
    curves: List[CurveSpec]


TRANSLATION_PLOT = PlotSpec(
    output_name="translation_skill_simulation_translation_full",
    title="Stangentranslation",
    ylabel=r"$y$ [m]",
    width="full",
    aspect="32:9",
    n_time_ticks=N_TIME_TICKS_FULL,
    ylim=TRANSLATION_Y_LIMIT,
    curves=[
        CurveSpec(
            path=SIM_LOG_FILE,
            column=SRC_TRANSLATION_COLUMN,
            label=SRC_LABEL,
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            zorder=1,
        ),
        CurveSpec(
            path=SIM_LOG_FILE,
            column=POST_TRANSLATION_COLUMN,
            label=POST_LABEL,
            color=POST_COLOR,
            linewidth=POST_LINEWIDTH,
            zorder=3,
        ),
    ],
)


BALL_X_PLOT = PlotSpec(
    output_name="translation_skill_simulation_ball_x",
    title="Ballposition x",
    ylabel=r"$x_\mathrm{B}$ [m]",
    width="subfigure",
    aspect="16:9",
    n_time_ticks=N_TIME_TICKS_SUBFIG,
    ylim=BALL_X_Y_LIMIT,
    curves=[
        CurveSpec(
            path=SIM_LOG_FILE,
            column=SRC_BALL_X_COLUMN,
            label=SRC_LABEL,
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            zorder=1,
        ),
        CurveSpec(
            path=SIM_LOG_FILE,
            column=POST_BALL_X_COLUMN,
            label=POST_LABEL,
            color=POST_COLOR,
            linewidth=POST_LINEWIDTH,
            zorder=3,
        ),
    ],
)


BALL_Y_PLOT = PlotSpec(
    output_name="translation_skill_simulation_ball_y",
    title="Ballposition y",
    ylabel=r"$y_\mathrm{B}$ [m]",
    width="subfigure",
    aspect="16:9",
    n_time_ticks=N_TIME_TICKS_SUBFIG,
    ylim=BALL_Y_Y_LIMIT,
    curves=[
        CurveSpec(
            path=SIM_LOG_FILE,
            column=SRC_BALL_Y_COLUMN,
            label=SRC_LABEL,
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            zorder=1,
        ),
        CurveSpec(
            path=SIM_LOG_FILE,
            column=POST_BALL_Y_COLUMN,
            label=POST_LABEL,
            color=POST_COLOR,
            linewidth=POST_LINEWIDTH,
            zorder=3,
        ),
    ],
)


PLOTS = [
    TRANSLATION_PLOT,
    BALL_X_PLOT,
    BALL_Y_PLOT,
]


# ============================================================
# 6) Ladefunktionen
# ============================================================

def require_columns(csv_path: Path, columns: List[str]) -> None:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV-Datei nicht gefunden: {csv_path}")

    df_head = pd.read_csv(csv_path, nrows=0)
    missing = [col for col in columns if col not in df_head.columns]

    if missing:
        raise KeyError(
            f"Fehlende Spalten in Datei:\n"
            f"{csv_path}\n"
            f"Fehlende Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df_head.columns)}"
        )


def load_reference_time() -> np.ndarray:
    """
    Lädt die gemeinsame Zeitbasis aus dem Offline-DMP-Rollout.

    Wichtig:
    - t_s ist bereits vorhanden.
    - Es findet keine Rekonstruktion aus delta_cam_ns statt.
    """

    require_columns(DMP_OFFLINE_ROLLOUT_FILE, [TIME_REFERENCE_COLUMN])

    df = pd.read_csv(
        DMP_OFFLINE_ROLLOUT_FILE,
        usecols=[TIME_REFERENCE_COLUMN],
    )

    t_s = pd.to_numeric(
        df[TIME_REFERENCE_COLUMN],
        errors="raise",
    ).to_numpy(dtype=float)

    if len(t_s) == 0:
        raise ValueError("Die Zeitreferenz t_s ist leer.")

    if not np.all(np.isfinite(t_s)):
        raise ValueError("Die Zeitreferenz t_s enthält NaN oder nicht-finite Werte.")

    if not np.all(np.diff(t_s) >= 0):
        raise ValueError("Die Zeitreferenz t_s ist nicht monoton steigend.")

    return t_s


def load_series_with_reference_time(
    csv_path: Path,
    value_column: str,
    t_reference_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lädt eine Datenreihe und koppelt sie an die externe t_s-Zeitbasis.
    Bei Längenabweichungen wird defensiv auf die kürzere Länge gekürzt.
    """

    require_columns(csv_path, [value_column])

    df = pd.read_csv(csv_path, usecols=[value_column])

    y = pd.to_numeric(
        df[value_column],
        errors="coerce",
    ).to_numpy(dtype=float)

    y = y.copy()
    y[~np.isfinite(y)] = np.nan

    if len(y) != len(t_reference_s):
        n = min(len(y), len(t_reference_s))

        print(
            "Warnung: Länge der Zeitbasis und Datenreihe unterscheiden sich.\n"
            f"Datei: {csv_path}\n"
            f"Spalte: {value_column}\n"
            f"len(t_s)={len(t_reference_s)}, len(y)={len(y)}\n"
            f"Es werden die ersten {n} Werte geplottet."
        )

        return t_reference_s[:n], y[:n]

    return t_reference_s, y


def determine_xlim(t_reference_s: np.ndarray) -> Tuple[float, float]:
    if X_LIMIT_S is not None:
        return X_LIMIT_S

    return float(t_reference_s[0]), float(t_reference_s[-1])


# ============================================================
# 7) Plot
# ============================================================

def plot_one(
    spec: PlotSpec,
    t_reference_s: np.ndarray,
) -> None:
    fig, ax = new_figure(
        width=spec.width,
        aspect=spec.aspect,
    )

    xlim = determine_xlim(t_reference_s)

    for curve in spec.curves:
        t_s, y = load_series_with_reference_time(
            csv_path=curve.path,
            value_column=curve.column,
            t_reference_s=t_reference_s,
        )

        ax.plot(
            t_s,
            y,
            label=curve.label,
            color=curve.color,
            linewidth=curve.linewidth,
            zorder=curve.zorder,
        )

    style_axis(
        ax=ax,
        xlabel="Zeit [s]",
        ylabel=spec.ylabel,
        title=spec.title,
        xlim=xlim,
        ylim=spec.ylim,
        grid=True,
        box=True,
    )

    set_time_ticks(ax, n_ticks=spec.n_time_ticks)

    if spec.ylim is not None:
        ax.set_ylim(spec.ylim)
        ax.autoscale(enable=False, axis="y")

    save_figure(
        fig=fig,
        output_path=OUTPUT_DIR / f"{spec.output_name}.pdf",
        dpi=300,
        tight=False,
    )

#
# def build_legend_handles_and_labels() -> tuple[list, list]:
#     labels = [
#         SRC_LABEL,
#         POST_LABEL,
#     ]
#
#     handles = [
#         Line2D(
#             [0],
#             [0],
#             color=SRC_COLOR,
#             linewidth=SRC_LINEWIDTH,
#             label=SRC_LABEL,
#         ),
#         Line2D(
#             [0],
#             [0],
#             color=POST_COLOR,
#             linewidth=POST_LINEWIDTH,
#             label=POST_LABEL,
#         ),
#     ]
#
#     return handles, labels
def build_legend_handles_and_labels() -> tuple[list, list]:
    labels = [
        SRC_LABEL,
        POST_LABEL,
    ]

    handles = [
        Line2D(
            [0],
            [0],
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            label=SRC_LABEL,
        ),
        Line2D(
            [0],
            [0],
            color=POST_COLOR,
            linewidth=POST_LINEWIDTH,
            label=POST_LABEL,
        ),
    ]

    return handles, labels


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    t_reference_s = load_reference_time()

    for spec in PLOTS:
        plot_one(
            spec=spec,
            t_reference_s=t_reference_s,
        )

    legend_handles, legend_labels = build_legend_handles_and_labels()

    save_standalone_legend(
        handles=legend_handles,
        labels=legend_labels,
        output_path=OUTPUT_DIR / "legend_translation_skill_simulation.pdf",
        width="wide",
        ncol=2,
        height_in=0.35,
        dpi=300,
    )


if __name__ == "__main__":
    main()