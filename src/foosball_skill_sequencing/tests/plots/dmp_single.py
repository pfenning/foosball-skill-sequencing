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
    load_time_series,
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

OUTPUT_DIR = Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\dmp_auswertung\fit_vgl_004_024")

TIME_COLUMN = "t_s"
# TIME_COLUMN = "delta_cam_ns"

# Optionaler Zeitausschnitt:
# Beispiel: X_LIMIT_S = (0.0, 2.5)
# None -> gesamter Zeitbereich
X_LIMIT_S: Optional[Tuple[float, float]] = None

N_TIME_TICKS = 4


# ============================================================
# 2) Dateien
# ============================================================

# ------------------------------------------------------------
# Skill 004: Rotation
# ------------------------------------------------------------

SKILL_004_INPUT_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_004\rbf25_gain5p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)

SKILL_004_DMP_RBF1000_GAIN10_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_004\rbf1000_gain10p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)

SKILL_004_DMP_RBF25_GAIN5_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_004\rbf25_gain5p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)


# ------------------------------------------------------------
# Skill 024: Translation
# ------------------------------------------------------------

SKILL_024_INPUT_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_024\rbf25_gain5p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)

SKILL_024_DMP_RBF1000_GAIN10_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_024\rbf1000_gain10p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)

SKILL_024_DMP_RBF25_GAIN5_FILE = Path(
    r"D:\Graphiken_Ausarbeitung\dmp_fitting_vgl\skill_024\rbf25_gain5p0_tau1p0_ws1p0_gaussian\dmp_rollout.csv"
)


# ============================================================
# 3) Spaltennamen
# ============================================================

# ------------------------------------------------------------
# Gefilterte Eingangstrajektorien
# ------------------------------------------------------------

SKILL_004_INPUT_ROTATION_COLUMN = "input_rotation_rad"
SKILL_024_INPUT_TRANSLATION_COLUMN = "input_translation_m"


# ------------------------------------------------------------
# DMP-Rollouts
# ------------------------------------------------------------

SKILL_004_ROLLOUT_ROTATION_COLUMN = "rollout_rotation_rad"

# Achtung:
# Du hast "rollout_translation_rad" angegeben.
# Für Translation wäre semantisch eher "rollout_translation_m" erwartbar.
# Das Skript verwendet exakt deine Angabe.
SKILL_024_ROLLOUT_TRANSLATION_COLUMN = "rollout_translation_m"


# ============================================================
# 4) Kurven- und Plot-Spezifikation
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
    width: str
    aspect: str
    title: str
    ylabel: str
    curves: List[CurveSpec]


SKILL_004_ROTATION_PLOT = PlotSpec(
    output_name="skill_004_rotation_dmp_fit",
    width="subfigure",
    aspect="16:9",
    title="Skill 004: Rotation",
    ylabel=r"$\theta$ [rad]",
    curves=[
        CurveSpec(
            path=SKILL_004_INPUT_FILE,
            column=SKILL_004_INPUT_ROTATION_COLUMN,
            label="Trajektorie",
            color=COLORS["raw"],
            linewidth=LINEWIDTHS["raw"],
            zorder=1,
        ),
        CurveSpec(
            path=SKILL_004_DMP_RBF1000_GAIN10_FILE,
            column=SKILL_004_ROLLOUT_ROTATION_COLUMN,
            label=r"DMP:[$N=1000,\ G=10$]",
            color=COLORS["green"],
            linewidth=LINEWIDTHS["main"],
            zorder=3,
        ),
        CurveSpec(
            path=SKILL_004_DMP_RBF25_GAIN5_FILE,
            column=SKILL_004_ROLLOUT_ROTATION_COLUMN,
            label=r"DMP: [$N=25,\ G=5$]",
            color=COLORS["red"],
            linewidth=LINEWIDTHS["main"],
            zorder=4,
        ),
    ],
)


SKILL_024_TRANSLATION_PLOT = PlotSpec(
    output_name="skill_024_translation_dmp_fit",
    width="subfigure",
    aspect="16:9",
    title="Skill 024: Translation",
    ylabel=r"$y$ [m]",
    curves=[
        CurveSpec(
            path=SKILL_024_INPUT_FILE,
            column=SKILL_024_INPUT_TRANSLATION_COLUMN,
            label="Trajektorie",
            color=COLORS["raw"],
            linewidth=LINEWIDTHS["raw"],
            zorder=1,
        ),
        CurveSpec(
            path=SKILL_024_DMP_RBF1000_GAIN10_FILE,
            column=SKILL_024_ROLLOUT_TRANSLATION_COLUMN,
            label=r"DMP: [$N=1000,\ G=10]$",
            color=COLORS["green"],
            linewidth=LINEWIDTHS["main"],
            zorder=3,
        ),
        CurveSpec(
            path=SKILL_024_DMP_RBF25_GAIN5_FILE,
            column=SKILL_024_ROLLOUT_TRANSLATION_COLUMN,
            label=r"DMP: [$N=25,\ G=5]$",
            color=COLORS["red"],
            linewidth=LINEWIDTHS["main"],
            zorder=4,
        ),
    ],
)


PLOTS: List[PlotSpec] = [
    SKILL_004_ROTATION_PLOT,
    SKILL_024_TRANSLATION_PLOT,
]


# ============================================================
# 5) Hilfsfunktionen
# ============================================================

def load_series_with_existing_time(
    csv_path: Path,
    value_column: str,
    time_column: str = "t_s",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lädt eine Zeitreihe mit bereits vorhandener Zeitspalte.

    Wichtig:
    - time_column enthält absolute Zeitstempel in Sekunden.
    - Es findet KEINE Rekonstruktion aus delta_cam_ns statt.
    - NaN-Werte in der Wertespalte bleiben erhalten.
    """

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV-Datei nicht gefunden: {csv_path}")

    df_head = pd.read_csv(csv_path, nrows=0)

    missing = [
        col for col in [time_column, value_column]
        if col not in df_head.columns
    ]

    if missing:
        raise KeyError(
            f"Fehlende Spalten in Datei:\n"
            f"{csv_path}\n"
            f"Fehlende Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df_head.columns)}"
        )

    df = pd.read_csv(csv_path, usecols=[time_column, value_column])

    t_s = pd.to_numeric(df[time_column], errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(df[value_column], errors="coerce").to_numpy(dtype=float)

    if len(t_s) != len(y):
        raise ValueError(
            f"Längenfehler: len(t_s)={len(t_s)}, len(y)={len(y)} "
            f"für Datei {csv_path}"
        )

    if np.isnan(t_s).any():
        raise ValueError(
            f"Die Zeitspalte {time_column} enthält NaN-Werte in Datei:\n{csv_path}"
        )

    y = y.copy()
    y[~np.isfinite(y)] = np.nan

    return t_s, y



def get_time_limit_from_plot(spec: PlotSpec) -> Tuple[float, float]:
    """
    Bestimmt den Zeitbereich aus der ersten Kurve eines Plots.
    Das ist hier die gefilterte Eingangstrajektorie.
    """

    if X_LIMIT_S is not None:
        return X_LIMIT_S

    reference_curve = spec.curves[0]

    t_s, _ = load_series_with_existing_time(
        csv_path=reference_curve.path,
        value_column=reference_curve.column,
        time_column=TIME_COLUMN,
    )

    return float(t_s[0]), float(t_s[-1])


def plot_one(spec: PlotSpec) -> None:
    fig, ax = new_figure(
        width=spec.width,
        aspect=spec.aspect,
    )

    xlim = get_time_limit_from_plot(spec)

    for curve in spec.curves:
        t_s, y = load_series_with_existing_time(
            csv_path=curve.path,
            value_column=curve.column,
            time_column=TIME_COLUMN,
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
        grid=True,
        box=True,
    )

    set_time_ticks(ax, n_ticks=N_TIME_TICKS)

    save_figure(
        fig=fig,
        output_path=OUTPUT_DIR / f"{spec.output_name}.pdf",
        dpi=300,
        tight=False,
    )


def build_legend_handles_and_labels() -> tuple[list, list]:
    """
    Erstellt unabhängige Legendeneinträge.
    Die Legende kann dadurch separat als PDF gespeichert werden.
    """

    labels = [
        "Trajektorie",
        r"DMP: [$N=1000,\ G=10]$",
        r"DMP: [$N=25,\ G=5]$",
    ]

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["raw"],
            linewidth=LINEWIDTHS["raw"],
            label=labels[0],
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["green"],
            linewidth=LINEWIDTHS["main"],
            label=labels[1],
        ),
        Line2D(
            [0],
            [0],
            color=COLORS["red"],
            linewidth=LINEWIDTHS["main"],
            label=labels[2],
        ),
    ]

    return handles, labels


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for spec in PLOTS:
        plot_one(spec)

    legend_handles, legend_labels = build_legend_handles_and_labels()

    save_standalone_legend(
        handles=legend_handles,
        labels=legend_labels,
        output_path=OUTPUT_DIR / "legend_dmp_fitting_comparison.pdf",
        width="wide",
        ncol=3,
        height_in=0.35,
        dpi=300,
    )


if __name__ == "__main__":
    main()