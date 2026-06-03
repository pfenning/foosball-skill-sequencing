from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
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

OUTPUT_DIR = Path(r"D:\Graphiken_Ausarbeitung\kalman_filter_Ausarbeitung")

TIME_COLUMN = "delta_cam_ns"

# Optionaler Zeitausschnitt.
# Beispiel:
# X_LIMIT_S = (0.0, 2.5)
# oder None für gesamten Zeitbereich.
X_LIMIT_S: Optional[Tuple[float, float]] = None

N_TIME_TICKS = 4


# ============================================================
# 2) Dateien
# ============================================================

# Hinweis:
# Diese Datei nutzt du für die ungefilterten Spalten.
# Das ist okay, sofern die *_unfiltered_unfiltered-Spalten dort enthalten sind.
RAW_CSV = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_kalman\2026-02-12_17-21-09_trimmed__kf_eta_1p0__kf_var_0p01__sg_wl_17__sg_po_4__selected_filtered.csv"
)

KF_FILES = [
    # {
    #     "path": Path(
    #         r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_kalman\2026-02-12_17-21-09_trimmed__kf_eta_1p0__kf_var_0p01__sg_wl_17__sg_po_4__selected_filtered.csv"
    #     ),
    #     "label": r"$\eta=1{,}0,\ \mathrm{var}=0{,}01$",
    #     "color": COLORS["blue"],
    # },
    {
        "path": Path(
            r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_kalman\2026-02-12_17-21-09_trimmed__kf_eta_1p0__kf_var_10p0__sg_wl_17__sg_po_4__selected_filtered.csv"
        ),
        # "label": r"$\eta=1{,}0,\ \mathrm{var}=10{,}0$",
        "label": r"$[\eta=1{,}0,\ \mathrm{var}=10{,}0]$",
        "color": COLORS["purple"],
    },
    {
        "path": Path(
            r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_kalman\2026-02-12_17-21-09_trimmed__kf_eta_1000p0__kf_var_1p0__sg_wl_17__sg_po_4__selected_filtered.csv"
        ),
        "label": r"$[\eta=1000,\ \mathrm{var}=1{,}0]$",
        # "label": r"$\eta=1000,\ \mathrm{var}=1{,}0$",
        "color": COLORS["green"],
    },
]


# ============================================================
# 3) Spaltennamen
# ============================================================

BALL_RAW_COLUMN = "ball_x_mm_unfiltered_unfiltered"
BALL_KF_COLUMN = "ball_x_mm_unfiltered_kf"

ANGLE_RAW_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_unfiltered"
ANGLE_KF_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_kf"

VEL_RAW_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_unfiltered_vel"
VEL_KF_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_vel"


# ============================================================
# 4) Plot- und Kurvenspezifikation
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
    raw_column: str
    filtered_column: str
    raw_on_top: bool = False
    legend: bool = False


# PLOTS: List[PlotSpec] = [
#     PlotSpec(
#         output_name="ball_x_position",
#         width="wide",          # LaTeX: \includegraphics[width=0.95\textwidth]{...}
#         aspect="32:9",
#         ylabel=r"$x_\mathrm{Ball}$ / mm",
#         raw_column=BALL_RAW_COLUMN,
#         filtered_column=BALL_KF_COLUMN,
#         raw_on_top=True,
#         legend=True,
#     ),
#     PlotSpec(
#         output_name="bar_rotation",
#         width="subfigure",     # LaTeX: subfigure mit 0.48\textwidth
#         aspect="16:9",
#         ylabel=r"$\theta$ / °",
#         raw_column=ANGLE_RAW_COLUMN,
#         filtered_column=ANGLE_KF_COLUMN,
#         raw_on_top=False,
#         legend=True,
#     ),
#     PlotSpec(
#         output_name="bar_angular_velocity",
#         width="subfigure",     # LaTeX: subfigure mit 0.48\textwidth
#         aspect="16:9",
#         ylabel=r"$\dot{\theta}$ / ° s$^{-1}$",
#         raw_column=VEL_RAW_COLUMN,
#         filtered_column=VEL_KF_COLUMN,
#         raw_on_top=False,
#         legend=True,
#     ),
# ]
PLOTS: List[PlotSpec] = [
    PlotSpec(
        output_name="ball_x_position",
        width="full",
        aspect="32:9",
        title="Ballposition",
        ylabel=r"$x_\mathrm{B}$ [mm]",
        raw_column=BALL_RAW_COLUMN,
        filtered_column=BALL_KF_COLUMN,
        raw_on_top=True,
        legend=False,
    ),
    PlotSpec(
        output_name="bar_rotation",
        width="subfigure",
        aspect="16:9",
        title="Rotation",
        ylabel=r"$\theta$ [°]",
        raw_column=ANGLE_RAW_COLUMN,
        filtered_column=ANGLE_KF_COLUMN,
        raw_on_top=False,
        legend=False,
    ),
    PlotSpec(
        output_name="bar_angular_velocity",
        width="subfigure",
        aspect="16:9",
        title="Drehgeschwindigkeit",
        ylabel=r"$\dot{\theta}$ [° s$^{-1}]$",
        raw_column=VEL_RAW_COLUMN,
        filtered_column=VEL_KF_COLUMN,
        raw_on_top=False,
        legend=False,
    ),
]


# ============================================================
# 5) Hilfsfunktionen
# ============================================================

def build_curves_for_plot(spec: PlotSpec) -> List[CurveSpec]:
    """
    Baut für einen konkreten Plot die Kurvenliste.

    Die Rohtrajektorie bekommt immer COLORS["raw"] = #fdca00.
    Bei raw_on_top=True wird sie zuletzt sichtbar über den anderen Kurven gezeichnet.
    """

    raw_curve = CurveSpec(
        path=RAW_CSV,
        column=spec.raw_column,
        label="Rohtrajektorie",
        color=COLORS["raw"],
        linewidth=LINEWIDTHS["raw"],
        zorder=10 if spec.raw_on_top else 2,
    )

    filtered_curves = []

    for item in KF_FILES:
        filtered_curves.append(
            CurveSpec(
                path=item["path"],
                column=spec.filtered_column,
                label=item["label"],
                color=item["color"],
                linewidth=LINEWIDTHS["main"],
                zorder=2 if spec.raw_on_top else 3,
            )
        )

    if spec.raw_on_top:
        # Gefilterte Kurven zuerst, Rohtrajektorie zuletzt.
        return filtered_curves + [raw_curve]

    # Rohtrajektorie zuerst, gefilterte Kurven danach.
    return [raw_curve] + filtered_curves


def get_time_limit_from_first_curve(curves: List[CurveSpec]) -> Tuple[float, float]:
    """
    Bestimmt die x-Achse aus der ersten Kurve.
    Für deine Kalman-Dateien sollte die Zeitbasis identisch sein.
    """

    if X_LIMIT_S is not None:
        return X_LIMIT_S

    t_s, _ = load_time_series(
        csv_path=curves[0].path,
        value_column=curves[0].column,
        time_column=TIME_COLUMN,
    )

    return float(t_s[0]), float(t_s[-1])


# def plot_one(spec: PlotSpec) -> None:
#     curves = build_curves_for_plot(spec)
#
#     fig, ax = new_figure(
#         width=spec.width,
#         aspect=spec.aspect,
#     )
#
#     handles_by_label = {}
#
#     for curve in curves:
#         t_s, y = load_time_series(
#             csv_path=curve.path,
#             value_column=curve.column,
#             time_column=TIME_COLUMN,
#         )
#
#         line, = ax.plot(
#             t_s,
#             y,
#             label=curve.label,
#             color=curve.color,
#             linewidth=curve.linewidth,
#             zorder=curve.zorder,
#         )
#
#         # Für die Legende pro Label nur einen Eintrag behalten.
#         handles_by_label[curve.label] = line
#
#     xlim = get_time_limit_from_first_curve(curves)
#
#     style_axis(
#         ax=ax,
#         xlabel="Zeit / s",
#         ylabel=spec.ylabel,
#         title=None,
#         xlim=xlim,
#         grid=True,
#     )
#
#     set_time_ticks(ax, n_ticks=N_TIME_TICKS)
#
#     if spec.legend:
#         # Fachlich gewünschte Legendenreihenfolge:
#         legend_labels = ["Rohtrajektorie"] + [item["label"] for item in KF_FILES]
#         legend_handles = [handles_by_label[label] for label in legend_labels]
#
#         ax.legend(
#             handles=legend_handles,
#             labels=legend_labels,
#             loc="best",
#         )
#
#     save_figure(
#         fig=fig,
#         output_path=OUTPUT_DIR / f"{spec.output_name}.pdf",
#         dpi=300,
#         tight=False,
#     )
def plot_one(spec: PlotSpec) -> None:
    curves = build_curves_for_plot(spec)

    fig, ax = new_figure(
        width=spec.width,
        aspect=spec.aspect,
    )

    for curve in curves:
        t_s, y = load_time_series(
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

    xlim = get_time_limit_from_first_curve(curves)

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

    # Keine Legende im Plot selbst.
    # Die gemeinsame Legende wird separat erzeugt.

    save_figure(
        fig=fig,
        output_path=OUTPUT_DIR / f"{spec.output_name}.pdf",
        dpi=300,
        tight=False,
    )


def build_legend_handles_and_labels() -> tuple[list, list]:
    """
    Erzeugt unabhängige Legendeneinträge.
    Dadurch müssen keine Handles aus bereits gespeicherten/geschlossenen Figures
    wiederverwendet werden.
    """

    labels = ["Rohtrajektorie"] + [item["label"] for item in KF_FILES]

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["raw"],
            linewidth=LINEWIDTHS["raw"],
            label="Rohtrajektorie",
        )
    ]

    for item in KF_FILES:
        handles.append(
            Line2D(
                [0],
                [0],
                color=item["color"],
                linewidth=LINEWIDTHS["main"],
                label=item["label"],
            )
        )

    return handles, labels

def main() -> None:
    for spec in PLOTS:
        plot_one(spec)

    legend_handles, legend_labels = build_legend_handles_and_labels()

    save_standalone_legend(
        handles=legend_handles,
        labels=legend_labels,
        output_path=OUTPUT_DIR / "legend_kalman_filtervergleich.pdf",
        width="wide",
        ncol=4,
        height_in=0.38,
        dpi=300,
    )

if __name__ == "__main__":
    main()