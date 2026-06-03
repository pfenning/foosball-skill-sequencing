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

OUTPUT_DIR = Path(r"D:\Graphiken_Ausarbeitung\savgol_filter_Ausarbeitung")

TIME_COLUMN = "delta_cam_ns"

# Optionaler Zeitausschnitt:
# Beispiel: X_LIMIT_S = (0.0, 0.25)
# None -> gesamte Aufnahme
X_LIMIT_S: Optional[Tuple[float, float]] = None

N_TIME_TICKS = 4

# Rohtrajektorie sichtbar oben zeichnen?
RAW_ON_TOP = True


# ============================================================
# 2) Dateien
# ============================================================

RAW_CSV = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_savgol\2026-02-12_17-21-09_trimmed__kf_eta_1000p0__kf_var_1p0__sg_wl_7__sg_po_4__selected_filtered.csv"
)

SG_FILES = [
    {
        "path": Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_savgol\2026-02-12_17-21-09_trimmed__kf_eta_1000p0__kf_var_1p0__sg_wl_7__sg_po_4__selected_filtered.csv"),
        "label": r"$[w=7,\ p=4]$",
        "color": COLORS["purple"],
    },
    {
        "path": Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_savgol\2026-02-12_17-21-09_trimmed__kf_eta_1000p0__kf_var_1p0__sg_wl_17__sg_po_2__selected_filtered.csv"),
        "label": r"$[w=17,\ p=2]$",
        "color": COLORS["orange"],
    },
    {
        "path": Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\filter_auswertung\Final_savgol\2026-02-12_17-21-09_trimmed__kf_eta_1000p0__kf_var_1p0__sg_wl_17__sg_po_4__selected_filtered.csv"),
        "label": r"$[w=17,\ p=4]$",
        "color": COLORS["green"],
    },
]


# ============================================================
# 3) Spaltennamen
# ============================================================

# ------------------------------------------------------------
# Rohdatei
# ------------------------------------------------------------

RAW_TRANSLATION_COLUMN = "bar_3_b_y_trans_mm_unfiltered_unfiltered"
RAW_TRANSLATION_VEL_COLUMN = "bar_3_b_y_trans_mm_unfiltered_unfiltered_vel"

RAW_ROTATION_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_unfiltered"
RAW_ROTATION_VEL_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_unfiltered_vel"


# ------------------------------------------------------------
# Savitzky-Golay-Dateien
# ------------------------------------------------------------

SG_TRANSLATION_COLUMN = "bar_3_b_y_trans_mm_unfiltered_filtered"
SG_TRANSLATION_VEL_COLUMN = "bar_3_b_y_trans_mm_unfiltered_vel"

SG_ROTATION_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_filtered"
SG_ROTATION_VEL_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered_vel"


# ============================================================
# 4) Plot-Spezifikation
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
    raw_on_top: bool = RAW_ON_TOP


PLOTS: List[PlotSpec] = [
    PlotSpec(
        output_name="SG_bar_translation",
        width="subfigure",
        aspect="16:9",
        title="Translation",
        ylabel=r"$y$ [mm]",
        raw_column=RAW_TRANSLATION_COLUMN,
        filtered_column=SG_TRANSLATION_COLUMN,
    ),
    PlotSpec(
        output_name="SG_bar_translation_velocity",
        width="subfigure",
        aspect="16:9",
        title="Translatorische Geschwindigkeit",
        ylabel=r"$\dot{y}$ [mm s$^{-1}]$",
        raw_column=RAW_TRANSLATION_VEL_COLUMN,
        filtered_column=SG_TRANSLATION_VEL_COLUMN,
    ),
    PlotSpec(
        output_name="SG_bar_rotation",
        width="subfigure",
        aspect="16:9",
        title="Rotation",
        ylabel=r"$\theta$ [°]",
        raw_column=RAW_ROTATION_COLUMN,
        filtered_column=SG_ROTATION_COLUMN,
    ),
    PlotSpec(
        output_name="SG_bar_angular_velocity",
        width="subfigure",
        aspect="16:9",
        title="Drehgeschwindigkeit",
        ylabel=r"$\dot{\theta}$ [° s$^{-1}]$",
        raw_column=RAW_ROTATION_VEL_COLUMN,
        filtered_column=SG_ROTATION_VEL_COLUMN,
    ),
]


# ============================================================
# 5) Hilfsfunktionen
# ============================================================
#
# def build_curves_for_plot(spec: PlotSpec) -> List[CurveSpec]:
#     """
#     Baut die Kurvenliste für einen Plot.
#
#     Rohtrajektorie:
#     - immer COLORS["raw"] = #fdca00
#     - optional zuletzt gezeichnet, damit sie sichtbar oben liegt
#
#     Gefilterte Varianten:
#     - drei Savitzky-Golay-Konfigurationen
#     """
#
#     raw_curve = CurveSpec(
#         path=RAW_CSV,
#         column=spec.raw_column,
#         label="Rohtrajektorie",
#         color=COLORS["raw"],
#         linewidth=LINEWIDTHS["raw"],
#         zorder=10 if spec.raw_on_top else 2,
#     )
#
#     filtered_curves = []
#
#     for item in SG_FILES:
#         filtered_curves.append(
#             CurveSpec(
#                 path=item["path"],
#                 column=spec.filtered_column,
#                 label=item["label"],
#                 color=item["color"],
#                 linewidth=LINEWIDTHS["main"],
#                 zorder=2 if spec.raw_on_top else 3,
#             )
#         )
#
#     if spec.raw_on_top:
#         return filtered_curves + [raw_curve]
#
#     return [raw_curve] + filtered_curves

def build_curves_for_plot(spec: PlotSpec) -> List[CurveSpec]:
    """
    Baut die Kurvenliste für einen Plot.

    Rohtrajektorie:
    - immer COLORS["raw"] = #fdca00
    - wird immer zuerst gezeichnet und liegt dadurch unter den gefilterten Kurven

    Gefilterte Varianten:
    - drei Savitzky-Golay-Konfigurationen
    """

    raw_curve = CurveSpec(
        path=RAW_CSV,
        column=spec.raw_column,
        label="Rohtrajektorie",
        color=COLORS["raw"],
        linewidth=LINEWIDTHS["raw"],
        zorder=1,
    )

    filtered_curves = []

    for item in SG_FILES:
        filtered_curves.append(
            CurveSpec(
                path=item["path"],
                column=spec.filtered_column,
                label=item["label"],
                color=item["color"],
                linewidth=LINEWIDTHS["main"],
                zorder=3,
            )
        )

    return [raw_curve] + filtered_curves


def get_time_limit_from_reference() -> Tuple[float, float]:
    """
    Bestimmt die gemeinsame x-Achse aus der Rohdatei.

    Alle vier Plots erhalten dadurch dieselbe Zeitbasis bzw. denselben Zeitbereich.
    """

    if X_LIMIT_S is not None:
        return X_LIMIT_S

    t_s, _ = load_time_series(
        csv_path=RAW_CSV,
        value_column=RAW_TRANSLATION_COLUMN,
        time_column=TIME_COLUMN,
    )

    return float(t_s[0]), float(t_s[-1])


def plot_one(spec: PlotSpec, xlim: Tuple[float, float]) -> None:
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
    Erstellt unabhängige Legendeneinträge für die gemeinsame Legende.
    """

    labels = ["Rohtrajektorie"] + [item["label"] for item in SG_FILES]

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["raw"],
            linewidth=LINEWIDTHS["raw"],
            label="Rohtrajektorie",
        )
    ]

    for item in SG_FILES:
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
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    xlim = get_time_limit_from_reference()

    for spec in PLOTS:
        plot_one(spec, xlim=xlim)

    legend_handles, legend_labels = build_legend_handles_and_labels()

    save_standalone_legend(
        handles=legend_handles,
        labels=legend_labels,
        output_path=OUTPUT_DIR / "SG_legend_savgol_filtervergleich.pdf",
        width="wide",
        ncol=4,
        height_in=0.38,
        dpi=300,
    )


if __name__ == "__main__":
    main()