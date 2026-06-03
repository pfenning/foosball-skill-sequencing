from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager


# ============================================================
# 1) Thesis-Grundkonfiguration
# ============================================================

TEXTWIDTH_PT = 426.0
PT_TO_INCH = 1.0 / 72.27

THESIS_FONT_CANDIDATES = [
    "XCharter",
    "Charter",
    "Bitstream Charter",
    "Charter BT",
]

WIDTH_FRACTIONS = {
    "subfigure": 0.48,
    "normal": 0.70,
    "wide": 0.95,
    "full": 1.00,
}

ASPECT_RATIOS = {
    "16:9": 16.0 / 9.0,
    "32:9": 32.0 / 9.0,
    "4:3": 4.0 / 3.0,
    "3:2": 3.0 / 2.0,
    "1:1": 1.0,
    "golden": 1.618,
}


# ============================================================
# 2) Größenprofile
# ============================================================

# FONT_PROFILES = {
#     # Für zwei nebeneinander eingebundene Subfigures
#     "subfigure": {
#         "font": 7.5,
#         "tick": 7.0,
#         "label": 8.0,
#         "title": 8.0,
#         "legend": 7.0,
#     },
#
#     # Für einzelne Plots mit ca. 0.70 textwidth
#     "normal": {
#         "font": 8.5,
#         "tick": 8.0,
#         "label": 9.0,
#         "title": 9.0,
#         "legend": 8.0,
#     },
#
#     # Für breite Plots mit ca. 0.95 textwidth
#     "wide": {
#         "font": 8.5,
#         "tick": 8.0,
#         "label": 9.0,
#         "title": 9.0,
#         "legend": 8.0,
#     },
#
#     # Für volle Textbreite
#     "full": {
#         "font": 9.0,
#         "tick": 8.5,
#         "label": 9.5,
#         "title": 9.5,
#         "legend": 8.5,
#     },
# }
FONT_PROFILES = {
    # Für zwei nebeneinander eingebundene Subfigures
    "subfigure": {
        "font": 7.5,
        "tick": 7.0,
        "label": 8.0,
        "title": 8.0,
        "legend": 7.0,
    },

    # Für einzelne Plots mit ca. 0.70 textwidth
    "normal": {
        "font": 7.5,
        "tick": 7.0,
        "label": 8.0,
        "title": 8.0,
        "legend": 7.0,
    },

    # Für breite Plots mit ca. 0.95 textwidth
    "wide": {
        "font": 7.5,
        "tick": 7.0,
        "label": 8.0,
        "title": 8.0,
        "legend": 7.0,
    },

    # Für volle Textbreite
    "full": {
        "font": 7.5,
        "tick": 7.0,
        "label": 8.0,
        "title": 8.0,
        "legend": 7.0,
    },
}


# ============================================================
# 3) Farben und Linien
# ============================================================

COLORS = {
    "raw": "#fdca00",

    "gray_dark": "#4A4A4A",
    "gray_mid": "#7A7A7A",

    "blue": "#004e73",
    "orange": "#ffa000",
    "green": "#808080",
    "purple": "#d500f9",
    "red": "#ff7043",
}

LINEWIDTHS = {
    "raw": 1.1,
    "main": 1.0,
    "thin": 0.8,
    "grid": 0.35,
}

ALPHAS = {
    "raw": 1.0,
    "main": 1.0,
    "secondary": 0.85,
    "grid": 0.35,
}


# ============================================================
# 4) Font-Handling
# ============================================================

def find_available_thesis_font() -> str:
    for font_name in THESIS_FONT_CANDIDATES:
        try:
            font_manager.findfont(
                font_manager.FontProperties(family=font_name),
                fallback_to_default=False,
            )
            return font_name
        except Exception:
            continue

    raise RuntimeError(
        "Keine Charter-/XCharter-Schriftart wurde von Matplotlib gefunden.\n"
        f"Gesucht wurde nach: {THESIS_FONT_CANDIDATES}"
    )


def apply_font_profile(width: str) -> None:
    if width not in FONT_PROFILES:
        raise ValueError(f"Unbekanntes Fontprofil: {width}")

    profile = FONT_PROFILES[width]

    mpl.rcParams.update({
        "font.size": profile["font"],
        "axes.labelsize": profile["label"],
        "axes.titlesize": profile["title"],
        "xtick.labelsize": profile["tick"],
        "ytick.labelsize": profile["tick"],
        "legend.fontsize": profile["legend"],
        "figure.titlesize": profile["title"],
    })


def setup_thesis_matplotlib() -> str:
    thesis_font = find_available_thesis_font()

    print(f"Verwendete Matplotlib-Schriftart: {thesis_font}")

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [thesis_font],

        "mathtext.fontset": "dejavuserif",

        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",

        "axes.unicode_minus": False,

        "axes.grid": True,
        "grid.linewidth": LINEWIDTHS["grid"],
        "grid.alpha": ALPHAS["grid"],
        "grid.linestyle": "-",

        "lines.linewidth": LINEWIDTHS["main"],

        "legend.frameon": False,
    })

    return thesis_font


# ============================================================
# 5) Figure-Erzeugung
# ============================================================

WidthKind = Literal["subfigure", "normal", "wide", "full"]


def figure_size(
    width: WidthKind = "normal",
    aspect: str = "16:9",
    textwidth_pt: float = TEXTWIDTH_PT,
) -> Tuple[float, float]:
    if width not in WIDTH_FRACTIONS:
        raise ValueError(f"Unbekannte Breite: {width}")

    if aspect not in ASPECT_RATIOS:
        raise ValueError(f"Unbekanntes Seitenverhältnis: {aspect}")

    width_in = WIDTH_FRACTIONS[width] * textwidth_pt * PT_TO_INCH
    height_in = width_in / ASPECT_RATIOS[aspect]

    return width_in, height_in


def new_figure(
    width: WidthKind = "normal",
    aspect: str = "16:9",
    nrows: int = 1,
    ncols: int = 1,
    sharex: bool = False,
    sharey: bool = False,
):
    apply_font_profile(width)

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figure_size(width=width, aspect=aspect),
        sharex=sharex,
        sharey=sharey,
        layout="constrained",
    )

    return fig, axes


def save_figure(
    fig,
    output_path: Path,
    dpi: int = 300,
    tight: bool = False,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if tight:
        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.03,
        )
    else:
        fig.savefig(output_path, dpi=dpi)

    plt.close(fig)

    print(f"Gespeichert: {output_path}")


# ============================================================
# 6) Achsenformatierung
# ============================================================
#
# def style_axis(
#     ax,
#     xlabel: Optional[str] = None,
#     ylabel: Optional[str] = None,
#     title: Optional[str] = None,
#     xlim: Optional[Tuple[float, float]] = None,
#     ylim: Optional[Tuple[float, float]] = None,
#     grid: bool = True,
#     remove_top_right_spines: bool = True,
# ) -> None:
#     if xlabel is not None:
#         ax.set_xlabel(xlabel)
#
#     if ylabel is not None:
#         ax.set_ylabel(ylabel)
#
#     if title is not None:
#         ax.set_title(title)
#
#     if xlim is not None:
#         ax.set_xlim(*xlim)
#
#     if ylim is not None:
#         ax.set_ylim(*ylim)
#
#     ax.grid(grid)
#
#     if remove_top_right_spines:
#         ax.spines["top"].set_visible(False)
#         ax.spines["right"].set_visible(False)
#
#     ax.margins(x=0.0)

def style_axis(
    ax,
    xlabel: Optional[str] = None,
    ylabel: Optional[str] = None,
    title: Optional[str] = None,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
    grid: bool = True,
    box: bool = True,
    title_pad: float = 4.0,
) -> None:
    """
    Einheitliche Achsenformatierung.

    Default:
    - dünner schwarzer Rahmen um den Plotbereich
    - Titel zentriert oberhalb des Rahmens
    - dezentes Grid
    """

    if xlabel is not None:
        ax.set_xlabel(xlabel)

    if ylabel is not None:
        ax.set_ylabel(ylabel)

    if title is not None:
        ax.set_title(
            title,
            loc="center",
            pad=title_pad,
        )

    if xlim is not None:
        ax.set_xlim(*xlim)

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(grid)

    if box:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("black")
            spine.set_linewidth(0.5)
    else:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax.tick_params(
        axis="both",
        which="both",
        direction="out",
        color="black",
        width=0.5,
    )

    ax.margins(x=0.0)


def set_time_ticks(ax, n_ticks: int = 4) -> None:
    ax.locator_params(axis="x", nbins=n_ticks)


# ============================================================
# 7) Separate Legende
# ============================================================

def save_standalone_legend(
    handles,
    labels,
    output_path: Path,
    width: WidthKind = "wide",
    ncol: int = 4,
    height_in: float = 0.35,
    dpi: int = 300,
) -> None:
    """
    Speichert eine separate Legende.

    Wichtig:
    Diese Funktion ist für gemeinsame Legenden unter mehreren Subfigures gedacht.
    """

    apply_font_profile(width)

    width_in = WIDTH_FRACTIONS[width] * TEXTWIDTH_PT * PT_TO_INCH

    fig, ax = plt.subplots(
        figsize=(width_in, height_in),
    )

    ax.axis("off")

    ax.legend(
        handles=handles,
        labels=labels,
        loc="center",
        ncol=ncol,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.5,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    save_figure(
        fig=fig,
        output_path=output_path,
        dpi=dpi,
        tight=True,
    )


# ============================================================
# 8) Zeitbasis aus delta_cam_ns
# ============================================================

def time_from_delta_cam_ns(delta_cam_ns: pd.Series) -> np.ndarray:
    delta_s = pd.to_numeric(delta_cam_ns, errors="coerce").to_numpy(dtype=float) * 1e-9

    if len(delta_s) == 0:
        raise ValueError("delta_cam_ns ist leer.")

    if np.isnan(delta_s).any():
        raise ValueError("delta_cam_ns enthält NaN oder nicht-numerische Werte.")

    t_s = np.zeros(len(delta_s), dtype=float)

    if len(delta_s) > 1:
        t_s[1:] = np.cumsum(delta_s[:-1])

    return t_s


def load_time_series(
    csv_path: Path,
    value_column: str,
    time_column: str = "delta_cam_ns",
) -> Tuple[np.ndarray, np.ndarray]:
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

    t_s = time_from_delta_cam_ns(df[time_column])
    y = pd.to_numeric(df[value_column], errors="coerce").to_numpy(dtype=float)

    if len(t_s) != len(y):
        raise ValueError(
            f"Längenfehler: len(t_s)={len(t_s)}, len(y)={len(y)} "
            f"für Datei {csv_path}"
        )

    y = y.copy()
    y[~np.isfinite(y)] = np.nan

    return t_s, y