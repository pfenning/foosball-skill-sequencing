from pathlib import Path
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from plot_template import (
    setup_thesis_matplotlib,
    new_figure,
    save_figure,
    style_axis,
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

OUTPUT_DIR = Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\marker_durchgedreht")
OUTPUT_NAME = "start_rotation_per_run_skills_001_002_004"

# Wide-Plot: später mit 0.95\textwidth einbinden
FIGURE_WIDTH = "wide"
FIGURE_ASPECT = "32:9"

RUN_ID_COLUMN = "run_id"
VALUE_COLUMN = "start_rotation_deg"

Y_LABEL = r"Startrotation [°]"
TITLE = "Startrotation pro Run für Skill 001, Skill 002 und Skill 004"

# Abstand zwischen den Skill-Gruppen auf der x-Achse
GROUP_GAP = 1.8

# Darstellung
MARKER_SIZE = 3.2
LINEWIDTH = 0.9

# Eine einheitliche Farbe wirkt hier meist ruhiger.
LINE_COLOR = COLORS["blue"]

# Optional: Skill-Gruppen leicht hinterlegen
SHOW_GROUP_BACKGROUND = False
GROUP_BACKGROUND_ALPHA = 0.06


# ============================================================
# 2) Dateien
# ============================================================

@dataclass
class SkillFile:
    skill: str
    path: Path
    color: str


SKILL_FILES: List[SkillFile] = [
    SkillFile(
        skill="skill_001",
        path=Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\marker_durchgedreht\skill_001_start_rotation.csv"),
        color=COLORS["blue"],
    ),
    SkillFile(
        skill="skill_002",
        path=Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\marker_durchgedreht\skill_002_start_rotation.csv"),
        color=COLORS["orange"],
    ),
    SkillFile(
        skill="skill_004",
        path=Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\marker_durchgedreht\skill_004_start_rotation.csv"),
        color=COLORS["green"],
    ),
]


# ============================================================
# 3) Ladefunktionen
# ============================================================

def read_skill_csv(skill_file: SkillFile) -> pd.DataFrame:
    """
    Liest eine Skill-CSV mit den Spalten:
    - run_id
    - start_rotation_deg

    Unterstützt:
    - Semikolon-CSV aus Excel
    - deutsches Dezimalkomma
    """

    if not skill_file.path.exists():
        raise FileNotFoundError(f"CSV-Datei nicht gefunden: {skill_file.path}")

    df = pd.read_csv(
        skill_file.path,
        sep=None,
        engine="python",
        decimal=",",
    )

    df.columns = [str(col).strip() for col in df.columns]

    missing = [
        col for col in [RUN_ID_COLUMN, VALUE_COLUMN]
        if col not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Fehlende Spalten in Datei:\n"
            f"{skill_file.path}\n"
            f"Fehlende Spalten: {missing}\n"
            f"Vorhandene Spalten: {list(df.columns)}"
        )

    df = df[[RUN_ID_COLUMN, VALUE_COLUMN]].copy()

    df[RUN_ID_COLUMN] = df[RUN_ID_COLUMN].astype(str)

    # Falls Excel trotz decimal=',' etwas als String geladen hat:
    df[VALUE_COLUMN] = (
        df[VALUE_COLUMN]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )
    df[VALUE_COLUMN] = pd.to_numeric(df[VALUE_COLUMN], errors="raise")

    df["skill"] = skill_file.skill

    return df


def build_plot_dataframe(skill_files: List[SkillFile]) -> pd.DataFrame:
    """
    Baut ein gemeinsames DataFrame mit künstlicher x-Position.

    Die Runs werden innerhalb jedes Skills als R1, R2, ... beschriftet.
    Zwischen den Skills wird eine Lücke eingefügt.
    """

    all_parts = []
    current_x = 0.0

    for skill_file in skill_files:
        df = read_skill_csv(skill_file)

        n = len(df)

        x_positions = current_x + np.arange(n, dtype=float)

        df["x"] = x_positions
        df["run_number"] = np.arange(1, n + 1)
        df["run_label"] = [f"R{i}" for i in range(1, n + 1)]

        all_parts.append(df)

        current_x = x_positions[-1] + 1.0 + GROUP_GAP

    return pd.concat(all_parts, ignore_index=True)


# ============================================================
# 4) Plot
# ============================================================

def create_plot() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_plot_dataframe(SKILL_FILES)

    fig, ax = new_figure(
        width=FIGURE_WIDTH,
        aspect=FIGURE_ASPECT,
    )

    # --------------------------------------------------------
    # Skill-Gruppen separat plotten
    # Dadurch wird keine Linie über die Skill-Lücken gezogen.
    # --------------------------------------------------------

    # for idx, skill_file in enumerate(SKILL_FILES):
    #     skill = skill_file.skill
    #     group = df[df["skill"] == skill].copy()
    #
    #     x = group["x"].to_numpy(dtype=float)
    #     y = group[VALUE_COLUMN].to_numpy(dtype=float)
    #
    #     if SHOW_GROUP_BACKGROUND:
    #         ax.axvspan(
    #             x.min() - 0.45,
    #             x.max() + 0.45,
    #             color=LINE_COLOR,
    #             alpha=GROUP_BACKGROUND_ALPHA,
    #             linewidth=0,
    #             zorder=0,
    #         )
    #
    #     ax.plot(
    #         x,
    #         y,
    #         marker="o",
    #         markersize=MARKER_SIZE,
    #         linewidth=LINEWIDTH,
    #         color=LINE_COLOR,
    #         zorder=3,
    #     )
    #
    #     # Skill-Label unter der x-Achse mittig pro Gruppe
    #     x_center = 0.5 * (x.min() + x.max())
    #
    #     ax.text(
    #         x_center,
    #         -0.28,
    #         skill,
    #         transform=ax.get_xaxis_transform(),
    #         ha="center",
    #         va="top",
    #     )
    for skill_file in SKILL_FILES:
        skill = skill_file.skill
        group = df[df["skill"] == skill].copy()

        x = group["x"].to_numpy(dtype=float)
        y = group[VALUE_COLUMN].to_numpy(dtype=float)

        if SHOW_GROUP_BACKGROUND:
            ax.axvspan(
                x.min() - 0.45,
                x.max() + 0.45,
                color=skill_file.color,
                alpha=GROUP_BACKGROUND_ALPHA,
                linewidth=0,
                zorder=0,
            )

        ax.plot(
            x,
            y,
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINEWIDTH,
            color=skill_file.color,
            label=skill,
            zorder=3,
        )

    # --------------------------------------------------------
    # X-Achse: R1, R2, ..., je Skill neu beginnend
    # --------------------------------------------------------

    ax.set_xticks(df["x"].to_numpy(dtype=float))
    ax.set_xticklabels(
        df["run_label"].tolist(),
        rotation=45,
        ha="right",
    )

    # --------------------------------------------------------
    # Achsenformatierung
    # --------------------------------------------------------

    x_min = float(df["x"].min()) - 0.6
    x_max = float(df["x"].max()) + 0.6

    y_min = float(df[VALUE_COLUMN].min())
    y_max = float(df[VALUE_COLUMN].max())
    y_padding = 0.08 * (y_max - y_min)

    style_axis(
        ax=ax,
        xlabel="Run",
        ylabel=Y_LABEL,
        title=TITLE,
        xlim=(x_min, x_max),
        ylim=(y_min - y_padding, y_max + y_padding),
        grid=True,
        box=True,
    )

    # X-Grid ist bei vielen Run-Ticks oft zu dominant.
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)

    ax.legend(
        loc="upper left",
        frameon=False,
        ncol=1,
    )

    output_path = OUTPUT_DIR / f"{OUTPUT_NAME}.pdf"

    save_figure(
        fig=fig,
        output_path=output_path,
        dpi=300,
        tight=False,
    )


def main() -> None:
    create_plot()


if __name__ == "__main__":
    main()