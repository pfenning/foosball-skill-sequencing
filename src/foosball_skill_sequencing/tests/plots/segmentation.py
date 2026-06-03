from pathlib import Path
from typing import Dict, List, Tuple, Union
import csv

import yaml
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
#
# import scienceplots


# ============================================================
# 0) Globale Plot-Konfiguration
# ============================================================

#
# plt.style.use(['science','ieee'])

# Passe diesen Wert ggf. an deine LaTeX-Vorlage an.
# Typische Werte:
# - article/report: ca. 426 pt
# - manche Thesis-Vorlagen: ca. 455 pt
TEXTWIDTH_PT = 426.0
PT_TO_INCH = 1.0 / 72.27

FIG_WIDTH_IN = 0.97 * TEXTWIDTH_PT * PT_TO_INCH
FIG_HEIGHT_IN = FIG_WIDTH_IN * 2.0 / 3.0

SEGMENT_COLOR = "#fdca00"

XTICK_LABELSIZE = 7
YTICK_LABELSIZE = 8
AXIS_LABELSIZE = 10
TITLE_LABELSIZE = 10

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["XCharter", "Charter", "DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",

    "font.size": 9,
    "xtick.labelsize": XTICK_LABELSIZE,
    "ytick.labelsize": YTICK_LABELSIZE,
    "legend.fontsize": 9,
    "axes.labelsize": AXIS_LABELSIZE,
    "axes.titlesize": TITLE_LABELSIZE,
    "figure.titlesize": 11,

    # Echte Schriftobjekte im PDF
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "axes.unicode_minus": False,
})


# ============================================================
# 1) Pfade und Einstellungen
# ============================================================

CONFIG_PATH = Path(
    r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\configs\posthoc_processing\trimming.yaml"
)

OUTPUT_DIR = Path(
    r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\segmentierung\FINAL_segments\sciencePlt"
)

OUTPUT_FORMAT = "pdf"   # "pdf", "png" oder "svg"

CREATE_COMBINED_FIGURE = True
CREATE_INDIVIDUAL_FIGURES = True

# Wenn True: x-Achse zeigt Run 1, Run 2, ...
# Wenn False: x-Achse zeigt die vollständigen Run-IDs.
USE_SHORT_RUN_LABELS = True


# ============================================================
# 2) Feste Skill-Längen
#    Gemeint ist hier der letzte frame_idx des jeweiligen Skills.
# ============================================================

SKILL_LENGTHS: Dict[str, int] = {
    "skill_004": 1249,
    "skill_007": 499,
    "skill_009": 1249,
    "skill_024": 1249,
    "skill_025": 1249,   # Falls deine frühere Angabe korrekt ist: hier auf 1459 setzen.
    "skill_027": 1249,
}


SKILL_ORDER = [
    "skill_009",
    "skill_025",
    "skill_027",
    "skill_024",
    "skill_007",
    "skill_004",
]


SKILL_TITLES = {
    "skill_004": "skill_004",
    "skill_007": "skill_007",
    "skill_009": "skill_009",
    "skill_024": "skill_024",
    "skill_025": "skill_025",
    "skill_027": "skill_027",
}
# SKILL_TITLES = {
#     "skill_004": "skill_004: jet-center",
#     "skill_007": "skill_007: front-pin-ctrl",
#     "skill_009": "skill_009: tic-tac",
#     "skill_024": "skill_024: side-to-pin",
#     "skill_025": "skill_025: tic-tac-receiving",
#     "skill_027": "skill_027: pull-shot",
# }


# ============================================================
# 3) Hilfsfunktionen
# ============================================================

IntervalValue = Union[List[int], Tuple[int, ...]]


def load_trimming_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Config-Datei nicht gefunden: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        raise ValueError(f"Config-Datei ist leer: {path}")

    return data


def parse_interval(
    value: IntervalValue,
    skill: str,
    run_id: str,
    skill_last_frame_idx: int,
) -> Tuple[int, int]:
    """
    Unterstützt:
    - [start, end]
    - [start] -> wird interpretiert als [start, skill_last_frame_idx]
    """

    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"Ungültiges Intervall bei {skill}/{run_id}: {value}. "
            "Erwartet wird [start, end] oder [start]."
        )

    if len(value) == 1:
        start_frame = int(value[0])
        end_frame = int(skill_last_frame_idx)

    elif len(value) == 2:
        start_frame = int(value[0])
        end_frame = int(value[1])

    else:
        raise ValueError(
            f"Ungültiges Intervall bei {skill}/{run_id}: {value}. "
            "Erwartet wird [start, end] oder [start]."
        )

    if start_frame < 0:
        raise ValueError(f"start_frame < 0 bei {skill}/{run_id}: {start_frame}")

    if end_frame < start_frame:
        raise ValueError(
            f"end_frame < start_frame bei {skill}/{run_id}: "
            f"{start_frame}, {end_frame}"
        )

    if end_frame > skill_last_frame_idx:
        print(
            f"Warnung: end_frame liegt außerhalb der Skill-Länge. "
            f"{skill}/{run_id}: end={end_frame}, max={skill_last_frame_idx}. "
            f"Der Wert wird für den Plot auf {skill_last_frame_idx} begrenzt."
        )
        end_frame = skill_last_frame_idx

    return start_frame, end_frame


def frame_to_normalized(frame_idx: int, skill_last_frame_idx: int) -> float:
    """
    Normiert reale Frame-Indizes auf [0, 1],
    damit alle Balken visuell gleich hoch sind.
    """

    if skill_last_frame_idx <= 0:
        raise ValueError("skill_last_frame_idx muss > 0 sein.")

    return float(frame_idx) / float(skill_last_frame_idx)


def make_frame_ticks(
    skill_last_frame_idx: int,
    n_ticks: int = 6,
) -> Tuple[List[float], List[str]]:
    """
    Erzeugt normierte Tick-Positionen und reale Frame-Labels.
    """

    frame_ticks = np.linspace(0, skill_last_frame_idx, n_ticks)
    frame_ticks = np.rint(frame_ticks).astype(int)
    frame_ticks = np.unique(frame_ticks)

    normalized_ticks = [
        frame_to_normalized(int(frame), skill_last_frame_idx)
        for frame in frame_ticks
    ]

    tick_labels = [str(int(frame)) for frame in frame_ticks]

    return normalized_ticks, tick_labels


def prepare_records(trimming_data: dict) -> List[dict]:
    records = []

    for skill, runs in trimming_data.items():
        if skill not in SKILL_LENGTHS:
            raise KeyError(
                f"Für {skill} ist keine Skill-Länge in SKILL_LENGTHS hinterlegt."
            )

        if not isinstance(runs, dict):
            raise ValueError(f"Eintrag für {skill} ist kein Run-Dictionary.")

        skill_last_frame_idx = SKILL_LENGTHS[skill]

        for run_id, interval_value in runs.items():
            start_frame, end_frame = parse_interval(
                value=interval_value,
                skill=skill,
                run_id=str(run_id),
                skill_last_frame_idx=skill_last_frame_idx,
            )

            records.append(
                {
                    "skill": skill,
                    "run_id": str(run_id),
                    "skill_last_frame_idx": skill_last_frame_idx,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "start_norm": frame_to_normalized(
                        start_frame,
                        skill_last_frame_idx,
                    ),
                    "end_norm": frame_to_normalized(
                        end_frame,
                        skill_last_frame_idx,
                    ),
                }
            )

    return records


def get_skill_records(records: List[dict], skill: str) -> List[dict]:
    return [record for record in records if record["skill"] == skill]


def save_run_mapping(records: List[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    mapping_path = output_dir / "run_mapping.csv"

    with open(mapping_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        writer.writerow(
            [
                "skill",
                "run_number",
                "run_id",
                "start_frame",
                "end_frame",
                "skill_last_frame_idx",
            ]
        )

        for skill in SKILL_ORDER:
            skill_records = get_skill_records(records, skill)

            for idx, record in enumerate(skill_records, start=1):
                writer.writerow(
                    [
                        skill,
                        idx,
                        record["run_id"],
                        record["start_frame"],
                        record["end_frame"],
                        record["skill_last_frame_idx"],
                    ]
                )

    print(f"Run-Mapping gespeichert: {mapping_path}")


# ============================================================
# 4) Plot-Funktionen
# ============================================================

def plot_single_skill(
    ax,
    skill_records: List[dict],
    skill: str,
    show_xlabel: bool = True,
    show_ylabel: bool = True,
) -> None:
    if len(skill_records) == 0:
        raise ValueError(f"Keine Records für {skill} vorhanden.")

    skill_last_frame_idx = skill_records[0]["skill_last_frame_idx"]

    bar_width = 0.72
    segment_width = 0.52

    for x_pos, record in enumerate(skill_records):
        x_left = x_pos - bar_width / 2

        # Vollständiger, visuell normierter Run
        ax.add_patch(
            Rectangle(
                (x_left, 0.0),
                bar_width,
                1.0,
                fill=False,
                edgecolor="black",
                linewidth=0.8,
            )
        )

        # Relevantes Segment, ebenfalls normiert
        segment_start = record["start_norm"]
        segment_end = record["end_norm"]
        segment_height = segment_end - segment_start

        segment_x_left = x_pos - segment_width / 2

        ax.add_patch(
            Rectangle(
                (segment_x_left, segment_start),
                segment_width,
                segment_height,
                facecolor=SEGMENT_COLOR,
                edgecolor="none",
                alpha=1.0,
            )
        )

    n_runs = len(skill_records)

    ax.set_xlim(-0.75, n_runs - 0.25)
    ax.set_ylim(0.0, 1.0)

    # Quadratische Plotfläche
    ax.set_box_aspect(1)

    if USE_SHORT_RUN_LABELS:
        x_labels = [f"R{idx}" for idx in range(1, n_runs + 1)]
    else:
        x_labels = [record["run_id"] for record in skill_records]

    ax.set_xticks(range(n_runs))
    ax.set_xticklabels(
        x_labels,
        rotation=90,
        ha="center",
        va="top",
        fontsize=XTICK_LABELSIZE,
    )

    y_ticks, y_tick_labels = make_frame_ticks(skill_last_frame_idx)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_tick_labels, fontsize=YTICK_LABELSIZE)

    title = SKILL_TITLES.get(skill, skill)
    ax.set_title(title, fontsize=TITLE_LABELSIZE)

    if show_xlabel:
        ax.set_xlabel("Run", fontsize=AXIS_LABELSIZE)
    else:
        ax.set_xlabel("")

    if show_ylabel:
        ax.set_ylabel("Frame-Index", fontsize=AXIS_LABELSIZE)
    else:
        ax.set_ylabel("")

    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)

    ax.tick_params(axis="x", labelsize=XTICK_LABELSIZE, pad=1)
    ax.tick_params(axis="y", labelsize=YTICK_LABELSIZE)


def create_individual_figures(records: List[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    for skill in SKILL_ORDER:
        skill_records = get_skill_records(records, skill)

        if len(skill_records) == 0:
            continue

        fig_width = max(5.2, 0.45 * len(skill_records))
        fig_height = 5.2

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))

        plot_single_skill(
            ax=ax,
            skill_records=skill_records,
            skill=skill,
            show_xlabel=True,
            show_ylabel=True,
        )

        fig.tight_layout()

        output_path = output_dir / f"manual_segmentation_{skill}.{OUTPUT_FORMAT}"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)

        print(f"Gespeichert: {output_path}")


def create_combined_figure(records: List[dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    nrows = 2
    ncols = 3

    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
        sharex=False,
        sharey=False,
    )

    axes_flat = axes.flatten()

    for idx, (ax, skill) in enumerate(zip(axes_flat, SKILL_ORDER)):
        skill_records = get_skill_records(records, skill)

        if len(skill_records) == 0:
            ax.axis("off")
            continue

        row_idx = idx // ncols
        col_idx = idx % ncols

        # Achsentitel nur einmal pro Spalte bzw. Zeile:
        # - x-Achsentitel nur in der unteren Zeile
        # - y-Achsentitel nur in der linken Spalte
        show_xlabel = row_idx == nrows - 1
        show_ylabel = col_idx == 0

        plot_single_skill(
            ax=ax,
            skill_records=skill_records,
            skill=skill,
            show_xlabel=show_xlabel,
            show_ylabel=show_ylabel,
        )

    for ax in axes_flat[len(SKILL_ORDER):]:
        ax.axis("off")

    fig.tight_layout(w_pad=0.35, h_pad=0.65)

    output_path = output_dir / f"manual_segmentation_all_skills.{OUTPUT_FORMAT}"
    fig.savefig(output_path, dpi=300, bbox_inches="tight")


    plt.close(fig)

    print(f"Gespeichert: {output_path}")


# ============================================================
# 5) Main
# ============================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trimming_data = load_trimming_yaml(CONFIG_PATH)
    records = prepare_records(trimming_data)

    save_run_mapping(records, OUTPUT_DIR)

    if CREATE_INDIVIDUAL_FIGURES:
        create_individual_figures(records, OUTPUT_DIR)

    if CREATE_COMBINED_FIGURE:
        create_combined_figure(records, OUTPUT_DIR)


if __name__ == "__main__":
    main()





# from pathlib import Path
# from typing import Dict, List, Tuple, Union
#
# import yaml
# import numpy as np
# import matplotlib.pyplot as plt
# from matplotlib.patches import Rectangle
# import csv
#
#
# import matplotlib as mpl
#
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["XCharter", "Charter", "DejaVu Serif"],
#     "mathtext.fontset": "dejavuserif",
#     "axes.unicode_minus": False,
# })
#
# SEGMENT_COLOR = "#fdca00"   # weiches Dunkelgrau
#
#
# import matplotlib as mpl
#
# # Passe diesen Wert ggf. an deine LaTeX-Vorlage an.
# # Typische Werte:
# # - article/report: ca. 426 pt
# # - manche Thesis-Vorlagen: ca. 455 pt
# TEXTWIDTH_PT = 426.0
#
# PT_TO_INCH = 1.0 / 72.27
#
# FIG_WIDTH_IN = 0.97 * TEXTWIDTH_PT * PT_TO_INCH
# FIG_HEIGHT_IN = FIG_WIDTH_IN * 2 / 3
#
# mpl.rcParams.update({
#     "font.family": "serif",
#     "font.serif": ["XCharter", "Charter", "DejaVu Serif"],
#
#     # Ziel-Schriftgrößen im final eingebundenen PDF
#     "font.size": 9,
#     "xtick.labelsize": 9,
#     "ytick.labelsize": 9,
#     "legend.fontsize": 9,
#     "axes.labelsize": 10,
#     "axes.titlesize": 10,
#     "figure.titlesize": 11,
#
#     # Echte Schriftobjekte im PDF
#     "pdf.fonttype": 42,
#     "ps.fonttype": 42,
#     "svg.fonttype": "none",
#
#     "axes.unicode_minus": False,
# })
#
# # ============================================================
# # 1) Pfade und Einstellungen
# # ============================================================
#
# CONFIG_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\configs\posthoc_processing\trimming.yaml")
#
# OUTPUT_DIR = Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Ausarbeitung\GRAPHIKEN\segmentierung\FINAL_segments")
#
# OUTPUT_FORMAT = "pdf"   # "pdf", "png" oder "svg"
#
# CREATE_COMBINED_FIGURE = True
# CREATE_INDIVIDUAL_FIGURES = True
#
# # Wenn True: x-Achse zeigt Run 1, Run 2, ...
# # Wenn False: x-Achse zeigt die vollständigen Run-IDs.
# USE_SHORT_RUN_LABELS = True
#
#
# # ============================================================
# # 2) Feste Skill-Längen
# #    Gemeint ist hier der letzte frame_idx des jeweiligen Skills.
# # ============================================================
#
# SKILL_LENGTHS: Dict[str, int] = {
#     "skill_004": 1249,
#     "skill_007": 499,
#     "skill_009": 1249,
#     "skill_024": 1249,
#     "skill_025": 1249,
#     "skill_027": 1249,
# }
#
#
# # Optional: gewünschte Reihenfolge in der Abbildung
# SKILL_ORDER = [
#     "skill_009",
#     "skill_025",
#     "skill_027",
#     "skill_024",
#     "skill_007",
#     "skill_004",
# ]
#
#
# # Optional: sprechendere Titel
# SKILL_TITLES = {
#     "skill_004": "skill_004: jet-center",
#     "skill_007": "skill_007: front-pin-ctrl",
#     "skill_009": "skill_009: tic-tac",
#     "skill_024": "skill_024: side-to-pin",
#     "skill_025": "skill_025: tic-tac-receiving",
#     "skill_027": "skill_027: pull-shot",
# }
#
#
# # Optional: DEMO-Runs manuell markieren.
# # YAML-Kommentare wie "# DEMO" können beim Einlesen nicht ausgewertet werden.
# DEMO_RUNS = {
#     "skill_009": "2026-02-12_17-53-59",
#     "skill_025": "2026-02-12_19-37-16",
#     "skill_027": "2026-02-12_19-53-53",
#     "skill_024": "2026-02-12_19-32-32",
#     "skill_007": "2026-02-12_17-44-31",
#     "skill_004": "2026-02-12_17-21-09",
# }
#
#
# # ============================================================
# # 3) Hilfsfunktionen
# # ============================================================
#
# IntervalValue = Union[List[int], Tuple[int, ...]]
#
#
# def load_trimming_yaml(path: Path) -> dict:
#     if not path.exists():
#         raise FileNotFoundError(f"Config-Datei nicht gefunden: {path}")
#
#     with open(path, "r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)
#
#     if data is None:
#         raise ValueError(f"Config-Datei ist leer: {path}")
#
#     return data
#
#
# def parse_interval(
#     value: IntervalValue,
#     skill: str,
#     run_id: str,
#     skill_last_frame_idx: int,
# ) -> Tuple[int, int]:
#     """
#     Unterstützt:
#     - [start, end]
#     - [start]  -> wird interpretiert als [start, skill_last_frame_idx]
#     """
#
#     if not isinstance(value, (list, tuple)):
#         raise ValueError(
#             f"Ungültiges Intervall bei {skill}/{run_id}: {value}. "
#             "Erwartet wird [start, end] oder [start]."
#         )
#
#     if len(value) == 1:
#         start_frame = int(value[0])
#         end_frame = int(skill_last_frame_idx)
#
#     elif len(value) == 2:
#         start_frame = int(value[0])
#         end_frame = int(value[1])
#
#     else:
#         raise ValueError(
#             f"Ungültiges Intervall bei {skill}/{run_id}: {value}. "
#             "Erwartet wird [start, end] oder [start]."
#         )
#
#     if start_frame < 0:
#         raise ValueError(f"start_frame < 0 bei {skill}/{run_id}: {start_frame}")
#
#     if end_frame < start_frame:
#         raise ValueError(
#             f"end_frame < start_frame bei {skill}/{run_id}: "
#             f"{start_frame}, {end_frame}"
#         )
#
#     if end_frame > skill_last_frame_idx:
#         print(
#             f"Warnung: end_frame liegt außerhalb der Skill-Länge. "
#             f"{skill}/{run_id}: end={end_frame}, max={skill_last_frame_idx}. "
#             f"Der Wert wird für den Plot auf {skill_last_frame_idx} begrenzt."
#         )
#         end_frame = skill_last_frame_idx
#
#     return start_frame, end_frame
#
#
# def frame_to_normalized(frame_idx: int, skill_last_frame_idx: int) -> float:
#     """
#     Normiert reale Frame-Indizes auf [0, 1],
#     damit alle Balken visuell gleich hoch sind.
#     """
#
#     if skill_last_frame_idx <= 0:
#         raise ValueError("skill_last_frame_idx muss > 0 sein.")
#
#     return float(frame_idx) / float(skill_last_frame_idx)
#
#
# def make_frame_ticks(skill_last_frame_idx: int, n_ticks: int = 6) -> Tuple[List[float], List[str]]:
#     """
#     Erzeugt normierte Tick-Positionen und reale Frame-Labels.
#     Beispiel:
#     skill_last_frame_idx = 499  -> Labels 0 ... 499
#     skill_last_frame_idx = 1249 -> Labels 0 ... 1249
#     """
#
#     frame_ticks = np.linspace(0, skill_last_frame_idx, n_ticks)
#     frame_ticks = np.rint(frame_ticks).astype(int)
#
#     # Doppelte Ticks vermeiden, falls n_ticks ungünstig wäre
#     frame_ticks = np.unique(frame_ticks)
#
#     normalized_ticks = [
#         frame_to_normalized(int(frame), skill_last_frame_idx)
#         for frame in frame_ticks
#     ]
#
#     tick_labels = [str(int(frame)) for frame in frame_ticks]
#
#     return normalized_ticks, tick_labels
#
#
# def prepare_records(trimming_data: dict) -> List[dict]:
#     records = []
#
#     for skill, runs in trimming_data.items():
#         if skill not in SKILL_LENGTHS:
#             raise KeyError(
#                 f"Für {skill} ist keine Skill-Länge in SKILL_LENGTHS hinterlegt."
#             )
#
#         if not isinstance(runs, dict):
#             raise ValueError(f"Eintrag für {skill} ist kein Run-Dictionary.")
#
#         skill_last_frame_idx = SKILL_LENGTHS[skill]
#
#         for run_id, interval_value in runs.items():
#             start_frame, end_frame = parse_interval(
#                 value=interval_value,
#                 skill=skill,
#                 run_id=str(run_id),
#                 skill_last_frame_idx=skill_last_frame_idx,
#             )
#
#             records.append(
#                 {
#                     "skill": skill,
#                     "run_id": str(run_id),
#                     "skill_last_frame_idx": skill_last_frame_idx,
#                     "start_frame": start_frame,
#                     "end_frame": end_frame,
#                     "start_norm": frame_to_normalized(start_frame, skill_last_frame_idx),
#                     "end_norm": frame_to_normalized(end_frame, skill_last_frame_idx),
#                     # "is_demo": DEMO_RUNS.get(skill) == str(run_id),
#                 }
#             )
#
#     return records
#
#
# def get_skill_records(records: List[dict], skill: str) -> List[dict]:
#     return [record for record in records if record["skill"] == skill]
#
#
# def save_run_mapping(records: List[dict], output_dir: Path) -> None:
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     mapping_path = output_dir / "run_mapping.csv"
#
#     with open(mapping_path, "w", newline="", encoding="utf-8") as f:
#         writer = csv.writer(f)
#         writer.writerow(
#             [
#                 "skill",
#                 "run_number",
#                 "run_id",
#                 "start_frame",
#                 "end_frame",
#                 "skill_last_frame_idx",
#                 "is_demo",
#             ]
#         )
#
#         for skill in SKILL_ORDER:
#             skill_records = get_skill_records(records, skill)
#
#             for idx, record in enumerate(skill_records, start=1):
#                 writer.writerow(
#                     [
#                         skill,
#                         idx,
#                         record["run_id"],
#                         record["start_frame"],
#                         record["end_frame"],
#                         record["skill_last_frame_idx"],
#                         # record["is_demo"],
#                     ]
#                 )
#
#     print(f"Run-Mapping gespeichert: {mapping_path}")
#
#
# # ============================================================
# # 4) Plot-Funktionen
# # ============================================================
#
# def plot_single_skill(
#     ax,
#     skill_records: List[dict],
#     skill: str,
#     show_xlabel: bool = True,
#     show_ylabel: bool = True,
# ) -> None:
#     if len(skill_records) == 0:
#         raise ValueError(f"Keine Records für {skill} vorhanden.")
#
#     skill_last_frame_idx = skill_records[0]["skill_last_frame_idx"]
#
#     bar_width = 0.72  # Breite der äußeren Säule
#     segment_width = 0.52  # Breite der farbigen Segmentbox
#
#     for x_pos, record in enumerate(skill_records):
#         x_left = x_pos - bar_width / 2
#
#         # vollständiger, visuell normierter Run
#         ax.add_patch(
#             Rectangle(
#                 (x_left, 0.0),
#                 bar_width,
#                 1.0,
#                 fill=False,
#                 edgecolor="black",
#                 linewidth=0.8,
#             )
#         )
#
#         # relevantes Segment, ebenfalls normiert
#         segment_start = record["start_norm"]
#         segment_end = record["end_norm"]
#         segment_height = segment_end - segment_start
#
#         # ax.add_patch(
#         #     Rectangle(
#         #         (x_left, segment_start),
#         #         bar_width,
#         #         segment_height,
#         #         facecolor="tab:blue",
#         #         edgecolor="none",
#         #         alpha=0.85,
#         #     )
#         # )
#         segment_x_left = x_pos - segment_width / 2
#
#         ax.add_patch(
#             Rectangle(
#                 (segment_x_left, segment_start),
#                 segment_width,
#                 segment_height,
#                 facecolor=SEGMENT_COLOR,
#                 edgecolor="none",
#                 alpha=1.0,
#             )
#         )
#
#         # # DEMO-Run optional hervorheben
#         # if record["is_demo"]:
#         #     ax.add_patch(
#         #         Rectangle(
#         #             (x_left, 0.0),
#         #             bar_width,
#         #             1.0,
#         #             fill=False,
#         #             edgecolor="black",
#         #             linewidth=2.0,
#         #         )
#         #     )
#
#     n_runs = len(skill_records)
#
#     ax.set_xlim(-0.75, n_runs - 0.25)
#     ax.set_ylim(0.0, 1.0)
#
#     ax.set_box_aspect(1)
#
#     if USE_SHORT_RUN_LABELS:
#         x_labels = [f"R{idx}" for idx in range(1, n_runs + 1)]
#     else:
#         x_labels = [record["run_id"] for record in skill_records]
#
#     ax.set_xticks(range(n_runs))
#     ax.set_xticklabels(x_labels, rotation=90, ha="right")
#
#     y_ticks, y_tick_labels = make_frame_ticks(skill_last_frame_idx)
#     ax.set_yticks(y_ticks)
#     ax.set_yticklabels(y_tick_labels)
#
#     title = SKILL_TITLES.get(skill, skill)
#     ax.set_title(title)
#
#     if show_xlabel:
#         ax.set_xlabel("Run")
#
#     if show_ylabel:
#         ax.set_ylabel("Frame-Index")
#
#     ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
#
#
# def create_individual_figures(records: List[dict], output_dir: Path) -> None:
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     for skill in SKILL_ORDER:
#         skill_records = get_skill_records(records, skill)
#
#         if len(skill_records) == 0:
#             continue
#
#         fig_width = max(7.0, 0.55 * len(skill_records))
#         fig_height = 5.2
#
#         fig, ax = plt.subplots(figsize=(fig_width, fig_height))
#
#         plot_single_skill(
#             ax=ax,
#             skill_records=skill_records,
#             skill=skill,
#             show_xlabel=True,
#             show_ylabel=True,
#         )
#
#         fig.tight_layout()
#
#         output_path = output_dir / f"manual_segmentation_{skill}.{OUTPUT_FORMAT}"
#         fig.savefig(output_path, dpi=300, bbox_inches="tight")
#         plt.close(fig)
#
#         print(f"Gespeichert: {output_path}")
#
#
# def create_combined_figure(records: List[dict], output_dir: Path) -> None:
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     # fig, axes = plt.subplots(
#     #     nrows=2,
#     #     ncols=3,
#     #     figsize=(15.5, 8.5),
#     #     sharey=False,
#     # )
#     fig, axes = plt.subplots(
#         nrows=2,
#         ncols=3,
#         figsize=(FIG_WIDTH_IN, FIG_HEIGHT_IN),
#         sharey=False,
#     )
#
#     axes = axes.flatten()
#
#     for ax, skill in zip(axes, SKILL_ORDER):
#         skill_records = get_skill_records(records, skill)
#
#         if len(skill_records) == 0:
#             ax.axis("off")
#             continue
#
#         plot_single_skill(
#             ax=ax,
#             skill_records=skill_records,
#             skill=skill,
#             show_xlabel=True,
#             show_ylabel=True,
#         )
#
#     # Falls weniger als 6 Skills vorhanden wären
#     for ax in axes[len(SKILL_ORDER):]:
#         ax.axis("off")
#
#     # fig.suptitle(
#     #     "Frame-basierte Darstellung der manuell annotierten Skillsegmente",
#     #     fontsize=14,
#     #     y=1.02,
#     # )
#
#     fig.tight_layout()
#
#     output_path = output_dir / f"manual_segmentation_all_skills.{OUTPUT_FORMAT}"
#     fig.savefig(output_path, dpi=300, bbox_inches="tight")
#     plt.close(fig)
#
#     print(f"Gespeichert: {output_path}")
#
#
# # ============================================================
# # 5) Main
# # ============================================================
#
# def main() -> None:
#     OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#
#     trimming_data = load_trimming_yaml(CONFIG_PATH)
#     records = prepare_records(trimming_data)
#
#     save_run_mapping(records, OUTPUT_DIR)
#
#     if CREATE_INDIVIDUAL_FIGURES:
#         create_individual_figures(records, OUTPUT_DIR)
#
#     if CREATE_COMBINED_FIGURE:
#         create_combined_figure(records, OUTPUT_DIR)
#
#
# if __name__ == "__main__":
#     main()