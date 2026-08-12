from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from plot_template import (
    setup_thesis_matplotlib,
    new_figure,
    save_figure,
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

OUTPUT_DIR = Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Verteidigung\Graphiken usw\Folie13_lebenslauf")
OUTPUT_NAME = "jet-shot_rotation"

# Für einen einzelnen breiten Plot:
# wide  -> später in LaTeX mit 0.95\textwidth einbinden
# full  -> später mit \textwidth einbinden
FIGURE_WIDTH = "normal"
# FIGURE_WIDTH = "wide"
# FIGURE_ASPECT = "4:3"
FIGURE_ASPECT = "16:9"

N_TIME_TICKS = 4

# Optionaler sichtbarer Zeitbereich.
# None -> automatisch um den relevanten Bereich gelegt.
# Beispiel: X_LIMIT_S = (0.0, 2.5)
X_LIMIT_S: Optional[Tuple[float, float]] = None

# Automatischer Rand links/rechts um das Segment, falls X_LIMIT_S=None
AUTO_X_PADDING_S = 0.15


# ============================================================
# 2) Dateien
# ============================================================

TRAJECTORY_CSV = Path(
    r"D:\____foosball_skill_dataset\derived\trajectory\skill_004\2026-02-12_17-21-09\2026-02-12_17-21-09_trajectory.csv"
)

TRIMMED_CSV = Path(
    r"D:\____foosball_skill_dataset\derived\representation\skill_004\2026-02-12_17-21-09\2026-02-12_17-21-09_trimmed.csv"
)

DMP_CSV = Path(
    r"D:\____foosball_skill_dataset\derived\representation\skill_004\2026-02-12_17-21-09\artifacts\dmp\dmp_rollout.csv"
)


# ============================================================
# 3) Spalten
# ============================================================

# TRAJECTORY: vollständige Aufnahme
TRAJECTORY_TIME_DELTA_COLUMN = "delta_cam_ns"
TRAJECTORY_FRAME_COLUMN = "frame_idx"
TRAJECTORY_VALUE_COLUMN = "bar_3_b_angle_combined_unwrapped_deg"

# TRIMMED: segmentierter Ausschnitt
TRIMMED_FRAME_COLUMN = "frame_idx"
TRIMMED_VALUE_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_filtered"

# DMP: Rollout
DMP_TIME_COLUMN = "t_s"
DMP_VALUE_COLUMN = "rollout_rotation_rad"


# ============================================================
# 4) Plot-Labels und Farben
# ============================================================

TRAJECTORY_LABEL = "Rohtrajektorie"
TRIMMED_LABEL = "Gefilterte Trajektorie"
DMP_LABEL = "DMP" #"DMP: [$N=25,\ G=5]$"

TRAJECTORY_COLOR = "#ff950e"
TRIMMED_COLOR = "#FF0000"
DMP_COLOR = "#25698A"

SEGMENT_SHADE_COLOR = "#25698A"
SEGMENT_SHADE_ALPHA = 0.10


# ============================================================
# 5) Lade- und Synchronisationsfunktionen
# ============================================================

def require_columns(csv_path: Path, columns: list[str]) -> None:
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


def time_from_delta_cam_ns(delta_cam_ns: pd.Series) -> np.ndarray:
    """
    Rekonstruiert die vollständige Zeitachse der TRAJECTORY aus delta_cam_ns.

    t[0] = 0
    t[1] = delta_cam_ns[0]
    t[2] = delta_cam_ns[0] + delta_cam_ns[1]
    ...
    """

    delta_s = pd.to_numeric(delta_cam_ns, errors="coerce").to_numpy(dtype=float) * 1e-9

    if len(delta_s) == 0:
        raise ValueError("delta_cam_ns ist leer.")

    if np.isnan(delta_s).any():
        raise ValueError("delta_cam_ns enthält NaN oder nicht-numerische Werte.")

    t_s = np.zeros(len(delta_s), dtype=float)

    if len(delta_s) > 1:
        t_s[1:] = np.cumsum(delta_s[:-1])

    return t_s


def load_trajectory() -> pd.DataFrame:
    """
    Lädt die vollständige TRAJECTORY und ergänzt t_s aus delta_cam_ns.
    """

    columns = [
        TRAJECTORY_TIME_DELTA_COLUMN,
        TRAJECTORY_FRAME_COLUMN,
        TRAJECTORY_VALUE_COLUMN,
    ]

    require_columns(TRAJECTORY_CSV, columns)

    df = pd.read_csv(TRAJECTORY_CSV, usecols=columns)

    df[TRAJECTORY_FRAME_COLUMN] = pd.to_numeric(
        df[TRAJECTORY_FRAME_COLUMN],
        errors="raise",
    ).astype(int)

    df["t_s"] = time_from_delta_cam_ns(df[TRAJECTORY_TIME_DELTA_COLUMN])

    df[TRAJECTORY_VALUE_COLUMN] = pd.to_numeric(
        df[TRAJECTORY_VALUE_COLUMN],
        errors="coerce",
    )

    return df


def load_trimmed() -> pd.DataFrame:
    """
    Lädt TRIMMED.

    Wichtig:
    TRIMMED muss frame_idx enthalten, damit der Ausschnitt auf die vollständige
    TRAJECTORY-Zeitbasis synchronisiert werden kann.
    """

    columns = [
        TRIMMED_FRAME_COLUMN,
        TRIMMED_VALUE_COLUMN,
    ]

    require_columns(TRIMMED_CSV, columns)

    df = pd.read_csv(TRIMMED_CSV, usecols=columns)

    df[TRIMMED_FRAME_COLUMN] = pd.to_numeric(
        df[TRIMMED_FRAME_COLUMN],
        errors="raise",
    ).astype(int)

    df[TRIMMED_VALUE_COLUMN] = pd.to_numeric(
        df[TRIMMED_VALUE_COLUMN],
        errors="coerce",
    )

    return df


def load_dmp() -> pd.DataFrame:
    """
    Lädt den DMP-Rollout.

    t_s ist hier bereits eine Zeitspalte und wird NICHT rekonstruiert.
    rollout_rotation_rad wird in Grad umgerechnet und im Vorzeichen invertiert.
    """

    columns = [
        DMP_TIME_COLUMN,
        DMP_VALUE_COLUMN,
    ]

    require_columns(DMP_CSV, columns)

    df = pd.read_csv(DMP_CSV, usecols=columns)

    df[DMP_TIME_COLUMN] = pd.to_numeric(
        df[DMP_TIME_COLUMN],
        errors="raise",
    )

    rollout_rad = pd.to_numeric(
        df[DMP_VALUE_COLUMN],
        errors="coerce",
    ).to_numpy(dtype=float)

    df["rollout_rotation_deg_aligned"] = -np.rad2deg(rollout_rad) + 360 + 19 #.851280212402344

    return df


def synchronize_trimmed_to_trajectory(
    trajectory_df: pd.DataFrame,
    trimmed_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Synchronisiert TRIMMED über frame_idx auf die Zeitbasis der vollständigen TRAJECTORY.
    """

    frame_time_lookup = trajectory_df[
        [TRAJECTORY_FRAME_COLUMN, "t_s"]
    ].drop_duplicates(subset=[TRAJECTORY_FRAME_COLUMN])

    synced = trimmed_df.merge(
        frame_time_lookup,
        left_on=TRIMMED_FRAME_COLUMN,
        right_on=TRAJECTORY_FRAME_COLUMN,
        how="left",
        validate="one_to_one",
    )

    if synced["t_s"].isna().any():
        missing_frames = synced.loc[
            synced["t_s"].isna(),
            TRIMMED_FRAME_COLUMN,
        ].tolist()

        raise ValueError(
            "Für mindestens einen TRIMMED-frame_idx wurde keine Zeit in "
            "TRAJECTORY gefunden.\n"
            f"Fehlende frame_idx-Werte, erste Beispiele: {missing_frames[:10]}"
        )

    return synced


def synchronize_dmp_to_trimmed(
    dmp_df: pd.DataFrame,
    trimmed_synced_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Synchronisiert den DMP-Rollout auf den Startzeitpunkt des TRIMMED-Segments.

    Annahmen:
    - DMP t_s startet relativ zum Rollout.
    - Der Rollout beginnt am ersten TRIMMED-Zeitpunkt.
    - Die Zeilenanzahl ist identisch oder mindestens plausibel ähnlich.
    """

    dmp_aligned = dmp_df.copy()

    trimmed_start_time_s = float(trimmed_synced_df["t_s"].iloc[0])

    dmp_t = dmp_aligned[DMP_TIME_COLUMN].to_numpy(dtype=float)
    dmp_t_relative = dmp_t - dmp_t[0]

    dmp_aligned["t_s_aligned"] = trimmed_start_time_s + dmp_t_relative

    if len(dmp_aligned) != len(trimmed_synced_df):
        print(
            "Warnung: DMP und TRIMMED haben unterschiedliche Zeilenanzahlen.\n"
            f"TRIMMED: {len(trimmed_synced_df)} Zeilen\n"
            f"DMP:     {len(dmp_aligned)} Zeilen\n"
            "Der DMP wird trotzdem über seine eigene t_s-Zeitbasis geplottet."
        )

    return dmp_aligned


def determine_xlim(trimmed_synced_df: pd.DataFrame) -> Tuple[float, float]:
    if X_LIMIT_S is not None:
        return X_LIMIT_S

    segment_start_s = float(trimmed_synced_df["t_s"].min())
    segment_end_s = float(trimmed_synced_df["t_s"].max())

    return (
        max(0.0, segment_start_s - AUTO_X_PADDING_S),
        segment_end_s + AUTO_X_PADDING_S,
    )


# ============================================================
# 6) Plot
# ============================================================

def create_lifecycle_plot() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trajectory_df = load_trajectory()
    trimmed_df = load_trimmed()
    dmp_df = load_dmp()

    trimmed_synced_df = synchronize_trimmed_to_trajectory(
        trajectory_df=trajectory_df,
        trimmed_df=trimmed_df,
    )

    dmp_aligned_df = synchronize_dmp_to_trimmed(
        dmp_df=dmp_df,
        trimmed_synced_df=trimmed_synced_df,
    )

    segment_start_s = float(trimmed_synced_df["t_s"].min())
    segment_end_s = float(trimmed_synced_df["t_s"].max())

    xlim = determine_xlim(trimmed_synced_df)

    fig, ax = new_figure(
        width=FIGURE_WIDTH,
        aspect=FIGURE_ASPECT,
    )

    # Segmentbereich im Hintergrund markieren
    ax.axvspan(
        segment_start_s,
        segment_end_s,
        color=SEGMENT_SHADE_COLOR,
        alpha=SEGMENT_SHADE_ALPHA,
        linewidth=0,
        zorder=0,
    )

    # TRAJECTORY: vollständige Zeitbasis
    ax.plot(
        trajectory_df["t_s"].to_numpy(dtype=float),
        trajectory_df[TRAJECTORY_VALUE_COLUMN].to_numpy(dtype=float),
        label=TRAJECTORY_LABEL,
        color=TRAJECTORY_COLOR,
        linewidth=LINEWIDTHS["thin"],
        zorder=1,
    )

    # TRIMMED: nur segmentierter Ausschnitt
    ax.plot(
        trimmed_synced_df["t_s"].to_numpy(dtype=float),
        trimmed_synced_df[TRIMMED_VALUE_COLUMN].to_numpy(dtype=float),
        label=TRIMMED_LABEL,
        color=TRIMMED_COLOR,
        linewidth=LINEWIDTHS["main"],
        zorder=3,
    )

    # DMP: t_s auf TRIMMED-Start verschoben, rad -> deg, Vorzeichen invertiert
    ax.plot(
        dmp_aligned_df["t_s_aligned"].to_numpy(dtype=float),
        dmp_aligned_df["rollout_rotation_deg_aligned"].to_numpy(dtype=float),
        label=DMP_LABEL,
        color=DMP_COLOR,
        linewidth=LINEWIDTHS["main"],
        zorder=4,
    )

    style_axis(
        ax=ax,
        xlabel="Zeit [s]",
        ylabel=r"$\theta$ [°]",
        # title=r"Datenobjekt-Lebenslauf von Run $\mathit{2026\text{-}02\text{-}12\_17\text{-}21\text{-}09}$",
        # title=r"Datenobjekt-Lebenslauf von Run $\mathit{2026\text{-}02\text{-}12\_17\text{-}21\text{-}09}$",
        xlim=xlim,
        grid=True,
        box=True,
    )

    set_time_ticks(ax, n_ticks=N_TIME_TICKS)

    ax.legend(loc="best")

    output_path = OUTPUT_DIR / f"{OUTPUT_NAME}.pdf"

    save_figure(
        fig=fig,
        output_path=output_path,
        dpi=300,
        tight=False,
    )


def main() -> None:
    create_lifecycle_plot()


if __name__ == "__main__":
    main()