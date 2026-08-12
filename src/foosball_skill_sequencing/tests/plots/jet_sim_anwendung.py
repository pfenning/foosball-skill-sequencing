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

OUTPUT_DIR = Path(r"\\tsclient\_home_penny_Documents_Masterthesis\Verteidigung\Graphiken usw\Folie-16_Sim-Anwendung\jet-shot")

TIME_REFERENCE_COLUMN = "t_s"

N_TIME_TICKS = 4

# Linker Plot: vollständige Geschwindigkeit
FULL_VELOCITY_X_LIMIT_S: Optional[Tuple[float, float]] = None
FULL_VELOCITY_Y_LIMIT: Optional[Tuple[float, float]] = None

# Rechter Plot: Close-up der ersten 12 Steps
CLOSEUP_NUM_STEPS = 14
CLOSEUP_Y_LIMIT: Optional[Tuple[float, float]] = (5.2, 5.65)

# Ungefilterte Trajektorie: nur diese Frames verwenden
UNFILTERED_FRAME_START = 430
UNFILTERED_FRAME_END = 483

# Offset der ungefilterten Winkeltrajektorie
# UNFILTERED_DEG_OFFSET = 379.0


# ============================================================
# 2) Dateien
# ============================================================

# Zeitreferenz: enthält t_s des DMP-Rollouts
DMP_OFFLINE_ROLLOUT_FILE = Path(
    r"D:\____foosball_skill_dataset\_application\sim_DMPs_transl_umg\skill_004\2026-02-12_17-21-09\2026-02-12_17-21-09_DMP_offline_rollout_after_sim.csv"
)

# DMP-Anwendung in der Simulation
DMP_SIM_LOG_FILE = Path(
    r"D:\____foosball_skill_dataset\_application\sim_DMPs_transl_umg\skill_004\2026-02-12_17-21-09\2026-02-12_17-21-09_SIM_log.csv"
)

# Trajektorien-Anwendung in der Simulation
TRAJECTORY_SIM_LOG_FILE = Path(
    r"D:\____foosball_skill_dataset\_application\previous\sim_v-01_raw_trimmed_trajectories\skill_004\2026-02-12_17-21-09_trimmed_SIM_log.csv"
)

# Zusätzliche Datei für die ungefilterte Trajektorie
UNFILTERED_TRAJECTORY_FILE = Path(
    r"D:\____foosball_skill_dataset\derived\trajectory\skill_004\2026-02-12_17-21-09\2026-02-12_17-21-09_filtered.csv"
)


# ============================================================
# 3) Spalten
# ============================================================

# # Geschwindigkeiten aus dem DMP-Sim-Log
# SRC_VEL_COLUMN = "src_revolute_vel"
# DMP_SIM_VEL_COLUMN = "post_rod_revolute_vel"
#
# # Geschwindigkeit aus dem Trajektorien-Sim-Log
# TRAJ_SIM_VEL_COLUMN = "post_rod_revolute_vel"
#
# # Ungefilterter Winkel, aus dem Geschwindigkeit berechnet wird
# # UNFILTERED_FRAME_COLUMN = "frame_idx"
# # UNFILTERED_ANGLE_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered"
# # Ungefilterte Drehgeschwindigkeit
# UNFILTERED_FRAME_COLUMN = "frame_idx"
# UNFILTERED_VEL_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_vel"



SRC_VEL_COLUMN = "src_revolute_pos"
DMP_SIM_VEL_COLUMN = "post_rod_revolute_pos"

# Geschwindigkeit aus dem Trajektorien-Sim-Log
TRAJ_SIM_VEL_COLUMN = "post_rod_revolute_pos"

# Ungefilterter Winkel, aus dem Geschwindigkeit berechnet wird
# UNFILTERED_FRAME_COLUMN = "frame_idx"
# UNFILTERED_ANGLE_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_unfiltered"
# Ungefilterte Drehgeschwindigkeit
UNFILTERED_FRAME_COLUMN = "frame_idx"
UNFILTERED_VEL_COLUMN = "bar_3_b_angle_combined_unwrapped_deg_pos"


# ============================================================
# 4) Labels und Farben
# ============================================================

# UNFILTERED_LABEL = "ungefilterte Trajektorie"
# SRC_LABEL = "gefilterte Trajektorie"
# DMP_SIM_LABEL = "DMP-Anwendung"
# TRAJ_SIM_LABEL = "Trajektorien-Anwendung"
#
# UNFILTERED_COLOR = COLORS["raw"]
# SRC_COLOR = COLORS["green"]
# DMP_SIM_COLOR = COLORS["blue"]
# TRAJ_SIM_COLOR = COLORS["orange"]
#
# UNFILTERED_LINEWIDTH = LINEWIDTHS["thin"]
# SRC_LINEWIDTH = LINEWIDTHS["raw"]
# SIM_LINEWIDTH = LINEWIDTHS["main"]

        # SRC_LABEL = "Trajektorie"
        # DMP_SIM_LABEL = "DMP-Anwendung"
        # TRAJ_SIM_LABEL = "Trajektorien-Anwendung"
        #
        # SRC_COLOR = COLORS["raw"]
        # DMP_SIM_COLOR = COLORS["blue"]
        # TRAJ_SIM_COLOR = COLORS["orange"]
        #
        # SRC_LINEWIDTH = LINEWIDTHS["raw"]
        # SIM_LINEWIDTH = LINEWIDTHS["main"]
SRC_LABEL = "Rohtrajektorie"
TRAJ_SIM_LABEL = "Trajektorien-Anwendung"
DMP_SIM_LABEL = "DMP-Anwendung"

SRC_COLOR = "#ff950e"        # dunkles Grau
TRAJ_SIM_COLOR = "#FF0000"   # Rot
DMP_SIM_COLOR = "#25698A"    # dunkles Blau

SRC_LINEWIDTH = LINEWIDTHS["raw"]
SIM_LINEWIDTH = LINEWIDTHS["main"]



SHOW_CLOSEUP_REGION_IN_FULL_PLOT = True
CLOSEUP_REGION_COLOR = COLORS["blue"]
CLOSEUP_REGION_ALPHA = 0.08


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
    xlim: Optional[Tuple[float, float]]
    ylim: Optional[Tuple[float, float]]
    closeup_first_steps: bool
    include_unfiltered_velocity: bool
    curves: List[CurveSpec]


FULL_VELOCITY_PLOT = PlotSpec(
    output_name="jet_skill_simulation_position_full",
    title="Rotation",
    ylabel=r"$\theta$ [rad]",
    xlim=FULL_VELOCITY_X_LIMIT_S,
    ylim=FULL_VELOCITY_Y_LIMIT,
    closeup_first_steps=False,
    include_unfiltered_velocity=False,
    curves=[
        CurveSpec(
            path=DMP_SIM_LOG_FILE,
            column=SRC_VEL_COLUMN,
            label=SRC_LABEL,
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            zorder=2,
        ),
        CurveSpec(
            path=DMP_SIM_LOG_FILE,
            column=DMP_SIM_VEL_COLUMN,
            label=DMP_SIM_LABEL,
            color=DMP_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            zorder=3,
        ),
        CurveSpec(
            path=TRAJECTORY_SIM_LOG_FILE,
            column=TRAJ_SIM_VEL_COLUMN,
            label=TRAJ_SIM_LABEL,
            color=TRAJ_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            zorder=4,
        ),
    ],
)


VELOCITY_CLOSEUP_PLOT = PlotSpec(
    output_name="jet_skill_simulation_position_closeup",
    title="Rotation, Close-up",
    ylabel=r"$\theta$ [rad]",
    xlim=None,
    ylim=CLOSEUP_Y_LIMIT,
    closeup_first_steps=True,
    include_unfiltered_velocity=False,
    curves=[
        CurveSpec(
            path=DMP_SIM_LOG_FILE,
            column=SRC_VEL_COLUMN,
            label=SRC_LABEL,
            color=SRC_COLOR,
            linewidth=SRC_LINEWIDTH,
            zorder=1,
        ),
        CurveSpec(
            path=DMP_SIM_LOG_FILE,
            column=DMP_SIM_VEL_COLUMN,
            label=DMP_SIM_LABEL,
            color=DMP_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            zorder=3,
        ),
        CurveSpec(
            path=TRAJECTORY_SIM_LOG_FILE,
            column=TRAJ_SIM_VEL_COLUMN,
            label=TRAJ_SIM_LABEL,
            color=TRAJ_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            zorder=4,
        ),
    ],
)


PLOTS = [
    FULL_VELOCITY_PLOT,
    VELOCITY_CLOSEUP_PLOT,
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
    - t_s ist bereits eine Zeitspalte.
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

    return t_s


def load_series_with_reference_time(
    csv_path: Path,
    value_column: str,
    t_reference_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lädt eine Messreihe und koppelt sie an die externe t_s-Zeitbasis.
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


# def load_unfiltered_velocity(
#     t_reference_s: np.ndarray,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """
#     Lädt die ungefilterte Winkeltrajektorie aus der zusätzlichen Datei,
#     beschränkt sie über frame_idx auf [430, 483], korrigiert den Offset,
#     rechnet deg -> rad und berechnet daraus die Drehgeschwindigkeit.
#
#     Ergebnis:
#     - t_s: t_reference_s für die entsprechenden Segment-Samples
#     - omega_rad_s: numerische Ableitung in rad/s
#     """
#
#     require_columns(
#         UNFILTERED_TRAJECTORY_FILE,
#         [UNFILTERED_FRAME_COLUMN, UNFILTERED_ANGLE_COLUMN],
#     )
#
#     df = pd.read_csv(
#         UNFILTERED_TRAJECTORY_FILE,
#         usecols=[UNFILTERED_FRAME_COLUMN, UNFILTERED_ANGLE_COLUMN],
#     )
#
#     df[UNFILTERED_FRAME_COLUMN] = pd.to_numeric(
#         df[UNFILTERED_FRAME_COLUMN],
#         errors="raise",
#     ).astype(int)
#
#     df[UNFILTERED_ANGLE_COLUMN] = pd.to_numeric(
#         df[UNFILTERED_ANGLE_COLUMN],
#         errors="coerce",
#     )
#
#     df_segment = df[
#         (df[UNFILTERED_FRAME_COLUMN] >= UNFILTERED_FRAME_START)
#         & (df[UNFILTERED_FRAME_COLUMN] <= UNFILTERED_FRAME_END)
#     ].copy()
#
#     if df_segment.empty:
#         raise ValueError(
#             f"Keine Frames im Bereich [{UNFILTERED_FRAME_START}, "
#             f"{UNFILTERED_FRAME_END}] in Datei:\n{UNFILTERED_TRAJECTORY_FILE}"
#         )
#
#     theta_deg = df_segment[UNFILTERED_ANGLE_COLUMN].to_numpy(dtype=float)
#
#     # Offsetkorrektur und Umrechnung in rad
#     theta_rad = np.deg2rad(theta_deg - UNFILTERED_DEG_OFFSET)
#
#     theta_rad = theta_rad.copy()
#     theta_rad[~np.isfinite(theta_rad)] = np.nan
#
#     n = min(len(theta_rad), len(t_reference_s))
#
#     if len(theta_rad) != len(t_reference_s):
#         print(
#             "Warnung: Länge der ungefilterten Trajektorie und der Rollout-Zeitbasis "
#             "unterscheiden sich.\n"
#             f"Frames [{UNFILTERED_FRAME_START}, {UNFILTERED_FRAME_END}]: "
#             f"{len(theta_rad)} Werte\n"
#             f"t_reference_s: {len(t_reference_s)} Werte\n"
#             f"Es werden die ersten {n} Werte verwendet."
#         )
#
#     t_s = t_reference_s[:n]
#     theta_rad = theta_rad[:n]
#
#     if len(t_s) < 2:
#         raise ValueError("Für die Berechnung der ungefilterten Geschwindigkeit werden mindestens zwei Zeitpunkte benötigt.")
#
#     if not np.all(np.diff(t_s) > 0):
#         raise ValueError("t_s ist nicht streng monoton steigend. Numerische Ableitung nicht möglich.")
#
#     omega_rad_s = np.gradient(theta_rad, t_s)
#
#     return t_s, omega_rad_s

def load_unfiltered_velocity(
    t_reference_s: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Lädt die ungefilterte Drehgeschwindigkeit aus der zusätzlichen Datei.

    Wichtig:
    - Es wird direkt die vorhandene Geschwindigkeitsspalte gelesen.
    - Es wird keine numerische Ableitung berechnet.
    - Es werden nur Frames im Bereich [430, 483] verwendet.
    - Die Zeitbasis wird über t_reference_s an den Rollout gekoppelt.
    """

    require_columns(
        UNFILTERED_TRAJECTORY_FILE,
        [UNFILTERED_FRAME_COLUMN, UNFILTERED_VEL_COLUMN],
    )

    df = pd.read_csv(
        UNFILTERED_TRAJECTORY_FILE,
        usecols=[UNFILTERED_FRAME_COLUMN, UNFILTERED_VEL_COLUMN],
    )

    df[UNFILTERED_FRAME_COLUMN] = pd.to_numeric(
        df[UNFILTERED_FRAME_COLUMN],
        errors="raise",
    ).astype(int)

    df[UNFILTERED_VEL_COLUMN] = pd.to_numeric(
        df[UNFILTERED_VEL_COLUMN],
        errors="coerce",
    )

    df_segment = df[
        (df[UNFILTERED_FRAME_COLUMN] >= UNFILTERED_FRAME_START)
        & (df[UNFILTERED_FRAME_COLUMN] <= UNFILTERED_FRAME_END)
    ].copy()

    if df_segment.empty:
        raise ValueError(
            f"Keine Frames im Bereich [{UNFILTERED_FRAME_START}, "
            f"{UNFILTERED_FRAME_END}] in Datei:\n{UNFILTERED_TRAJECTORY_FILE}"
        )

    # omega = df_segment[UNFILTERED_VEL_COLUMN].to_numpy(dtype=float)
    # omega = omega.copy()
    # omega[~np.isfinite(omega)] = np.nan

    omega = df_segment[UNFILTERED_VEL_COLUMN].to_numpy(dtype=float)

    # °/s -> rad/s und Vorzeichen invertieren
    omega = -np.deg2rad(omega)

    omega = omega.copy()
    omega[~np.isfinite(omega)] = np.nan

    n = min(len(omega), len(t_reference_s))

    if len(omega) != len(t_reference_s):
        print(
            "Warnung: Länge der ungefilterten Geschwindigkeitsreihe und der "
            "Rollout-Zeitbasis unterscheiden sich.\n"
            f"Frames [{UNFILTERED_FRAME_START}, {UNFILTERED_FRAME_END}]: "
            f"{len(omega)} Werte\n"
            f"t_reference_s: {len(t_reference_s)} Werte\n"
            f"Es werden die ersten {n} Werte verwendet."
        )

    return t_reference_s[:n], omega[:n]

#
# def determine_xlim(
#     t_reference_s: np.ndarray,
#     requested_xlim: Optional[Tuple[float, float]],
#     closeup_first_steps: bool,
# ) -> Tuple[float, float]:
#     if requested_xlim is not None:
#         return requested_xlim
#
#     if closeup_first_steps:
#         if len(t_reference_s) < CLOSEUP_NUM_STEPS:
#             raise ValueError(
#                 f"Für CLOSEUP_NUM_STEPS={CLOSEUP_NUM_STEPS} enthält t_s "
#                 f"nur {len(t_reference_s)} Werte."
#             )
#
#         return float(t_reference_s[0]), float(t_reference_s[CLOSEUP_NUM_STEPS - 1])
#
#     return float(t_reference_s[0]), float(t_reference_s[-1])

def determine_xlim(
    t_reference_s: np.ndarray,
    requested_xlim: Optional[Tuple[float, float]],
    closeup_first_steps: bool,
) -> Tuple[float, float]:
    if requested_xlim is not None:
        return requested_xlim

    if closeup_first_steps:
        # Gemeint sind 12 Steps = 12 Zeitintervalle.
        # Dafür braucht man die Punkte 0 ... 12, also 13 Stützstellen.
        if len(t_reference_s) <= CLOSEUP_NUM_STEPS:
            raise ValueError(
                f"Für CLOSEUP_NUM_STEPS={CLOSEUP_NUM_STEPS} werden mindestens "
                f"{CLOSEUP_NUM_STEPS + 1} Zeitpunkte benötigt. "
                f"Vorhanden: {len(t_reference_s)}"
            )

        t_left = float(t_reference_s[0])
        t_right = float(t_reference_s[CLOSEUP_NUM_STEPS])

        # Kleine rechte Toleranz, damit der letzte Step nicht direkt am Rand klebt.
        dt_last = float(t_reference_s[CLOSEUP_NUM_STEPS] - t_reference_s[CLOSEUP_NUM_STEPS - 1])
        t_right = t_right + 0.10 * dt_last

        return t_left, t_right

    return float(t_reference_s[0]), float(t_reference_s[-1])


# ============================================================
# 7) Plot
# ============================================================

def plot_one(
    spec: PlotSpec,
    t_reference_s: np.ndarray,
) -> None:
    fig, ax = new_figure(
        width="subfigure",
        aspect="16:9",
    )

    xlim = determine_xlim(
        t_reference_s=t_reference_s,
        requested_xlim=spec.xlim,
        closeup_first_steps=spec.closeup_first_steps,
    )

    # Im vollständigen linken Plot den Bereich markieren,
    # der rechts als Close-up gezeigt wird.
    if SHOW_CLOSEUP_REGION_IN_FULL_PLOT and not spec.closeup_first_steps:
        closeup_xlim = determine_xlim(
            t_reference_s=t_reference_s,
            requested_xlim=None,
            closeup_first_steps=True,
        )

        ax.axvspan(
            closeup_xlim[0],
            closeup_xlim[1],
            color=CLOSEUP_REGION_COLOR,
            alpha=CLOSEUP_REGION_ALPHA,
            linewidth=0,
            zorder=0,
        )

    # Ungefilterte Geschwindigkeit aus der zusätzlichen Datei
    if spec.include_unfiltered_velocity:
        t_unfiltered, omega_unfiltered = load_unfiltered_velocity(
            t_reference_s=t_reference_s,
        )

        ax.plot(
            t_unfiltered,
            omega_unfiltered,
            label=UNFILTERED_LABEL,
            color=UNFILTERED_COLOR,
            linewidth=UNFILTERED_LINEWIDTH,
            zorder=1,
        )

    # Gefilterte Trajektorie + Simulationsanwendungen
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

    set_time_ticks(ax, n_ticks=N_TIME_TICKS)

    save_figure(
        fig=fig,
        output_path=OUTPUT_DIR / f"{spec.output_name}.pdf",
        dpi=300,
        tight=False,
    )


# def build_legend_handles_and_labels() -> tuple[list, list]:
#     labels = [
#         UNFILTERED_LABEL,
#         SRC_LABEL,
#         DMP_SIM_LABEL,
#         TRAJ_SIM_LABEL,
#     ]
#
#     handles = [
#         Line2D(
#             [0],
#             [0],
#             color=UNFILTERED_COLOR,
#             linewidth=UNFILTERED_LINEWIDTH,
#             label=UNFILTERED_LABEL,
#         ),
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
#             color=DMP_SIM_COLOR,
#             linewidth=SIM_LINEWIDTH,
#             label=DMP_SIM_LABEL,
#         ),
#         Line2D(
#             [0],
#             [0],
#             color=TRAJ_SIM_COLOR,
#             linewidth=SIM_LINEWIDTH,
#             label=TRAJ_SIM_LABEL,
#         ),
#     ]
#
#     return handles, labels

            # def build_legend_handles_and_labels() -> tuple[list, list]:
            #     labels = [
            #         SRC_LABEL,
            #         DMP_SIM_LABEL,
            #         TRAJ_SIM_LABEL,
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
            #             color=DMP_SIM_COLOR,
            #             linewidth=SIM_LINEWIDTH,
            #             label=DMP_SIM_LABEL,
            #         ),
            #         Line2D(
            #             [0],
            #             [0],
            #             color=TRAJ_SIM_COLOR,
            #             linewidth=SIM_LINEWIDTH,
            #             label=TRAJ_SIM_LABEL,
            #         ),
            #     ]
            #
            #     return handles, labels

def build_legend_handles_and_labels() -> tuple[list, list]:
    labels = [
        SRC_LABEL,
        TRAJ_SIM_LABEL,
        DMP_SIM_LABEL,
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
            color=TRAJ_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            label=TRAJ_SIM_LABEL,
        ),
        Line2D(
            [0],
            [0],
            color=DMP_SIM_COLOR,
            linewidth=SIM_LINEWIDTH,
            label=DMP_SIM_LABEL,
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
        output_path=OUTPUT_DIR / "legend_jet_skill_simulation_velocity.pdf",
        width="wide",
        ncol=3,
        # ncol=4,
        height_in=0.35,
        dpi=300,
    )


if __name__ == "__main__":
    main()