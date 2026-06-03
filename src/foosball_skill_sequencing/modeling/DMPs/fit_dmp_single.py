from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from src.external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP

# ============================================================
# Manuell anpassen
# ============================================================

INPUT_CSV = r"D:\__FINAL_dataset_foosball-skill-sequencing_V1\3_derived-from-recording\2_demo_trimmed\session_2026-02-12_trimming_v-03\skill_004\2026-02-12_17-20-20_trimmed.csv"
OUTPUT_DIR = r"D:\_FINAL_Ausarbeitung_Graphiken\dmp_jet_25_fitted_NEW-TIME-BASIS"

# Nominalwert/Fallback. Der eigentliche DMP-Fit verwendet delta_cam_ns.
DT = 1.0 / 250.0

DELTA_CAM_NS_COL = "delta_cam_ns"

NUM_RBFS = 25
KERNEL = "gaussian"
GAIN_SCALE = 5.0
TAU_SCALE = 1.0
WEIGHT_SCALE = 1.0

MAKE_PLOT = True

# skill_009 nutzt bar_5_b, alle anderen hier betrachteten Skills bar_3_b.
BAR_PREFIX_BY_SKILL = {
    "skill_009": "bar_5_b",
}

DEFAULT_BAR_PREFIX = "bar_3_b"

# Konstanter Marker-Offset für Rotation.
ROTATION_OFFSET_SKILLS = {"skill_004", "skill_007"}
ROTATION_FRONT_PIN_DEG = 44.0

# ============================================================
# Koordinatensystem-Anpassung für Simulation
# ============================================================

SIM_COORDINATE_TRANSFORM = True

SIM_TRANSLATION_SIGN = +1.0  # -1.0
SIM_ROTATION_SIGN = -1.0


# ============================================================
# Hilfsfunktionen
# ============================================================

def infer_skill_name(input_csv: Path) -> str:
    for part in input_csv.parts:
        if part.startswith("skill_"):
            return part
    raise ValueError(f"Kein skill_*-Ordner im Pfad gefunden: {input_csv}")


def bar_prefix_for_skill(skill: str) -> str:
    return BAR_PREFIX_BY_SKILL.get(skill, DEFAULT_BAR_PREFIX)


def yaml_safe(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): yaml_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [yaml_safe(v) for v in x]
    if isinstance(x, np.ndarray):
        return yaml_safe(x.tolist())
    if torch.is_tensor(x):
        return yaml_safe(x.detach().cpu().numpy())
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            yaml_safe(data),
            f,
            sort_keys=False,
            allow_unicode=True,
        )


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Fehlende Spalten: {missing}")


def make_time_axis_from_delta_cam_ns(
        df: pd.DataFrame,
        col: str = DELTA_CAM_NS_COL,
) -> tuple[np.ndarray, float]:
    """
    Erstellt eine absolute Zeitachse aus delta_cam_ns.

    Annahme:
    delta_cam_ns[i] beschreibt den Zeitabstand zwischen Frame i-1 und Frame i.
    Frame 0 wird als Startzeitpunkt t = 0 interpretiert.

    Rückgabe:
    - t_s: kumulative reale Zeitachse in Sekunden
    - dt_rollout_s: äquivalente konstante Schrittweite für den DMP-Rollout
    """
    require_columns(df, [col])

    delta_ns = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)

    if len(delta_ns) < 2:
        raise ValueError("Für den DMP-Fit werden mindestens zwei Samples benötigt.")

    delta_s = delta_ns * 1e-9

    # Das erste Sample definiert den Start der Trajektorie.
    delta_s[0] = 0.0

    if not np.all(np.isfinite(delta_s)):
        raise ValueError(f"Nicht-finite Werte in {col}.")

    if np.any(delta_s[1:] <= 0.0):
        bad_idx = np.where(delta_s[1:] <= 0.0)[0] + 1
        raise ValueError(
            f"Nicht-positive Frame-Deltas in {col}, erste Indizes: {bad_idx[:10].tolist()}"
        )

    t_s = np.cumsum(delta_s).astype(np.float64)

    duration_s = float(t_s[-1])
    if duration_s <= 0.0:
        raise ValueError("Aus delta_cam_ns ergibt sich keine positive Trajektoriendauer.")

    # integrate2() integriert äquidistant. Deshalb wird eine konstante
    # Schrittweite gewählt, die dieselbe Gesamtdauer wie die reale Zeitachse ergibt.
    dt_rollout_s = duration_s / float(len(t_s) - 1)

    return t_s, float(dt_rollout_s)


def make_dmp_params(
        dt: float,
        num_rbfs: int,
        kernel: str,
        gain_scale: float,
        tau_scale: float,
        weight_scale: float,
) -> Dict[str, Any]:
    return {
        "dt": float(dt),
        "rbfs": {
            "numRBFs": int(num_rbfs),
            "kernel": str(kernel),
        },
        "gains": {
            "scale": float(gain_scale),
            "fixed": True,
        },
        "tau": {
            "scale": float(tau_scale),
            "fixed": True,
        },
        "weight_scale": float(weight_scale),
    }


def candidate_id(
        num_rbfs: int,
        kernel: str,
        gain_scale: float,
        tau_scale: float,
        weight_scale: float,
) -> str:
    def fmt(x: Any) -> str:
        return str(x).replace(".", "p").replace("-", "m")

    return (
        f"rbf{fmt(num_rbfs)}_"
        f"gain{fmt(gain_scale)}_"
        f"tau{fmt(tau_scale)}_"
        f"ws{fmt(weight_scale)}_"
        f"{kernel}"
    )


def dmp_array(dmp: DiscreteDMP, *names: str) -> np.ndarray:
    for name in names:
        if hasattr(dmp, name):
            x = getattr(dmp, name)
            if torch.is_tensor(x):
                return x.detach().cpu().numpy().astype(np.float64)
            return np.asarray(x, dtype=np.float64)

    return np.asarray([], dtype=np.float64)


def dmp_scalar(dmp: DiscreteDMP, *names: str) -> float:
    arr = dmp_array(dmp, *names).reshape(-1)
    if arr.size == 0:
        return float("nan")
    return float(arr[0])


def compute_metrics(y_demo: np.ndarray, y_rollout: np.ndarray) -> Dict[str, float]:
    err = y_demo - y_rollout

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))

    return {
        "rmse": rmse,
        "mae": mae,
    }


def compute_nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    scale = float(np.ptp(y_true))
    if scale <= 1e-12:
        scale = 1.0

    return float(rmse / scale)


def fit_1d_dmp(
        y_demo: np.ndarray,
        dy_demo: np.ndarray,
        ddy_demo: np.ndarray,
        t_s: np.ndarray,
        params: Dict[str, Any],
) -> tuple[DiscreteDMP, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fittet einen eindimensionalen DMP.

    Wichtig:
    - y_demo, dy_demo und ddy_demo werden unverändert verwendet.
    - t_s ist die reale kumulative Zeitachse aus delta_cam_ns.
    - Der Rollout erfolgt anschließend mit konstanter DMP-Schrittweite params["dt"].
    """
    if len(t_s) != len(y_demo):
        raise ValueError("t_s und y_demo haben unterschiedliche Längen.")

    if len(y_demo) < 2:
        raise ValueError("Für den DMP-Fit werden mindestens zwei Samples benötigt.")

    if not np.all(np.diff(t_s) > 0.0):
        raise ValueError("t_s muss streng monoton steigen.")

    steps = len(y_demo) - 1

    dmp = DiscreteDMP(
        params,
        actions_num=1,
        num_seqs=1,
    )

    q = torch.from_numpy(y_demo.astype(np.float32))[:, None]
    qd = torch.from_numpy(dy_demo.astype(np.float32))[:, None]
    qdd = torch.from_numpy(ddy_demo.astype(np.float32))[:, None]

    # Reale absolute Zeitachse aus delta_cam_ns.
    t_tensor = torch.from_numpy(t_s.astype(np.float32))[:, None]

    dmp.fit_to_trajectory(
        q,
        qd,
        qdd,
        t=t_tensor,
    )

    print("[CHECK FIT] n_samples:", len(y_demo))
    print("[CHECK FIT] steps:", steps)
    print("[CHECK FIT] t_start:", float(t_tensor[0].item()))
    print("[CHECK FIT] t_end:", float(t_tensor[-1].item()))
    print("[CHECK FIT] dmp_tau:", float(dmp.tau.detach().cpu().reshape(-1)[0].item()))
    print("[CHECK FIT] rollout_dt:", float(params["dt"]))

    y_rollout, dy_rollout = dmp.integrate2(steps)

    y_rollout = y_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
    dy_rollout = dy_rollout.detach().cpu().numpy().squeeze().astype(np.float64)

    t_rollout_s = np.arange(len(y_rollout), dtype=np.float64) * float(params["dt"])

    return dmp, t_rollout_s, y_rollout, dy_rollout


def save_theta(path: Path, dmp: DiscreteDMP) -> None:
    np.savez(
        path,
        omega=dmp_array(dmp, "w_forcing"),
        y0=dmp_array(dmp, "y0"),
        g=dmp_array(dmp, "g"),
        dy0=dmp_array(dmp, "dy0"),
        tau=dmp_array(dmp, "tau", "_tau"),
        alpha_z=dmp_array(dmp, "alpha_z", "_alpha_z"),
        beta=dmp_array(dmp, "beta", "_beta"),
        alpha_x=dmp_array(dmp, "alpha_x", "_alpha_x"),
        centers=dmp_array(dmp, "c"),
        widths=dmp_array(dmp, "h"),
    )


# ============================================================
# Hauptfunktion
# ============================================================

def fit_single_dmp(
        input_csv: str | Path = INPUT_CSV,
        output_dir: str | Path = OUTPUT_DIR,
        skill: Optional[str] = None,
        dt: float = DT,
        num_rbfs: int = NUM_RBFS,
        kernel: str = KERNEL,
        gain_scale: float = GAIN_SCALE,
        tau_scale: float = TAU_SCALE,
        weight_scale: float = WEIGHT_SCALE,
        make_plot: bool = MAKE_PLOT,
) -> Dict[str, Any]:
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if skill is None:
        skill = infer_skill_name(input_csv)

    bar_prefix = bar_prefix_for_skill(skill)

    translation_col = f"{bar_prefix}_y_trans_mm_filtered"
    translation_vel_col = f"{bar_prefix}_y_trans_mm_vel"
    translation_acc_col = f"{bar_prefix}_y_trans_mm_acc"

    rotation_col = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
    rotation_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
    rotation_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"

    df = pd.read_csv(input_csv, sep=",", decimal=".")

    require_columns(
        df,
        [
            DELTA_CAM_NS_COL,
            translation_col,
            translation_vel_col,
            translation_acc_col,
            rotation_col,
            rotation_vel_col,
            rotation_acc_col,
        ],
    )

    # ========================================================
    # Reale Zeitachse aus delta_cam_ns
    # ========================================================

    t_input_s, dmp_dt_s = make_time_axis_from_delta_cam_ns(
        df,
        col=DELTA_CAM_NS_COL,
    )

    # ========================================================
    # Rohwerte aus CSV lesen
    # ========================================================

    trans_mm = df[translation_col].to_numpy(dtype=np.float32)
    trans_vel_mm_s = df[translation_vel_col].to_numpy(dtype=np.float32)
    trans_acc_mm_s2 = df[translation_acc_col].to_numpy(dtype=np.float32)

    rot_deg_raw = df[rotation_col].to_numpy(dtype=np.float32)
    rot_vel_deg_s = df[rotation_vel_col].to_numpy(dtype=np.float32)
    rot_acc_deg_s2 = df[rotation_acc_col].to_numpy(dtype=np.float32)

    if len(trans_mm) != len(rot_deg_raw):
        raise ValueError("Translation und Rotation haben unterschiedliche Längen.")

    if len(trans_mm) != len(t_input_s):
        raise ValueError("Zeitachse und Trajektorie haben unterschiedliche Längen.")

    n_samples = len(trans_mm)

    # ========================================================
    # Optionaler Rotationsoffset VOR dem Fit
    # ========================================================

    rotation_offset_applied = skill in ROTATION_OFFSET_SKILLS

    if rotation_offset_applied:
        rotation_offset_deg = abs(float(rot_deg_raw[0]) - float(ROTATION_FRONT_PIN_DEG))
        rot_deg = rot_deg_raw - rotation_offset_deg
    else:
        rotation_offset_deg = 0.0
        rot_deg = rot_deg_raw.copy()

    # ========================================================
    # Einheitentransformation VOR dem Fit
    # ========================================================

    y_trans = trans_mm.astype(np.float64) / 1000.0
    dy_trans = trans_vel_mm_s.astype(np.float64) / 1000.0
    ddy_trans = trans_acc_mm_s2.astype(np.float64) / 1000.0

    y_rot = np.deg2rad(rot_deg.astype(np.float64))
    dy_rot = np.deg2rad(rot_vel_deg_s.astype(np.float64))
    ddy_rot = np.deg2rad(rot_acc_deg_s2.astype(np.float64))

    # ========================================================
    # Koordinatensystem-Anpassung VOR dem Fit
    # ========================================================

    if SIM_COORDINATE_TRANSFORM:
        y_trans = SIM_TRANSLATION_SIGN * y_trans
        dy_trans = SIM_TRANSLATION_SIGN * dy_trans
        ddy_trans = SIM_TRANSLATION_SIGN * ddy_trans

        y_rot = SIM_ROTATION_SIGN * (y_rot - 2 * np.pi)
        dy_rot = SIM_ROTATION_SIGN * dy_rot
        ddy_rot = SIM_ROTATION_SIGN * ddy_rot

    # ========================================================
    # DMP-Parameter
    # ========================================================

    params = make_dmp_params(
        dt=dmp_dt_s,
        num_rbfs=num_rbfs,
        kernel=kernel,
        gain_scale=gain_scale,
        tau_scale=tau_scale,
        weight_scale=weight_scale,
    )

    cid = candidate_id(
        num_rbfs=num_rbfs,
        kernel=kernel,
        gain_scale=gain_scale,
        tau_scale=tau_scale,
        weight_scale=weight_scale,
    )

    # ========================================================
    # DMP-Fits mit realer Zeitachse
    # ========================================================

    dmp_trans, t_rollout_trans_s, y_trans_rollout, dy_trans_rollout = fit_1d_dmp(
        y_demo=y_trans,
        dy_demo=dy_trans,
        ddy_demo=ddy_trans,
        t_s=t_input_s,
        params=params,
    )

    dmp_rot, t_rollout_rot_s, y_rot_rollout, dy_rot_rollout = fit_1d_dmp(
        y_demo=y_rot,
        dy_demo=dy_rot,
        ddy_demo=ddy_rot,
        t_s=t_input_s,
        params=params,
    )

    if len(t_rollout_trans_s) != len(t_rollout_rot_s):
        raise RuntimeError("Translations- und Rotations-DMP erzeugen unterschiedliche Rollout-Längen.")

    if not np.allclose(t_rollout_trans_s, t_rollout_rot_s):
        raise RuntimeError("Translations- und Rotations-DMP erzeugen unterschiedliche Rollout-Zeitachsen.")

    t_rollout_s = t_rollout_trans_s

    # ========================================================
    # Gemeinsame Evaluationszeitachse
    # ========================================================

    min_len = min(
        len(t_rollout_s),
        len(y_trans_rollout),
        len(dy_trans_rollout),
        len(y_rot_rollout),
        len(dy_rot_rollout),
    )

    t_rollout_s = t_rollout_s[:min_len]

    y_trans_rollout = y_trans_rollout[:min_len]
    dy_trans_rollout = dy_trans_rollout[:min_len]

    y_rot_rollout = y_rot_rollout[:min_len]
    dy_rot_rollout = dy_rot_rollout[:min_len]

    # Der DMP-Rollout ist äquidistant. Die Demonstration wurde aber mit realer,
    # potenziell leicht variabler Zeitachse gefittet. Für Metriken und CSV-Ausgabe
    # wird die Demonstration deshalb auf die Rollout-Zeitachse interpoliert.
    y_trans_eval = np.interp(t_rollout_s, t_input_s, y_trans)
    dy_trans_eval = np.interp(t_rollout_s, t_input_s, dy_trans)
    ddy_trans_eval = np.interp(t_rollout_s, t_input_s, ddy_trans)

    y_rot_eval = np.interp(t_rollout_s, t_input_s, y_rot)
    dy_rot_eval = np.interp(t_rollout_s, t_input_s, dy_rot)
    ddy_rot_eval = np.interp(t_rollout_s, t_input_s, ddy_rot)

    trans_metrics = compute_metrics(y_trans_eval, y_trans_rollout)
    rot_metrics = compute_metrics(y_rot_eval, y_rot_rollout)

    nrmse_translation = compute_nrmse(y_trans_eval, y_trans_rollout)
    nrmse_rotation = compute_nrmse(y_rot_eval, y_rot_rollout)
    score_mean_nrmse = float(np.mean([nrmse_translation, nrmse_rotation]))

    # ========================================================
    # Speichern
    # ========================================================

    rollout_csv = output_dir / "dmp_rollout.csv"
    plot_png = output_dir / "dmp_rollout.png"

    trans_theta_npz = output_dir / "theta_translation_dmp.npz"
    rot_theta_npz = output_dir / "theta_rotation_dmp.npz"

    metadata_yaml = output_dir / "metadata.yaml"

    df_out = pd.DataFrame({
        "t_s": t_rollout_s,

        "input_translation_m": y_trans_eval,
        "input_translation_velocity_m_s": dy_trans_eval,
        "input_translation_acceleration_m_s2": ddy_trans_eval,
        "rollout_translation_m": y_trans_rollout,
        "rollout_translation_velocity_m_s": dy_trans_rollout,
        "abs_error_translation_m": np.abs(y_trans_eval - y_trans_rollout),

        "input_rotation_rad": y_rot_eval,
        "input_rotation_velocity_rad_s": dy_rot_eval,
        "input_rotation_acceleration_rad_s2": ddy_rot_eval,
        "rollout_rotation_rad": y_rot_rollout,
        "rollout_rotation_velocity_rad_s": dy_rot_rollout,
        "abs_error_rotation_rad": np.abs(y_rot_eval - y_rot_rollout),
    })

    df_out.to_csv(
        rollout_csv,
        sep=",",
        decimal=".",
        index=False,
    )

    save_theta(trans_theta_npz, dmp_trans)
    save_theta(rot_theta_npz, dmp_rot)

    metadata = {
        "skill": skill,
        "bar_prefix": bar_prefix,
        "candidate_id": cid,

        "nominal_dt_s": float(dt),
        "dmp_dt_s": float(dmp_dt_s),

        "timebase": {
            "source_column": DELTA_CAM_NS_COL,
            "interpretation": (
                "delta_cam_ns contains frame-to-frame time deltas. "
                "The cumulative sum is used as absolute DMP fit time axis."
            ),
            "fit_uses_real_time_axis": True,
            "rollout_uses_equivalent_constant_dt": True,
            "input_duration_s": float(t_input_s[-1]),
            "rollout_duration_s": float(t_rollout_s[-1]),
        },

        "n_samples_original": int(n_samples),
        "n_samples_rollout": int(min_len),
        "duration_s": float(t_input_s[-1]),

        "dmp_params": params,

        "columns_original": {
            "time_delta": DELTA_CAM_NS_COL,
            "translation_position": translation_col,
            "translation_velocity": translation_vel_col,
            "translation_acceleration": translation_acc_col,
            "rotation_position": rotation_col,
            "rotation_velocity": rotation_vel_col,
            "rotation_acceleration": rotation_acc_col,
        },

        "derivatives": {
            "source": "read_from_csv",
            "recomputed_for_dmp": False,
            "note": (
                "Velocity and acceleration columns are used as stored in the input CSV. "
                "They are assumed to have been computed with the delta_cam_ns time basis."
            ),
        },

        "unit_conversion_before_fit": {
            "translation": "mm -> m",
            "translation_velocity": "mm/s -> m/s",
            "translation_acceleration": "mm/s^2 -> m/s^2",
            "rotation": "deg -> rad",
            "rotation_velocity": "deg/s -> rad/s",
            "rotation_acceleration": "deg/s^2 -> rad/s^2",
        },

        "simulation_coordinate_transform": {
            "applied": bool(SIM_COORDINATE_TRANSFORM),
            "translation_sign": float(SIM_TRANSLATION_SIGN),
            "rotation_sign": float(SIM_ROTATION_SIGN),
            "note": (
                "Vorzeichenumkehr wurde nach Offset- und Einheitentransformation, "
                "aber vor dem DMP-Fit angewendet."
            ),
        },

        "rotation_offset": {
            "applied": bool(rotation_offset_applied),
            "applied_for_skills": sorted(list(ROTATION_OFFSET_SKILLS)),
            "reference_front_pin_deg": float(ROTATION_FRONT_PIN_DEG),
            "raw_first_rotation_deg": float(rot_deg_raw[0]),
            "offset_deg": float(rotation_offset_deg),
            "first_rotation_after_offset_deg": float(rot_deg[0]),
            "note": "Offset wurde vor der Umrechnung nach rad und vor dem DMP-Fit abgezogen.",
        },

        "metrics": {
            "score_mean_nrmse": score_mean_nrmse,
            "translation": {
                **trans_metrics,
                "nrmse": float(nrmse_translation),
            },
            "rotation": {
                **rot_metrics,
                "nrmse": float(nrmse_rotation),
            },
        },

        "endpoint_check": {
            "translation": {
                "input_y0_m": float(y_trans[0]),
                "input_g_m": float(y_trans[-1]),
                "dmp_y0_m": dmp_scalar(dmp_trans, "y0"),
                "dmp_g_m": dmp_scalar(dmp_trans, "g"),
                "rollout_start_m": float(y_trans_rollout[0]),
                "rollout_end_m": float(y_trans_rollout[-1]),
            },
            "rotation": {
                "input_y0_rad": float(y_rot[0]),
                "input_g_rad": float(y_rot[-1]),
                "dmp_y0_rad": dmp_scalar(dmp_rot, "y0"),
                "dmp_g_rad": dmp_scalar(dmp_rot, "g"),
                "rollout_start_rad": float(y_rot_rollout[0]),
                "rollout_end_rad": float(y_rot_rollout[-1]),
            },
        },
    }

    write_yaml(metadata_yaml, metadata)

    if make_plot:
        plt.figure(figsize=(10, 7))

        plt.subplot(2, 1, 1)
        plt.plot(t_input_s, y_trans, label="Translation Eingang, reale Zeitbasis")
        plt.plot(t_rollout_s, y_trans_rollout, "--", label="Translation DMP-Rollout")
        plt.xlabel("Zeit [s]")
        plt.ylabel("Translation [m]")
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 1, 2)
        plt.plot(t_input_s, y_rot, label="Rotation Eingang, reale Zeitbasis")
        plt.plot(t_rollout_s, y_rot_rollout, "--", label="Rotation DMP-Rollout")
        plt.xlabel("Zeit [s]")
        plt.ylabel("Rotation [rad]")
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.savefig(plot_png, dpi=200)
        plt.close()

    print("DMP-Fit erfolgreich abgeschlossen.")
    print("Skill:", skill)
    print("Bar:", bar_prefix)
    print("CSV:", rollout_csv)
    print("YAML:", metadata_yaml)

    return metadata


if __name__ == "__main__":
    fit_single_dmp()




# from pathlib import Path
# from typing import Any, Dict, Optional
#
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import torch
# import yaml
#
# from src.external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP
#
#
# # ============================================================
# # Manuell anpassen
# # ============================================================
#
# INPUT_CSV = r"D:\__FINAL_dataset_foosball-skill-sequencing_V1\3_derived-from-recording\2_demo_trimmed\session_2026-02-12_trimming_v-03\skill_004\2026-02-12_17-20-20_trimmed.csv"
# OUTPUT_DIR = r"D:\_FINAL_Ausarbeitung_Graphiken\dmp_jet_25_fitted_TEST4SIM_v2"
#
# # DT = 1.0 / 250.0
# NOMINAL_DT = 1.0 / 250.0
#
# USE_DELTA_CAM_TIME = True
# DELTA_CAM_NS_COL = "delta_cam_ns"
#
#
# NUM_RBFS = 25
# KERNEL = "gaussian"
# GAIN_SCALE = 5.0
# TAU_SCALE = 1.0
# WEIGHT_SCALE = 1.0
#
# MAKE_PLOT = True
#
# # skill_009 nutzt bar_5_b, alle anderen hier betrachteten Skills bar_3_b.
# BAR_PREFIX_BY_SKILL = {
#     "skill_009": "bar_5_b",
# }
#
# DEFAULT_BAR_PREFIX = "bar_3_b"
#
# # Konstanter Marker-Offset für Rotation.
# ROTATION_OFFSET_SKILLS = {"skill_004", "skill_007"}
# ROTATION_FRONT_PIN_DEG = 44.0
#
# # ============================================================
# # Koordinatensystem-Anpassung für Simulation
# # ============================================================
#
# # Falls Messsystem und Simulation entgegengesetzte Achsrichtungen verwenden:
# SIM_COORDINATE_TRANSFORM = True
#
# # Bei Achsenumkehr: -1.0
# # Falls ein Freiheitsgrad doch gleich orientiert ist: +1.0 setzen.
# SIM_TRANSLATION_SIGN = -1.0
# SIM_ROTATION_SIGN = -1.0
#
#
#
#
#
# def make_time_axis_from_delta_cam_ns(
#     df: pd.DataFrame,
#     col: str = DELTA_CAM_NS_COL,
# ) -> tuple[np.ndarray, float, Dict[str, Any]]:
#     """
#     Erstellt eine reale Zeitachse aus delta_cam_ns.
#
#     Annahme:
#     delta_cam_ns[i] beschreibt den zeitlichen Abstand von Frame i
#     zu Frame i-1. Deshalb wird delta_s[0] auf 0 gesetzt.
#
#     Rückgabe:
#     - t_s: reale kumulative Zeitachse in Sekunden, Start bei 0
#     - dt_rollout_s: äquivalente konstante Schrittweite für den DMP-Rollout
#     - stats: diagnostische Kennwerte
#     """
#     require_columns(df, [col])
#
#     delta_ns = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
#
#     if delta_ns.size < 2:
#         raise ValueError("Für eine DMP-Zeitachse werden mindestens zwei Samples benötigt.")
#
#     delta_s = delta_ns * 1e-9
#
#     # Das erste Sample definiert t = 0.
#     # Der erste Delta-Wert beschreibt, falls vorhanden, keinen Abstand innerhalb der Trajektorie.
#     delta_s[0] = 0.0
#
#     if not np.all(np.isfinite(delta_s[1:])):
#         bad = np.where(~np.isfinite(delta_s[1:]))[0] + 1
#         raise ValueError(f"Nicht-finite Werte in {col} ab Index: {bad[:10].tolist()}")
#
#     if np.any(delta_s[1:] <= 0.0):
#         bad = np.where(delta_s[1:] <= 0.0)[0] + 1
#         raise ValueError(f"Nicht-positive Frame-Deltas in {col} ab Index: {bad[:10].tolist()}")
#
#     t_s = np.cumsum(delta_s)
#     t_s = t_s - t_s[0]
#
#     duration_s = float(t_s[-1])
#
#     if duration_s <= 0.0:
#         raise ValueError("Aus delta_cam_ns ergibt sich keine positive Trajektoriendauer.")
#
#     # Da integrate2(steps) äquidistant integriert, wird eine äquivalente
#     # konstante Schrittweite gewählt, sodass der Rollout dieselbe Gesamtdauer hat.
#     dt_rollout_s = duration_s / float(len(t_s) - 1)
#
#     diffs = np.diff(t_s)
#
#     stats = {
#         "source": col,
#         "n_samples": int(len(t_s)),
#         "duration_s": duration_s,
#         "dt_rollout_s": float(dt_rollout_s),
#         "delta_min_s": float(np.min(diffs)),
#         "delta_max_s": float(np.max(diffs)),
#         "delta_mean_s": float(np.mean(diffs)),
#         "delta_median_s": float(np.median(diffs)),
#         "delta_std_s": float(np.std(diffs)),
#         "fps_equivalent_mean": float(1.0 / np.mean(diffs)),
#         "fps_equivalent_median": float(1.0 / np.median(diffs)),
#     }
#
#     return t_s.astype(np.float64), float(dt_rollout_s), stats
#
#
# # def recompute_derivatives_from_time(
# #     y: np.ndarray,
# #     t_s: np.ndarray,
# # ) -> tuple[np.ndarray, np.ndarray]:
# #     """
# #     Berechnet Geschwindigkeit und Beschleunigung konsistent zur realen Zeitachse.
# #     """
# #     y = np.asarray(y, dtype=np.float64)
# #     t_s = np.asarray(t_s, dtype=np.float64)
# #
# #     if len(y) != len(t_s):
# #         raise ValueError("y und t_s haben unterschiedliche Längen.")
# #
# #     if len(y) < 3:
# #         raise ValueError("Für numerische Ableitungen werden mindestens drei Samples benötigt.")
# #
# #     dy = np.gradient(y, t_s, edge_order=2)
# #     ddy = np.gradient(dy, t_s, edge_order=2)
# #
# #     return dy.astype(np.float64), ddy.astype(np.float64)
#
#
#
#
# # ============================================================
# # Hilfsfunktionen
# # ============================================================
#
# def infer_skill_name(input_csv: Path) -> str:
#     for part in input_csv.parts:
#         if part.startswith("skill_"):
#             return part
#     raise ValueError(f"Kein skill_*-Ordner im Pfad gefunden: {input_csv}")
#
#
# def bar_prefix_for_skill(skill: str) -> str:
#     return BAR_PREFIX_BY_SKILL.get(skill, DEFAULT_BAR_PREFIX)
#
#
# def yaml_safe(x: Any) -> Any:
#     if isinstance(x, dict):
#         return {str(k): yaml_safe(v) for k, v in x.items()}
#     if isinstance(x, (list, tuple)):
#         return [yaml_safe(v) for v in x]
#     if isinstance(x, np.ndarray):
#         return yaml_safe(x.tolist())
#     if torch.is_tensor(x):
#         return yaml_safe(x.detach().cpu().numpy())
#     if isinstance(x, np.integer):
#         return int(x)
#     if isinstance(x, np.floating):
#         return float(x)
#     if isinstance(x, np.bool_):
#         return bool(x)
#     return x
#
#
# def write_yaml(path: Path, data: Dict[str, Any]) -> None:
#     with path.open("w", encoding="utf-8") as f:
#         yaml.safe_dump(
#             yaml_safe(data),
#             f,
#             sort_keys=False,
#             allow_unicode=True,
#         )
#
#
# def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
#     missing = [c for c in columns if c not in df.columns]
#     if missing:
#         raise ValueError(f"Fehlende Spalten: {missing}")
#
# #
# # def dmp_params(dt: float) -> Dict[str, Any]:
# #     return {
# #         "dt": float(dt),
# #         "rbfs": {
# #             "numRBFs": int(NUM_RBFS),
# #             "kernel": KERNEL,
# #         },
# #         "gains": {
# #             "scale": float(GAIN_SCALE),
# #             "fixed": True,
# #         },
# #         "tau": {
# #             "scale": float(WEIGHT_SCALE),  # wird unten korrigiert
# #             "fixed": True,
# #         },
# #         "weight_scale": float(WEIGHT_SCALE),
# #     }
#
#
# def make_dmp_params(
#     dt: float,
#     num_rbfs: int,
#     kernel: str,
#     gain_scale: float,
#     tau_scale: float,
#     weight_scale: float,
# ) -> Dict[str, Any]:
#     return {
#         "dt": float(dt),
#         "rbfs": {
#             "numRBFs": int(num_rbfs),
#             "kernel": str(kernel),
#         },
#         "gains": {
#             "scale": float(gain_scale),
#             "fixed": True,
#         },
#         "tau": {
#             "scale": float(tau_scale),
#             "fixed": True,
#         },
#         "weight_scale": float(weight_scale),
#     }
#
#
# def candidate_id(
#     num_rbfs: int,
#     kernel: str,
#     gain_scale: float,
#     tau_scale: float,
#     weight_scale: float,
# ) -> str:
#     def fmt(x: Any) -> str:
#         return str(x).replace(".", "p").replace("-", "m")
#
#     return (
#         f"rbf{fmt(num_rbfs)}_"
#         f"gain{fmt(gain_scale)}_"
#         f"tau{fmt(tau_scale)}_"
#         f"ws{fmt(weight_scale)}_"
#         f"{kernel}"
#     )
#
#
# def dmp_array(dmp: DiscreteDMP, *names: str) -> np.ndarray:
#     for name in names:
#         if hasattr(dmp, name):
#             x = getattr(dmp, name)
#             if torch.is_tensor(x):
#                 return x.detach().cpu().numpy().astype(np.float64)
#             return np.asarray(x, dtype=np.float64)
#     return np.asarray([], dtype=np.float64)
#
#
# def dmp_scalar(dmp: DiscreteDMP, *names: str) -> float:
#     arr = dmp_array(dmp, *names).reshape(-1)
#     if arr.size == 0:
#         return float("nan")
#     return float(arr[0])
#
#
# def compute_metrics(y_demo: np.ndarray, y_rollout: np.ndarray) -> Dict[str, float]:
#     err = y_demo - y_rollout
#
#     rmse = float(np.sqrt(np.mean(err ** 2)))
#     mae = float(np.mean(np.abs(err)))
#
#     return {
#         "rmse": rmse,
#         "mae": mae,
#     }
#
# #
# # def fit_1d_dmp(
# #     y_demo: np.ndarray,
# #     dy_demo: np.ndarray,
# #     ddy_demo: np.ndarray,
# #     dt: float,
# #     params: Dict[str, Any],
# # ) -> tuple[DiscreteDMP, np.ndarray, np.ndarray]:
# #     steps = len(y_demo) - 1
# #
# #     dmp = DiscreteDMP(
# #         params,
# #         actions_num=1,
# #         num_seqs=1,
# #     )
# #
# #     dmp.fit_to_trajectory(
# #         torch.from_numpy(y_demo.astype(np.float32))[:, None],
# #         torch.from_numpy(dy_demo.astype(np.float32))[:, None],
# #         torch.from_numpy(ddy_demo.astype(np.float32))[:, None],
# #         dt=dt,
# #     )
# #
# #     y_rollout, dy_rollout = dmp.integrate2(steps)
# #
# #     y_rollout = y_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
# #     dy_rollout = dy_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
# #
# #     return dmp, y_rollout, dy_rollout
#
# #
# # ##### NEU
# # def fit_1d_dmp(
# #     y_demo: np.ndarray,
# #     dy_demo: np.ndarray,
# #     ddy_demo: np.ndarray,
# #     dt: np.ndarray[],
# #     params: Dict[str, Any],
# # ) -> tuple[DiscreteDMP, np.ndarray, np.ndarray]:
# #     steps = len(y_demo) - 1
# #
# #     dmp = DiscreteDMP(
# #         params,
# #         actions_num=1,
# #         num_seqs=1,
# #     )
# #
# #     q = torch.from_numpy(y_demo.astype(np.float32))[:, None]
# #     qd = torch.from_numpy(dy_demo.astype(np.float32))[:, None]
# #     qdd = torch.from_numpy(ddy_demo.astype(np.float32))[:, None]
# #
# #     # Wichtig: explizite Zeitachse statt nur dt
# #     t_tensor = torch.arange(
# #         0,
# #         len(y_demo),
# #         dtype=torch.float32,
# #     )[:, None] * float(dt)
# #
# #     dmp.fit_to_trajectory(
# #         q,
# #         qd,
# #         qdd,
# #         t=t_tensor,
# #     )
# #
# #     print("[CHECK FIT] n_samples:", len(y_demo))
# #     print("[CHECK FIT] steps:", steps)
# #     print("[CHECK FIT] t_start:", float(t_tensor[0].item()))
# #     print("[CHECK FIT] t_end:", float(t_tensor[-1].item()))
# #     print("[CHECK FIT] dmp_tau:", float(dmp.tau.detach().cpu().reshape(-1)[0].item()))
# #
# #     y_rollout, dy_rollout = dmp.integrate2(steps)
# #
# #     y_rollout = y_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
# #     dy_rollout = dy_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
# #
# #     return dmp, y_rollout, dy_rollout
#
# def fit_1d_dmp(
#     y_demo: np.ndarray,
#     dy_demo: np.ndarray,
#     ddy_demo: np.ndarray,
#     t_s: np.ndarray,
#     params: Dict[str, Any],
# ) -> tuple[DiscreteDMP, np.ndarray, np.ndarray, np.ndarray]:
#     steps = len(y_demo) - 1
#
#     if len(t_s) != len(y_demo):
#         raise ValueError("t_s und y_demo haben unterschiedliche Längen.")
#
#     if not np.all(np.diff(t_s) > 0.0):
#         raise ValueError("t_s muss streng monoton steigen.")
#
#     dmp = DiscreteDMP(
#         params,
#         actions_num=1,
#         num_seqs=1,
#     )
#
#     q = torch.from_numpy(y_demo.astype(np.float32))[:, None]
#     qd = torch.from_numpy(dy_demo.astype(np.float32))[:, None]
#     qdd = torch.from_numpy(ddy_demo.astype(np.float32))[:, None]
#
#     # Reale Zeitachse aus delta_cam_ns
#     t_tensor = torch.from_numpy(t_s.astype(np.float32))[:, None]
#
#     dmp.fit_to_trajectory(
#         q,
#         qd,
#         qdd,
#         t=t_tensor,
#     )
#
#     print("[CHECK FIT] n_samples:", len(y_demo))
#     print("[CHECK FIT] steps:", steps)
#     print("[CHECK FIT] t_start:", float(t_tensor[0].item()))
#     print("[CHECK FIT] t_end:", float(t_tensor[-1].item()))
#     print("[CHECK FIT] delta_min:", float(np.min(np.diff(t_s))))
#     print("[CHECK FIT] delta_max:", float(np.max(np.diff(t_s))))
#     print("[CHECK FIT] delta_mean:", float(np.mean(np.diff(t_s))))
#     print("[CHECK FIT] dmp_tau:", float(dmp.tau.detach().cpu().reshape(-1)[0].item()))
#
#     y_rollout, dy_rollout = dmp.integrate2(steps)
#
#     y_rollout = y_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
#     dy_rollout = dy_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
#
#     # integrate2 erzeugt weiterhin einen äquidistanten Rollout.
#     # Die Schrittweite stammt aus params["dt"].
#     dt_rollout_s = float(params["dt"])
#     t_rollout_s = np.arange(len(y_rollout), dtype=np.float64) * dt_rollout_s
#
#     return dmp, t_rollout_s, y_rollout, dy_rollout
#
# def save_theta(path: Path, dmp: DiscreteDMP) -> None:
#     np.savez(
#         path,
#         omega=dmp_array(dmp, "w_forcing"),
#         y0=dmp_array(dmp, "y0"),
#         g=dmp_array(dmp, "g"),
#         dy0=dmp_array(dmp, "dy0"),
#         tau=dmp_array(dmp, "tau", "_tau"),
#         alpha_z=dmp_array(dmp, "alpha_z", "_alpha_z"),
#         beta=dmp_array(dmp, "beta", "_beta"),
#         alpha_x=dmp_array(dmp, "alpha_x", "_alpha_x"),
#         centers=dmp_array(dmp, "c"),
#         widths=dmp_array(dmp, "h"),
#     )
#
#
# # ============================================================
# # Hauptfunktion
# # ============================================================
#
# def fit_single_dmp(
#     input_csv: str | Path = INPUT_CSV,
#     output_dir: str | Path = OUTPUT_DIR,
#     skill: Optional[str] = None,
#     dt: float = DT,
#     num_rbfs: int = NUM_RBFS,
#     kernel: str = KERNEL,
#     gain_scale: float = GAIN_SCALE,
#     tau_scale: float = TAU_SCALE,
#     weight_scale: float = WEIGHT_SCALE,
#     make_plot: bool = MAKE_PLOT,
# ) -> Dict[str, Any]:
#     input_csv = Path(input_csv)
#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#
#     if skill is None:
#         skill = infer_skill_name(input_csv)
#
#     bar_prefix = bar_prefix_for_skill(skill)
#
#     translation_col = f"{bar_prefix}_y_trans_mm_filtered"
#     translation_vel_col = f"{bar_prefix}_y_trans_mm_vel"
#     translation_acc_col = f"{bar_prefix}_y_trans_mm_acc"
#
#     rotation_col = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
#     rotation_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
#     rotation_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"
#
#     df = pd.read_csv(input_csv, sep=",", decimal=".")
#
#     require_columns(
#         df,
#         [
#             translation_col,
#             translation_vel_col,
#             translation_acc_col,
#             rotation_col,
#             rotation_vel_col,
#             rotation_acc_col,
#         ],
#     )
#
#     # ========================================================
#     # Rohwerte aus CSV lesen
#     # ========================================================
#
#     trans_mm = df[translation_col].to_numpy(dtype=np.float32)
#     trans_vel_mm_s = df[translation_vel_col].to_numpy(dtype=np.float32)
#     trans_acc_mm_s2 = df[translation_acc_col].to_numpy(dtype=np.float32)
#
#     rot_deg_raw = df[rotation_col].to_numpy(dtype=np.float32)
#     rot_vel_deg_s = df[rotation_vel_col].to_numpy(dtype=np.float32)
#     rot_acc_deg_s2 = df[rotation_acc_col].to_numpy(dtype=np.float32)
#
#     if len(trans_mm) != len(rot_deg_raw):
#         raise ValueError("Translation und Rotation haben unterschiedliche Längen.")
#
#     n_samples = len(trans_mm)
#     t = np.arange(n_samples, dtype=np.float64) * float(dt)
#
#     # ========================================================
#     # Optionaler Rotationsoffset VOR dem Fit
#     # ========================================================
#
#     rotation_offset_applied = skill in ROTATION_OFFSET_SKILLS
#
#     if rotation_offset_applied:
#         rotation_offset_deg = abs(float(rot_deg_raw[0]) - float(ROTATION_FRONT_PIN_DEG))
#         rot_deg = rot_deg_raw - rotation_offset_deg
#     else:
#         rotation_offset_deg = 0.0
#         rot_deg = rot_deg_raw.copy()
#
#     # ========================================================
#     # Einheitentransformation VOR dem Fit
#     # ========================================================
#
#     y_trans = trans_mm.astype(np.float64) / 1000.0
#     dy_trans = trans_vel_mm_s.astype(np.float64) / 1000.0
#     ddy_trans = trans_acc_mm_s2.astype(np.float64) / 1000.0
#
#     y_rot = np.deg2rad(rot_deg.astype(np.float64))
#     dy_rot = np.deg2rad(rot_vel_deg_s.astype(np.float64))
#     ddy_rot = np.deg2rad(rot_acc_deg_s2.astype(np.float64))
#
#     # ========================================================
#     # Koordinatensystem-Anpassung VOR dem Fit
#     # ========================================================
#
#     if SIM_COORDINATE_TRANSFORM:
#         y_trans = SIM_TRANSLATION_SIGN * y_trans
#         dy_trans = SIM_TRANSLATION_SIGN * dy_trans
#         ddy_trans = SIM_TRANSLATION_SIGN * ddy_trans
#
#         y_rot = SIM_ROTATION_SIGN * (y_rot - 2 * np.pi)  # y_rot = SIM_ROTATION_SIGN * y_rot
#         dy_rot = SIM_ROTATION_SIGN * dy_rot
#         ddy_rot = SIM_ROTATION_SIGN * ddy_rot
#
#
#     params = make_dmp_params(
#         dt=dt,
#         num_rbfs=num_rbfs,
#         kernel=kernel,
#         gain_scale=gain_scale,
#         tau_scale=tau_scale,
#         weight_scale=weight_scale,
#     )
#
#     cid = candidate_id(
#         num_rbfs=num_rbfs,
#         kernel=kernel,
#         gain_scale=gain_scale,
#         tau_scale=tau_scale,
#         weight_scale=weight_scale,
#     )
#
#     # ========================================================
#     # DMP-Fits
#     # ========================================================
#
#     dmp_trans, y_trans_rollout, dy_trans_rollout = fit_1d_dmp(
#         y_demo=y_trans,
#         dy_demo=dy_trans,
#         ddy_demo=ddy_trans,
#         dt=dt,
#         params=params,
#     )
#
#     dmp_rot, y_rot_rollout, dy_rot_rollout = fit_1d_dmp(
#         y_demo=y_rot,
#         dy_demo=dy_rot,
#         ddy_demo=ddy_rot,
#         dt=dt,
#         params=params,
#     )
#
#     min_len = min(
#         len(t),
#         len(y_trans),
#         len(y_trans_rollout),
#         len(y_rot),
#         len(y_rot_rollout),
#     )
#
#     t = t[:min_len]
#
#     y_trans = y_trans[:min_len]
#     dy_trans = dy_trans[:min_len]
#     ddy_trans = ddy_trans[:min_len]
#     y_trans_rollout = y_trans_rollout[:min_len]
#     dy_trans_rollout = dy_trans_rollout[:min_len]
#
#     y_rot = y_rot[:min_len]
#     dy_rot = dy_rot[:min_len]
#     ddy_rot = ddy_rot[:min_len]
#     y_rot_rollout = y_rot_rollout[:min_len]
#     dy_rot_rollout = dy_rot_rollout[:min_len]
#
#     trans_metrics = compute_metrics(y_trans, y_trans_rollout)
#     rot_metrics = compute_metrics(y_rot, y_rot_rollout)
#
#     # score_mean_nrmse = float(np.mean([trans_metrics["nrmse"], rot_metrics["nrmse"]]))
#
#     # ========================================================
#     # Speichern
#     # ========================================================
#
#     rollout_csv = output_dir / "dmp_rollout.csv"
#     plot_png = output_dir / "dmp_rollout.png"
#
#     # trans_model_pth = output_dir / "dmp_translation_model.pth"
#     # rot_model_pth = output_dir / "dmp_rotation_model.pth"
#
#     trans_theta_npz = output_dir / "theta_translation_dmp.npz"
#     rot_theta_npz = output_dir / "theta_rotation_dmp.npz"
#
#     metadata_yaml = output_dir / "metadata.yaml"
#
#     df_out = pd.DataFrame({
#         "t_s": t,
#
#         "input_translation_m": y_trans,
#         "input_translation_velocity_m_s": dy_trans,
#         "input_translation_acceleration_m_s2": ddy_trans,
#         "rollout_translation_m": y_trans_rollout,
#         "rollout_translation_velocity_m_s": dy_trans_rollout,
#         "abs_error_translation_m": np.abs(y_trans - y_trans_rollout),
#
#         "input_rotation_rad": y_rot,
#         "input_rotation_velocity_rad_s": dy_rot,
#         "input_rotation_acceleration_rad_s2": ddy_rot,
#         "rollout_rotation_rad": y_rot_rollout,
#         "rollout_rotation_velocity_rad_s": dy_rot_rollout,
#         "abs_error_rotation_rad": np.abs(y_rot - y_rot_rollout),
#     })
#
#     df_out.to_csv(
#         rollout_csv,
#         sep=",",
#         decimal=".",
#         index=False,
#     )
#
#     save_theta(trans_theta_npz, dmp_trans)
#     save_theta(rot_theta_npz, dmp_rot)
#
#     metadata = {
#         # "source_csv": str(input_csv.resolve()),
#         "skill": skill,
#         "bar_prefix": bar_prefix,
#         "candidate_id": cid,
#         "dt_s": float(dt),
#         "n_samples": int(min_len),
#         "duration_s": float(t[-1]),
#         "dmp_params": params,
#
#         "columns_original": {
#             "translation_position": translation_col,
#             "translation_velocity": translation_vel_col,
#             "translation_acceleration": translation_acc_col,
#             "rotation_position": rotation_col,
#             "rotation_velocity": rotation_vel_col,
#             "rotation_acceleration": rotation_acc_col,
#         },
#
#         "unit_conversion_before_fit": {
#             "translation": "mm -> m",
#             "translation_velocity": "mm/s -> m/s",
#             "translation_acceleration": "mm/s^2 -> m/s^2",
#             "rotation": "deg -> rad",
#             "rotation_velocity": "deg/s -> rad/s",
#             "rotation_acceleration": "deg/s^2 -> rad/s^2",
#         },
#
#         "simulation_coordinate_transform": {
#             "applied": bool(SIM_COORDINATE_TRANSFORM),
#             "translation_sign": float(SIM_TRANSLATION_SIGN),
#             "rotation_sign": float(SIM_ROTATION_SIGN),
#             "note": "Vorzeichenumkehr wurde nach Offset- und Einheitentransformation, aber vor dem DMP-Fit angewendet.",
#         },
#
#         "rotation_offset": {
#             "applied": bool(rotation_offset_applied),
#             "applied_for_skills": sorted(list(ROTATION_OFFSET_SKILLS)),
#             "reference_front_pin_deg": float(ROTATION_FRONT_PIN_DEG),
#             "raw_first_rotation_deg": float(rot_deg_raw[0]),
#             "offset_deg": float(rotation_offset_deg),
#             "first_rotation_after_offset_deg": float(rot_deg[0]),
#             "note": "Offset wurde vor der Umrechnung nach rad und vor dem DMP-Fit abgezogen.",
#         },
#
#         "metrics": {
#             # "score_mean_nrmse": score_mean_nrmse,
#             "translation": trans_metrics,
#             "rotation": rot_metrics,
#         },
#
#         "endpoint_check": {
#             "translation": {
#                 "input_y0_m": float(y_trans[0]),
#                 "input_g_m": float(y_trans[-1]),
#                 "dmp_y0_m": dmp_scalar(dmp_trans, "y0"),
#                 "dmp_g_m": dmp_scalar(dmp_trans, "g"),
#                 "rollout_start_m": float(y_trans_rollout[0]),
#                 "rollout_end_m": float(y_trans_rollout[-1]),
#             },
#             "rotation": {
#                 "input_y0_rad": float(y_rot[0]),
#                 "input_g_rad": float(y_rot[-1]),
#                 "dmp_y0_rad": dmp_scalar(dmp_rot, "y0"),
#                 "dmp_g_rad": dmp_scalar(dmp_rot, "g"),
#                 "rollout_start_rad": float(y_rot_rollout[0]),
#                 "rollout_end_rad": float(y_rot_rollout[-1]),
#             },
#         },
#     }
#
#     write_yaml(metadata_yaml, metadata)
#
#     if make_plot:
#         plt.figure(figsize=(10, 7))
#
#         plt.subplot(2, 1, 1)
#         plt.plot(t, y_trans, label="Translation Eingang")
#         plt.plot(t, y_trans_rollout, "--", label="Translation DMP")
#         plt.ylabel("Translation [m]")
#         plt.grid(True)
#         plt.legend()
#
#         plt.subplot(2, 1, 2)
#         plt.plot(t, y_rot, label="Rotation Eingang")
#         plt.plot(t, y_rot_rollout, "--", label="Rotation DMP")
#         plt.xlabel("Zeit [s]")
#         plt.ylabel("Rotation [rad]")
#         plt.grid(True)
#         plt.legend()
#
#         plt.tight_layout()
#         plt.savefig(plot_png, dpi=200)
#         plt.close()
#
#     print("DMP-Fit erfolgreich abgeschlossen.")
#     print("Skill:", skill)
#     print("Bar:", bar_prefix)
#     print("CSV:", rollout_csv)
#     print("YAML:", metadata_yaml)
#
#     return metadata
#
#
# if __name__ == "__main__":
#     fit_single_dmp()