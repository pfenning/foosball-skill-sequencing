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

INPUT_CSV = r"D:\__FINAL_dataset_foosball-skill-sequencing_V1\3_derived-from-recording\2_demo_trimmed\trimming_v-03\skill_004\2026-02-12_17-20-20_trimmed.csv"
OUTPUT_DIR = r"D:\_FINAL_Ausarbeitung_Graphiken\dmp_jet_25_SIM_TEST"

DT = 1.0 / 250.0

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

# Falls Messsystem und Simulation entgegengesetzte Achsrichtungen verwenden:
SIM_COORDINATE_TRANSFORM = True

# Bei Achsenumkehr: -1.0
# Falls ein Freiheitsgrad doch gleich orientiert ist: +1.0 setzen.
SIM_TRANSLATION_SIGN = -1.0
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

#
# def dmp_params(dt: float) -> Dict[str, Any]:
#     return {
#         "dt": float(dt),
#         "rbfs": {
#             "numRBFs": int(NUM_RBFS),
#             "kernel": KERNEL,
#         },
#         "gains": {
#             "scale": float(GAIN_SCALE),
#             "fixed": True,
#         },
#         "tau": {
#             "scale": float(WEIGHT_SCALE),  # wird unten korrigiert
#             "fixed": True,
#         },
#         "weight_scale": float(WEIGHT_SCALE),
#     }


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


def fit_1d_dmp(
    y_demo: np.ndarray,
    dy_demo: np.ndarray,
    ddy_demo: np.ndarray,
    dt: float,
    params: Dict[str, Any],
) -> tuple[DiscreteDMP, np.ndarray, np.ndarray]:
    steps = len(y_demo) - 1

    dmp = DiscreteDMP(
        params,
        actions_num=1,
        num_seqs=1,
    )

    dmp.fit_to_trajectory(
        torch.from_numpy(y_demo.astype(np.float32))[:, None],
        torch.from_numpy(dy_demo.astype(np.float32))[:, None],
        torch.from_numpy(ddy_demo.astype(np.float32))[:, None],
        dt=dt,
    )

    y_rollout, dy_rollout = dmp.integrate2(steps)

    y_rollout = y_rollout.detach().cpu().numpy().squeeze().astype(np.float64)
    dy_rollout = dy_rollout.detach().cpu().numpy().squeeze().astype(np.float64)

    return dmp, y_rollout, dy_rollout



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
            translation_col,
            translation_vel_col,
            translation_acc_col,
            rotation_col,
            rotation_vel_col,
            rotation_acc_col,
        ],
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

    n_samples = len(trans_mm)
    t = np.arange(n_samples, dtype=np.float64) * float(dt)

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

        y_rot = SIM_ROTATION_SIGN * (y_rot - 2 * np.pi)  # y_rot = SIM_ROTATION_SIGN * y_rot
        dy_rot = SIM_ROTATION_SIGN * dy_rot
        ddy_rot = SIM_ROTATION_SIGN * ddy_rot


    params = make_dmp_params(
        dt=dt,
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
    # DMP-Fits
    # ========================================================

    dmp_trans, y_trans_rollout, dy_trans_rollout = fit_1d_dmp(
        y_demo=y_trans,
        dy_demo=dy_trans,
        ddy_demo=ddy_trans,
        dt=dt,
        params=params,
    )

    dmp_rot, y_rot_rollout, dy_rot_rollout = fit_1d_dmp(
        y_demo=y_rot,
        dy_demo=dy_rot,
        ddy_demo=ddy_rot,
        dt=dt,
        params=params,
    )

    min_len = min(
        len(t),
        len(y_trans),
        len(y_trans_rollout),
        len(y_rot),
        len(y_rot_rollout),
    )

    t = t[:min_len]

    y_trans = y_trans[:min_len]
    dy_trans = dy_trans[:min_len]
    ddy_trans = ddy_trans[:min_len]
    y_trans_rollout = y_trans_rollout[:min_len]
    dy_trans_rollout = dy_trans_rollout[:min_len]

    y_rot = y_rot[:min_len]
    dy_rot = dy_rot[:min_len]
    ddy_rot = ddy_rot[:min_len]
    y_rot_rollout = y_rot_rollout[:min_len]
    dy_rot_rollout = dy_rot_rollout[:min_len]

    trans_metrics = compute_metrics(y_trans, y_trans_rollout)
    rot_metrics = compute_metrics(y_rot, y_rot_rollout)

    # score_mean_nrmse = float(np.mean([trans_metrics["nrmse"], rot_metrics["nrmse"]]))

    # ========================================================
    # Speichern
    # ========================================================

    rollout_csv = output_dir / "dmp_rollout.csv"
    plot_png = output_dir / "dmp_rollout.png"

    # trans_model_pth = output_dir / "dmp_translation_model.pth"
    # rot_model_pth = output_dir / "dmp_rotation_model.pth"

    trans_theta_npz = output_dir / "theta_translation_dmp.npz"
    rot_theta_npz = output_dir / "theta_rotation_dmp.npz"

    metadata_yaml = output_dir / "metadata.yaml"

    df_out = pd.DataFrame({
        "t_s": t,

        "input_translation_m": y_trans,
        "input_translation_velocity_m_s": dy_trans,
        "input_translation_acceleration_m_s2": ddy_trans,
        "rollout_translation_m": y_trans_rollout,
        "rollout_translation_velocity_m_s": dy_trans_rollout,
        "abs_error_translation_m": np.abs(y_trans - y_trans_rollout),

        "input_rotation_rad": y_rot,
        "input_rotation_velocity_rad_s": dy_rot,
        "input_rotation_acceleration_rad_s2": ddy_rot,
        "rollout_rotation_rad": y_rot_rollout,
        "rollout_rotation_velocity_rad_s": dy_rot_rollout,
        "abs_error_rotation_rad": np.abs(y_rot - y_rot_rollout),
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
        # "source_csv": str(input_csv.resolve()),
        "skill": skill,
        "bar_prefix": bar_prefix,
        "candidate_id": cid,
        "dt_s": float(dt),
        "n_samples": int(min_len),
        "duration_s": float(t[-1]),
        "dmp_params": params,

        "columns_original": {
            "translation_position": translation_col,
            "translation_velocity": translation_vel_col,
            "translation_acceleration": translation_acc_col,
            "rotation_position": rotation_col,
            "rotation_velocity": rotation_vel_col,
            "rotation_acceleration": rotation_acc_col,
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
            "note": "Vorzeichenumkehr wurde nach Offset- und Einheitentransformation, aber vor dem DMP-Fit angewendet.",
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
            # "score_mean_nrmse": score_mean_nrmse,
            "translation": trans_metrics,
            "rotation": rot_metrics,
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
        plt.plot(t, y_trans, label="Translation Eingang")
        plt.plot(t, y_trans_rollout, "--", label="Translation DMP")
        plt.ylabel("Translation [m]")
        plt.grid(True)
        plt.legend()

        plt.subplot(2, 1, 2)
        plt.plot(t, y_rot, label="Rotation Eingang")
        plt.plot(t, y_rot_rollout, "--", label="Rotation DMP")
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





# # """
# # fit_dmp_single.py
# # -----------------
# # Fits a Discrete DMP to a single trajectory (translation + rotation).
# # The rollout follows the exact time-axis of the demonstration
# # (non-uniform dt from delta_cam_ns).
# #
# # NaN values are propagated instead of raising exceptions — invalid fits
# # are ranked last and flagged in the output.
# # """
# #
# # import os
# # import itertools
# # from datetime import datetime
# # from typing import Optional
# #
# # import numpy as np
# # import pandas as pd
# # import torch
# # import matplotlib.pyplot as plt
# # import yaml
# #
# # from src.external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP
# #
# #
# # # ---------------------------------------------------------------------------
# # # Unit-conversion constants  (CSV units → SI)
# # # ---------------------------------------------------------------------------
# # MM_TO_M    = 1e-3
# # DEG_TO_RAD = np.pi / 180.0
# #
# #
# # # ---------------------------------------------------------------------------
# # # Grid of hyper-parameters to sweep
# # # ---------------------------------------------------------------------------
# # SWEEP_GRID = {
# #     "n_rbf":      [50, 100, 200, 400],
# #     "gain_scale": [1.0, 5.0, 25.0],
# #     "tau_scale":  [0.5, 1.0, 2.0],
# # }
# #
# #
# # # ---------------------------------------------------------------------------
# # # Helpers
# # # ---------------------------------------------------------------------------
# # def _build_params(dt: float, n_rbf: int, gain_scale: float, tau_scale: float) -> dict:
# #     return {
# #         "dt": dt,
# #         "rbfs":  {"numRBFs": n_rbf, "kernel": "gaussian"},
# #         "gains": {"scale": gain_scale, "fixed": True},
# #         "tau":   {"scale": tau_scale,  "fixed": True},
# #         "weight_scale": 1.0,
# #     }
# #
# #
# # def _to_np(x) -> np.ndarray:
# #     if isinstance(x, torch.Tensor):
# #         return x.detach().cpu().numpy()
# #     return np.asarray(x)
# #
# #
# # def _scalar(x) -> float:
# #     a = _to_np(x)
# #     return float(a.flat[0]) if a.size == 1 else float(np.mean(a))
# #
# #
# # def _to_py_list(val) -> Optional[list]:
# #     if val is None:
# #         return None
# #     if isinstance(val, (list, tuple)):
# #         return [float(v) for v in val]
# #     return [float(v) for v in np.asarray(val).flatten()]
# #
# #
# # def _extract_dmp_internals(dmp: DiscreteDMP) -> dict:
# #     internals = {}
# #
# #     for attr in ("tau", "_tau", "tau_"):
# #         if hasattr(dmp, attr):
# #             internals["tau"] = _scalar(getattr(dmp, attr))
# #             break
# #
# #     for attr in ("alpha_y", "alpha", "alphaY"):
# #         if hasattr(dmp, attr):
# #             internals["alpha_y"] = _to_np(getattr(dmp, attr)).tolist()
# #             break
# #
# #     for attr in ("beta_y", "beta", "betaY"):
# #         if hasattr(dmp, attr):
# #             internals["beta_y"] = _to_np(getattr(dmp, attr)).tolist()
# #             break
# #
# #     for attr in ("alpha_x", "alpha_z", "alphaX", "cs_alpha"):
# #         if hasattr(dmp, attr):
# #             internals["alpha_x"] = _scalar(getattr(dmp, attr))
# #             break
# #
# #     for attr in ("c", "centers", "centres", "rbf_c"):
# #         if hasattr(dmp, attr):
# #             internals["centers"] = _to_np(getattr(dmp, attr)).flatten().tolist()
# #             break
# #
# #     for attr in ("h", "widths", "sigma", "rbf_h"):
# #         if hasattr(dmp, attr):
# #             internals["widths"] = _to_np(getattr(dmp, attr)).flatten().tolist()
# #             break
# #
# #     return internals
# #
# #
# # # ---------------------------------------------------------------------------
# # # Step-by-step rollout on the REAL time-axis of the demonstration
# # # ---------------------------------------------------------------------------
# # def _rollout_on_real_time(dmp: DiscreteDMP, dt_series: np.ndarray) -> np.ndarray:
# #     """
# #     Re-integrate the DMP step by step using the variable dt values
# #     recorded in delta_cam_ns.
# #
# #     Returns
# #     -------
# #     y_roll : [T, n_dof]  —  NaN-filled if an error occurs mid-rollout
# #     """
# #     T      = len(dt_series)
# #     n_dof  = 2
# #     y_roll = np.full((T, n_dof), np.nan, dtype=np.float64)
# #
# #     try:
# #         dmp.reset()
# #     except Exception:
# #         pass   # not all implementations expose reset(); silently ignore
# #
# #     for k in range(T):
# #         dt_k = float(dt_series[k])
# #         try:
# #             y_k, _ = dmp.step(dt=dt_k)
# #         except TypeError:
# #             try:
# #                 y_k, _ = dmp.step()
# #             except Exception:
# #                 # From this step onward the rollout stays NaN
# #                 break
# #         except Exception:
# #             break
# #
# #         y_arr = _to_np(y_k)
# #         if y_arr.ndim > 1:
# #             y_arr = y_arr[0]
# #
# #         y_roll[k] = y_arr[:n_dof]
# #
# #     return y_roll   # [T, n_dof], may contain trailing NaNs
# #
# #
# # # ---------------------------------------------------------------------------
# # # Core fitting function  —  never raises, always returns a result dict
# # # ---------------------------------------------------------------------------
# # def _fit_one(
# #     q:         torch.Tensor,    # [T, n_dof]  SI
# #     qd:        torch.Tensor,
# #     qdd:       torch.Tensor,
# #     dt_mean:   float,
# #     dt_series: np.ndarray,      # [T]  real per-step dt in seconds
# #     params:    dict,
# # ) -> dict:
# #     """
# #     Fit one DMP configuration and roll it out on the real time-axis.
# #     Returns a result dict. NaN values are used for any quantity that
# #     cannot be computed — no exception is raised.
# #     """
# #     n_rbf      = params["rbfs"]["numRBFs"]
# #     gain_scale = params["gains"]["scale"]
# #     tau_scale  = params["tau"]["scale"]
# #
# #     nan_result = {
# #         "n_rbf":       n_rbf,
# #         "gain_scale":  gain_scale,
# #         "tau_scale":   tau_scale,
# #         "scalar_rmse": float("nan"),
# #         "fit_rmse":    [float("nan"), float("nan")],
# #         "fit_nrmse":   [float("nan"), float("nan")],
# #         "valid":       False,
# #         "type":        "discrete",
# #         "dof_names":   ["translation", "rotation"],
# #         "units":       ["m", "rad"],
# #         "y0":          q[0].numpy().tolist(),
# #         "g":           q[-1].numpy().tolist(),
# #         "tau":         None,
# #         "alpha_y":     None,
# #         "beta_y":      None,
# #         "alpha_x":     None,
# #         "n_basis":     n_rbf,
# #         "centers":     None,
# #         "widths":      None,
# #         "weights":     None,
# #         "rollout_q":   np.full((len(dt_series), 2), np.nan).tolist(),
# #     }
# #
# #     # ---- fit --------------------------------------------------------
# #     try:
# #         dmp = DiscreteDMP(params, actions_num=2, num_seqs=1)
# #         dmp.fit_to_trajectory(q, qd, qdd, dt=dt_mean)
# #     except Exception as exc:
# #         print(f"    [WARN] fit failed (n_rbf={n_rbf}, gain={gain_scale}, tau={tau_scale}): {exc}")
# #         return nan_result
# #
# #     # ---- rollout on real time-axis ----------------------------------
# #     y_roll = _rollout_on_real_time(dmp, dt_series)   # [T, n_dof], may have NaNs
# #     T_full = len(dt_series)
# #
# #     # ---- metrics  (nanmean → robust against partial NaN rollouts) ---
# #     y_demo = q.numpy()[:T_full]                      # [T, n_dof]
# #
# #     with np.errstate(invalid="ignore", divide="ignore"):
# #         err   = y_demo - y_roll
# #         rmse  = np.sqrt(np.nanmean(err ** 2, axis=0))
# #         rng   = np.nanmax(y_demo, axis=0) - np.nanmin(y_demo, axis=0)
# #         rng   = np.where(rng < 1e-12, np.nan, rng)   # avoid /0; yields NaN instead
# #         nrmse = rmse / rng
# #
# #     # ---- weights ----------------------------------------------------
# #     try:
# #         weights_np = _to_np(dmp.w_forcing)
# #         if weights_np.ndim == 3 and weights_np.shape[0] == 1:
# #             weights_np = weights_np.squeeze(0)
# #         elif weights_np.ndim > 2:
# #             weights_np = weights_np.reshape(weights_np.shape[-2], weights_np.shape[-1])
# #         weights_list = weights_np.tolist()
# #     except Exception:
# #         weights_np   = None
# #         weights_list = None
# #
# #     # ---- internals --------------------------------------------------
# #     try:
# #         internals = _extract_dmp_internals(dmp)
# #     except Exception:
# #         internals = {}
# #
# #     return {
# #         "n_rbf":       n_rbf,
# #         "gain_scale":  gain_scale,
# #         "tau_scale":   tau_scale,
# #         "scalar_rmse": float(np.nanmean(rmse)) if np.any(np.isfinite(rmse)) else float("nan"),
# #         "fit_rmse":    [float(v) for v in rmse],
# #         "fit_nrmse":   [float(v) for v in nrmse],
# #         "valid":       bool(np.all(np.isfinite(nrmse))),
# #         "type":        "discrete",
# #         "dof_names":   ["translation", "rotation"],
# #         "units":       ["m", "rad"],
# #         "y0":          [float(v) for v in q[0].numpy()],
# #         "g":           [float(v) for v in q[-1].numpy()],
# #         "tau":         internals.get("tau"),
# #         "alpha_y":     internals.get("alpha_y"),
# #         "beta_y":      internals.get("beta_y"),
# #         "alpha_x":     internals.get("alpha_x"),
# #         "n_basis":     n_rbf,
# #         "centers":     internals.get("centers"),
# #         "widths":      internals.get("widths"),
# #         "weights":     weights_list,
# #         "rollout_q":   y_roll.tolist(),
# #     }
# #
# #
# # # ---------------------------------------------------------------------------
# # # Public API
# # # ---------------------------------------------------------------------------
# # def fit_single_dmp(
# #     csv_path:   str,
# #     output_dir: str,
# #     bar_prefix: str = "bar_3_b",
# #     top_k:      int = 3,
# #     save_all:   bool = False,
# # ) -> tuple[list[dict], str]:
# #     """
# #     Sweep hyper-parameters, rank by mean NRMSE (NaN fits last),
# #     save top-k fits.  Never raises — errors are logged as warnings.
# #
# #     Returns
# #     -------
# #     top_results : list[dict]  length ≤ top_k  (best first)
# #     csv_out     : path to rollout CSV of the best fit
# #     """
# #     os.makedirs(output_dir, exist_ok=True)
# #
# #     # ---------------------------------------------------------------- data
# #     df = pd.read_csv(csv_path, sep=",", decimal=".")
# #
# #     if "delta_cam_ns" not in df.columns:
# #         print(f"  [WARN] 'delta_cam_ns' column missing in {csv_path} — skipping.")
# #         return [], ""
# #
# #     dt_series = df["delta_cam_ns"].to_numpy(dtype=np.float64) * 1e-9
# #     t         = np.cumsum(dt_series)
# #     t        -= t[0]
# #     dt_mean   = float(np.mean(dt_series))
# #
# #     pos_col     = f"{bar_prefix}_y_trans_mm_filtered"
# #     vel_col     = f"{bar_prefix}_y_trans_mm_vel"
# #     acc_col     = f"{bar_prefix}_y_trans_mm_acc"
# #     rot_col     = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
# #     rot_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
# #     rot_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"
# #
# #     for col in (pos_col, vel_col, acc_col, rot_col, rot_vel_col, rot_acc_col):
# #         if col not in df.columns:
# #             print(f"  [WARN] Column '{col}' missing in {csv_path} — skipping.")
# #             return [], ""
# #
# #     y_pos   = df[pos_col].to_numpy(dtype=np.float32)     * MM_TO_M
# #     dy_pos  = df[vel_col].to_numpy(dtype=np.float32)     * MM_TO_M
# #     ddy_pos = df[acc_col].to_numpy(dtype=np.float32)     * MM_TO_M
# #     y_rot   = df[rot_col].to_numpy(dtype=np.float32)     * DEG_TO_RAD
# #     dy_rot  = df[rot_vel_col].to_numpy(dtype=np.float32) * DEG_TO_RAD
# #     ddy_rot = df[rot_acc_col].to_numpy(dtype=np.float32) * DEG_TO_RAD
# #
# #     q   = torch.from_numpy(np.stack([y_pos,   y_rot],   axis=1))
# #     qd  = torch.from_numpy(np.stack([dy_pos,  dy_rot],  axis=1))
# #     qdd = torch.from_numpy(np.stack([ddy_pos, ddy_rot], axis=1))
# #
# #     # ------------------------------------------------------------- sweep
# #     keys   = list(SWEEP_GRID.keys())
# #     combos = list(itertools.product(*SWEEP_GRID.values()))
# #     total  = len(combos)
# #
# #     all_results: list[dict] = []
# #
# #     for idx, combo in enumerate(combos):
# #         hp     = dict(zip(keys, combo))
# #         params = _build_params(dt_mean, hp["n_rbf"], hp["gain_scale"], hp["tau_scale"])
# #         res    = _fit_one(q, qd, qdd, dt_mean, dt_series, params)
# #         all_results.append(res)
# #
# #     # Rank: finite mean-NRMSE ascending, NaN fits at the end
# #     def _rank_key(r: dict) -> tuple:
# #         v = float(np.nanmean(r["fit_nrmse"]))
# #         return (0, v) if np.isfinite(v) else (1, 0.0)
# #
# #     all_results.sort(key=_rank_key)
# #     top_results = all_results[:top_k]
# #
# #     n_valid = sum(1 for r in all_results if r["valid"])
# #     best_nrmse = float(np.nanmean(top_results[0]["fit_nrmse"]))
# #     print(
# #         f"[OK] Sweep done for '{os.path.basename(csv_path)}' "
# #         f"({n_valid}/{total} valid fits) | "
# #         f"best mean-NRMSE={best_nrmse:.4f}"
# #     )
# #
# #     _save_results(
# #         top_results,
# #         all_results if save_all else None,
# #         output_dir, t, dt_series, y_pos, y_rot, csv_path, dt_mean, bar_prefix,
# #     )
# #
# #     csv_out = os.path.join(output_dir, "rank_1", "dmp_rollout.csv")
# #     return top_results, csv_out
# #
# #
# # # ---------------------------------------------------------------------------
# # # Persistence
# # # ---------------------------------------------------------------------------
# # def _save_yaml(data: dict, path: str) -> None:
# #     with open(path, "w", encoding="utf-8") as f:
# #         yaml.dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
# #
# #
# # def _save_results(
# #     top_results: list[dict],
# #     all_results: Optional[list[dict]],
# #     output_dir:  str,
# #     t:           np.ndarray,
# #     dt_series:   np.ndarray,
# #     y_pos_si:    np.ndarray,
# #     y_rot_si:    np.ndarray,
# #     csv_path:    str,
# #     dt_mean:     float,
# #     bar_prefix:  str,
# # ) -> None:
# #
# #     for rank, res in enumerate(top_results, start=1):
# #         rank_dir = os.path.join(output_dir, f"rank_{rank}")
# #         os.makedirs(rank_dir, exist_ok=True)
# #
# #         y_roll = np.asarray(res["rollout_q"], dtype=np.float64)  # [T, n_dof]
# #         T_full = len(t)
# #
# #         # Safety: ensure shape matches demo length
# #         if len(y_roll) != T_full:
# #             pad    = np.full((T_full - len(y_roll), 2), np.nan)
# #             y_roll = np.concatenate([y_roll, pad], axis=0) if len(y_roll) < T_full else y_roll[:T_full]
# #
# #         err_pos = y_pos_si - y_roll[:, 0]
# #         err_rot = y_rot_si - y_roll[:, 1]
# #
# #         # ---- rollout CSV --------------------------------------------
# #         df_out = pd.DataFrame({
# #             "t_s":             t,
# #             "dt_s":            dt_series,
# #             "pos_demo_m":      y_pos_si,
# #             "pos_dmp_m":       y_roll[:, 0],
# #             "rot_demo_rad":    y_rot_si,
# #             "rot_dmp_rad":     y_roll[:, 1],
# #             "abs_err_pos_m":   np.abs(err_pos),
# #             "abs_err_rot_rad": np.abs(err_rot),
# #         })
# #         df_out.to_csv(
# #             os.path.join(rank_dir, "dmp_rollout.csv"),
# #             sep=",", decimal=".", index=False,
# #         )
# #
# #         # ---- numpy arrays -------------------------------------------
# #         np.save(os.path.join(rank_dir, "dmp_rollout.npy"), y_roll)
# #
# #         if res["weights"] is not None:
# #             weights_np = np.asarray(res["weights"], dtype=np.float64)
# #         else:
# #             weights_np = np.full((2, res["n_basis"]), np.nan)
# #         np.save(os.path.join(rank_dir, "weights.npy"), weights_np)
# #
# #         # ---- metadata YAML ------------------------------------------
# #         meta = {
# #             "timestamp":       datetime.now().isoformat(),
# #             "source_file":     os.path.basename(csv_path),
# #             "bar_prefix":      bar_prefix,
# #             "rank":            rank,
# #             "valid":           bool(res["valid"]),
# #             "n_rbf":           int(res["n_rbf"]),
# #             "gain_scale":      float(res["gain_scale"]),
# #             "tau_scale":       float(res["tau_scale"]),
# #             "dt_mean":         float(dt_mean),
# #             "duration_s":      float(t[-1]),
# #             "n_steps":         int(T_full),
# #             "fit_rmse":        [float(v) for v in res["fit_rmse"]],
# #             "fit_nrmse":       [float(v) for v in res["fit_nrmse"]],
# #             "type":            "discrete",
# #             "dof_names":       res["dof_names"],
# #             "units":           res["units"],
# #             "y0":              [float(v) for v in res["y0"]],
# #             "g":               [float(v) for v in res["g"]],
# #             "tau":             float(res["tau"]) if res["tau"] is not None else None,
# #             "alpha_y":         _to_py_list(res.get("alpha_y")),
# #             "beta_y":          _to_py_list(res.get("beta_y")),
# #             "alpha_x":         float(res["alpha_x"]) if res.get("alpha_x") is not None else None,
# #             "n_basis":         int(res["n_basis"]),
# #             "centers":         _to_py_list(res.get("centers")),
# #             "widths":          _to_py_list(res.get("widths")),
# #             "weights_shape":   list(weights_np.shape),
# #             "rollout_q_shape": [int(T_full), 2],
# #         }
# #         _save_yaml(meta, os.path.join(rank_dir, "metadata.yaml"))
# #
# #         # ---- weights YAML -------------------------------------------
# #         _save_yaml(
# #             {"weights": weights_np.tolist()},
# #             os.path.join(rank_dir, "weights.yaml"),
# #         )
# #
# #         # ---- plot ---------------------------------------------------
# #         _plot_rollout(
# #             t        = t,
# #             y_pos    = y_pos_si,
# #             y_rot    = y_rot_si,
# #             y_roll   = y_roll,
# #             rank     = rank,
# #             n_rbf    = int(res["n_rbf"]),
# #             nrmse    = res["fit_nrmse"],
# #             valid    = bool(res["valid"]),
# #             out_path = os.path.join(rank_dir, "dmp_fit_plot.png"),
# #         )
# #
# #     # ---- optional sweep summary CSV ---------------------------------
# #     if all_results is not None:
# #         rows = []
# #         for r in all_results:
# #             rows.append({
# #                 "n_rbf":       r["n_rbf"],
# #                 "gain_scale":  r["gain_scale"],
# #                 "tau_scale":   r["tau_scale"],
# #                 "valid":       r["valid"],
# #                 "rmse_trans":  r["fit_rmse"][0],
# #                 "rmse_rot":    r["fit_rmse"][1],
# #                 "nrmse_trans": r["fit_nrmse"][0],
# #                 "nrmse_rot":   r["fit_nrmse"][1],
# #                 "mean_nrmse":  float(np.nanmean(r["fit_nrmse"])),
# #             })
# #         pd.DataFrame(rows).to_csv(
# #             os.path.join(output_dir, "sweep_summary.csv"),
# #             sep=",", decimal=".", index=False,
# #         )
# #
# #
# # def _plot_rollout(
# #     t:        np.ndarray,
# #     y_pos:    np.ndarray,
# #     y_rot:    np.ndarray,
# #     y_roll:   np.ndarray,
# #     rank:     int,
# #     n_rbf:    int,
# #     nrmse:    list,
# #     valid:    bool,
# #     out_path: str,
# # ) -> None:
# #     nrmse_str_pos = f"{nrmse[0]:.3f}" if np.isfinite(nrmse[0]) else "NaN"
# #     nrmse_str_rot = f"{nrmse[1]:.3f}" if np.isfinite(nrmse[1]) else "NaN"
# #     validity_tag  = "" if valid else "  ⚠ invalid fit"
# #
# #     fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
# #     fig.suptitle(
# #         f"DMP fit  |  Rank {rank}  |  n_rbf={n_rbf}{validity_tag}",
# #         fontsize=11,
# #     )
# #
# #     axes[0].plot(t, y_pos,        color="tab:blue",   label="demo")
# #     axes[0].plot(t, y_roll[:, 0], color="tab:orange", linestyle="--",
# #                  label=f"DMP  (NRMSE={nrmse_str_pos})")
# #     axes[0].set_ylabel("Translation [m]")
# #     axes[0].grid(True)
# #     axes[0].legend()
# #
# #     axes[1].plot(t, y_rot,        color="tab:blue",   label="demo")
# #     axes[1].plot(t, y_roll[:, 1], color="tab:orange", linestyle="--",
# #                  label=f"DMP  (NRMSE={nrmse_str_rot})")
# #     axes[1].set_ylabel("Rotation [rad]")
# #     axes[1].set_xlabel("Time [s]")
# #     axes[1].grid(True)
# #     axes[1].legend()
# #
# #     plt.tight_layout()
# #     plt.savefig(out_path, dpi=200)
# #     plt.close(fig)
# #
# #
#
#
# #
# #
# #
# #
# # import os
# # import json
# # import numpy as np
# # import pandas as pd
# # import torch
# # import matplotlib.pyplot as plt
# # from datetime import datetime
# # from external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP
# #
# #
# # def fit_single_dmp(csv_path: str, output_dir: str, bar_prefix: str = "bar_3_b"):
# #     """
# #     Fit a Discrete DMP to one trajectory (translation + rotation),
# #     then save rollout, weights, and metadata as YAML.
# #     """
# #
# #     os.makedirs(output_dir, exist_ok=True)
# #
# #     # --------------------------------------------------------
# #     # Load CSV (comma separated)
# #     # --------------------------------------------------------
# #     df = pd.read_csv(csv_path, sep=",", decimal=".")
# #
# #     if "delta_cam_ns" not in df.columns:
# #         raise ValueError(f"'delta_cam_ns' column missing in {csv_path}")
# #
# #     # Time in seconds
# #     dt_series = df["delta_cam_ns"].to_numpy(dtype=np.float64) * 1e-9
# #     t = np.cumsum(dt_series)
# #     t -= t[0]
# #     dt_mean = float(np.mean(dt_series))
# #     steps = len(t)
# #
# #     # --------------------------------------------------------
# #     # Extract relevant bar columns
# #     # --------------------------------------------------------
# #     pos_col = f"{bar_prefix}_y_trans_mm_filtered"
# #     vel_col = f"{bar_prefix}_y_trans_mm_vel"
# #     acc_col = f"{bar_prefix}_y_trans_mm_acc"
# #
# #     rot_col = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
# #     rot_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
# #     rot_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"
# #
# #     y_pos = df[pos_col].to_numpy(dtype=np.float32)
# #     dy_pos = df[vel_col].to_numpy(dtype=np.float32)
# #     ddy_pos = df[acc_col].to_numpy(dtype=np.float32)
# #
# #     y_rot = df[rot_col].to_numpy(dtype=np.float32)
# #     dy_rot = df[rot_vel_col].to_numpy(dtype=np.float32)
# #     ddy_rot = df[rot_acc_col].to_numpy(dtype=np.float32)
# #
# #     # --------------------------------------------------------
# #     # Configure and fit DMP
# #     # --------------------------------------------------------
# #     params = {
# #         "dt": dt_mean,
# #         "rbfs": {"numRBFs": 200, "kernel": "gaussian"},
# #         "gains": {"scale": 5.0, "fixed": True},
# #         "tau": {"scale": 1, "fixed": True},
# #         "weight_scale": 1.0,
# #     }
# #
# #     q = torch.from_numpy(np.stack([y_pos, y_rot], axis=1))
# #     qd = torch.from_numpy(np.stack([dy_pos, dy_rot], axis=1))
# #     qdd = torch.from_numpy(np.stack([ddy_pos, ddy_rot], axis=1))
# #
# #     dmp = DiscreteDMP(params, actions_num=2, num_seqs=1)
# #     dmp.fit_to_trajectory(q, qd, qdd, dt=dt_mean)
# #
# #     # --------------------------------------------------------
# #     # Integrate (rollout)
# #     # --------------------------------------------------------
# #     y_roll, dy_roll = dmp.integrate2(steps - 1)
# #     y_roll = y_roll.detach().cpu().numpy()[:, 0, :]
# #     dy_roll = dy_roll.detach().cpu().numpy()[:, 0, :]
# #
# #     # --------------------------------------------------------
# #     # Compute metrics
# #     # --------------------------------------------------------
# #     y_demo = np.stack([y_pos, y_rot], axis=1)
# #     err = y_demo[:len(y_roll)] - y_roll
# #     rmse = float(np.sqrt(np.mean(err**2)))
# #     mae = float(np.mean(np.abs(err)))
# #
# #     # --------------------------------------------------------
# #     # Save rollout CSV
# #     # --------------------------------------------------------
# #     df_out = pd.DataFrame({
# #         "t_s": t[:len(y_roll)],
# #         "pos_demo_mm": y_pos[:len(y_roll)],
# #         "pos_dmp_mm": y_roll[:, 0],
# #         "rot_demo_deg": y_rot[:len(y_roll)],
# #         "rot_dmp_deg": y_roll[:, 1],
# #         "abs_err_pos_mm": np.abs(err[:, 0]),
# #         "abs_err_rot_deg": np.abs(err[:, 1]),
# #     })
# #     csv_out = os.path.join(output_dir, "dmp_rollout.csv")
# #     df_out.to_csv(csv_out, sep=",", decimal=".", index=False)
# #
# #     # --------------------------------------------------------
# #     # Save weights + metadata as YAML
# #     # --------------------------------------------------------
# #     weights = dmp.w_forcing.detach().cpu().numpy().tolist()
# #
# #     meta = {
# #         "timestamp": datetime.now().isoformat(),
# #         "source_file": os.path.basename(csv_path),
# #         "n_rbf": params["rbfs"]["numRBFs"],
# #         "dt_mean": dt_mean,
# #         "duration_s": float(t[-1]),
# #         "rmse": rmse,
# #         "mae": mae,
# #         "bar_prefix": bar_prefix,
# #         "weights_shape": [len(weights), len(weights[0]) if weights else 0],
# #     }
# #
# #     json_meta = os.path.join(output_dir, "metadata.json")
# #     json_weights = os.path.join(output_dir, "weights.json")
# #
# #     # --- ensure correct shape ---
# #     np_weights = np.array(weights, dtype=float)
# #     if np_weights.ndim == 3 and np_weights.shape[0] == 1:
# #         np_weights = np_weights.squeeze(0)  # (1,2,200) → (2,200)
# #     elif np_weights.ndim > 2:
# #         np_weights = np_weights.reshape(np_weights.shape[-2], np_weights.shape[-1])
# #
# #     meta_clean = {
# #         "timestamp": str(meta.get("timestamp")),
# #         "source_file": meta.get("source_file"),
# #         "n_rbf": int(meta.get("n_rbf", np_weights.shape[1] if np_weights.ndim == 2 else len(np_weights))),
# #         "dt_mean": float(meta.get("dt_mean", 0.0)),
# #         "duration_s": float(meta.get("duration_s", 0.0)),
# #         "rmse": float(meta.get("rmse", 0.0)),
# #         "mae": float(meta.get("mae", 0.0)),
# #         "bar_prefix": meta.get("bar_prefix"),
# #         "weights_shape": list(np_weights.shape),
# #     }
# #
# #     # --- write files ---
# #     with open(json_meta, "w", encoding="utf-8") as f:
# #         json.dump(meta_clean, f, indent=2)
# #
# #     with open(json_weights, "w", encoding="utf-8") as f:
# #         json.dump({"weights": np_weights.tolist()}, f, indent=2)
# #
# #     # --------------------------------------------------------
# #     # Plot
# #     # --------------------------------------------------------
# #     plt.figure(figsize=(10, 5))
# #     plt.subplot(2, 1, 1)
# #     plt.plot(t, y_pos, label="pos_demo")
# #     plt.plot(t[:len(y_roll)], y_roll[:, 0], "--", label="pos_dmp")
# #     plt.ylabel("Translation [mm]")
# #     plt.grid(True)
# #     plt.legend()
# #
# #     plt.subplot(2, 1, 2)
# #     plt.plot(t, y_rot, label="rot_demo")
# #     plt.plot(t[:len(y_roll)], y_roll[:, 1], "--", label="rot_dmp")
# #     plt.ylabel("Rotation [deg]")
# #     plt.xlabel("Time [s]")
# #     plt.grid(True)
# #     plt.legend()
# #
# #     plt.tight_layout()
# #     plt.savefig(os.path.join(output_dir, "dmp_fit_plot.png"), dpi=200)
# #     plt.close()
# #
# #     print(f"[OK] DMP fitted for '{os.path.basename(csv_path)}' | RMSE={rmse:.4f}")
# #
# #     return meta, csv_out
#
#
#
#
#
#
# import math
# import os
# import platform
# import sys
# from dataclasses import asdict, dataclass
# from datetime import datetime, timezone
# from typing import Any, Dict, Iterable, Optional, Tuple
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
# DOF_NAMES = ["translation", "rotation"]
# UNITS = ["mm", "deg"]
# EPS = 1e-12
#
#
# @dataclass(frozen=True)
# class DMPFitConfig:
#     n_basis: int = 25
#     kernel: str = "gaussian"
#     gain_scale: float = 5.0
#     gains_fixed: bool = True
#     tau_scale: float = 1.0
#     tau_fixed: bool = True
#     weight_scale: float = 1.0
#
#     def to_dmp_params(self, dt: float) -> Dict[str, Any]:
#         return {
#             "dt": float(dt),
#             "rbfs": {"numRBFs": int(self.n_basis), "kernel": str(self.kernel)},
#             "gains": {"scale": float(self.gain_scale), "fixed": bool(self.gains_fixed)},
#             "tau": {"scale": float(self.tau_scale), "fixed": bool(self.tau_fixed)},
#             "weight_scale": float(self.weight_scale),
#         }
#
#
# @dataclass
# class TrajectoryData:
#     t: np.ndarray
#     dt_series: np.ndarray
#     dt_mean: float
#     q: np.ndarray
#     qd: np.ndarray
#     qdd: np.ndarray
#     columns: Dict[str, str]
#     source_row_count: int
#
#
# def utc_now() -> str:
#     return datetime.now(timezone.utc).isoformat()
#
#
# def yamlify(obj: Any) -> Any:
#     """Rekursiv YAML-kompatibel machen."""
#     if obj is None:
#         return None
#     if isinstance(obj, dict):
#         return {str(k): yamlify(v) for k, v in obj.items()}
#     if isinstance(obj, (list, tuple)):
#         return [yamlify(v) for v in obj]
#     if isinstance(obj, np.ndarray):
#         return yamlify(obj.tolist())
#     if torch.is_tensor(obj):
#         return yamlify(obj.detach().cpu().numpy())
#     if isinstance(obj, (np.bool_, bool)):
#         return bool(obj)
#     if isinstance(obj, (np.integer,)):
#         return int(obj)
#     if isinstance(obj, (np.floating, float)):
#         value = float(obj)
#         if math.isnan(value) or math.isinf(value):
#             return None
#         return value
#     if isinstance(obj, int):
#         return int(obj)
#     if isinstance(obj, str):
#         return str(obj)
#     return str(obj)
#
#
# def write_yaml(path: str, payload: Dict[str, Any]) -> None:
#     with open(path, "w", encoding="utf-8") as f:
#         yaml.safe_dump(
#             yamlify(payload),
#             f,
#             sort_keys=False,
#             allow_unicode=True,
#             default_flow_style=False,
#         )
#
#
# def to_numpy(x: Any) -> np.ndarray:
#     if isinstance(x, np.ndarray):
#         return x
#     if torch.is_tensor(x):
#         return x.detach().cpu().numpy()
#     return np.asarray(x)
#
#
# def require_columns(df: pd.DataFrame, columns: Iterable[str], csv_path: str) -> None:
#     missing = [c for c in columns if c not in df.columns]
#     if missing:
#         raise ValueError(
#             f"Folgende Spalten fehlen in {csv_path}: {missing}\n"
#             f"Vorhandene Spalten: {list(df.columns)}"
#         )
#
#
# def scalar_or_list(x: Any) -> Any:
#     arr = np.squeeze(to_numpy(x).astype(np.float64))
#     if arr.ndim == 0 or arr.size == 1:
#         return float(arr.reshape(-1)[0])
#     return arr.tolist()
#
#
# def first_sequence_vector(x: Any, n_expected: Optional[int] = None) -> np.ndarray:
#     arr = np.squeeze(to_numpy(x).astype(np.float64))
#     if arr.ndim == 0:
#         arr = arr.reshape(1)
#     if arr.ndim == 1:
#         out = arr
#     else:
#         out = arr.reshape(-1, arr.shape[-1])[0]
#     if n_expected is not None and out.size != n_expected:
#         out = out.reshape(-1)[:n_expected]
#     return out.astype(np.float64)
#
#
# def weights_2d(dmp: DiscreteDMP, n_dof: int, n_basis: int) -> np.ndarray:
#     weights = np.squeeze(to_numpy(dmp.w_forcing).astype(np.float64))
#     if weights.ndim == 1:
#         weights = weights.reshape(n_dof, n_basis)
#     elif weights.ndim == 3 and weights.shape[0] == 1:
#         weights = weights[0]
#     elif weights.ndim > 2:
#         weights = weights.reshape(-1, n_dof, n_basis)[0]
#     if weights.shape != (n_dof, n_basis):
#         weights = weights.reshape(n_dof, n_basis)
#     return weights
#
#
# def centers_widths(dmp: DiscreteDMP, n_basis: int) -> Tuple[np.ndarray, np.ndarray]:
#     centers = np.squeeze(to_numpy(dmp.c).astype(np.float64))
#     widths = np.squeeze(to_numpy(dmp.h).astype(np.float64))
#     if centers.ndim == 0:
#         centers = centers.reshape(1)
#     if widths.ndim == 0:
#         widths = widths.reshape(1)
#     centers = centers.reshape(-1, centers.shape[-1])[0]
#     widths = widths.reshape(-1, widths.shape[-1])[0]
#     return centers.reshape(-1)[:n_basis], widths.reshape(-1)[:n_basis]
#
#
# def compute_nrmse(err: np.ndarray, demo: np.ndarray) -> np.ndarray:
#     rmse = np.sqrt(np.mean(err**2, axis=0))
#     data_range = np.ptp(demo, axis=0)
#     data_std = np.std(demo, axis=0)
#     denom = np.where(data_range > EPS, data_range, np.where(data_std > EPS, data_std, 1.0))
#     return rmse / denom
#
#
# def candidate_id(config: DMPFitConfig) -> str:
#     def fmt(x: Any) -> str:
#         return str(x).replace(".", "p").replace("-", "m")
#
#     return (
#         f"nb{fmt(config.n_basis)}_"
#         f"kernel{fmt(config.kernel)}_"
#         f"gain{fmt(config.gain_scale)}_"
#         f"tau{fmt(config.tau_scale)}_"
#         f"ws{fmt(config.weight_scale)}"
#     )
#
#
# def load_trajectory(csv_path: str, bar_prefix: str) -> TrajectoryData:
#     df = pd.read_csv(csv_path, sep=",", decimal=".")
#
#     time_col = "delta_cam_ns"
#     pos_col = f"{bar_prefix}_y_trans_mm_filtered"
#     vel_col = f"{bar_prefix}_y_trans_mm_vel"
#     acc_col = f"{bar_prefix}_y_trans_mm_acc"
#     rot_col = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
#     rot_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
#     rot_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"
#
#     columns = {
#         "delta_cam_ns": time_col,
#         "translation": pos_col,
#         "translation_velocity": vel_col,
#         "translation_acceleration": acc_col,
#         "rotation": rot_col,
#         "rotation_velocity": rot_vel_col,
#         "rotation_acceleration": rot_acc_col,
#     }
#     require_columns(df, columns.values(), csv_path)
#
#     dt_series = df[time_col].to_numpy(dtype=np.float64) * 1e-9
#     if len(dt_series) < 3:
#         raise ValueError(f"Trajektorie zu kurz für DMP-Fit: {csv_path}")
#     if not np.all(np.isfinite(dt_series)):
#         raise ValueError(f"Nicht-finite Zeitdifferenzen in {csv_path}")
#     if np.any(dt_series <= 0):
#         raise ValueError(f"Nicht-positive Zeitdifferenzen in {csv_path}")
#
#     t = np.cumsum(dt_series)
#     t -= t[0]
#     dt_mean = float(np.mean(dt_series))
#
#     # Keine Einheitenumrechnung. Rohdateneinheiten bleiben erhalten.
#     y_pos = df[pos_col].to_numpy(dtype=np.float64)
#     dy_pos = df[vel_col].to_numpy(dtype=np.float64)
#     ddy_pos = df[acc_col].to_numpy(dtype=np.float64)
#     y_rot = df[rot_col].to_numpy(dtype=np.float64)
#     dy_rot = df[rot_vel_col].to_numpy(dtype=np.float64)
#     ddy_rot = df[rot_acc_col].to_numpy(dtype=np.float64)
#
#     q = np.stack([y_pos, y_rot], axis=1).astype(np.float32)
#     qd = np.stack([dy_pos, dy_rot], axis=1).astype(np.float32)
#     qdd = np.stack([ddy_pos, ddy_rot], axis=1).astype(np.float32)
#
#     for name, arr in {"q": q, "qd": qd, "qdd": qdd}.items():
#         if not np.all(np.isfinite(arr)):
#             raise ValueError(f"Nicht-finite Werte in {name} für {csv_path}")
#
#     return TrajectoryData(t, dt_series, dt_mean, q, qd, qdd, columns, int(len(df)))
#
#
# def fit_single_dmp(
#     csv_path: str,
#     output_dir: str,
#     bar_prefix: str = "bar_3_b",
#     config: Optional[DMPFitConfig | Dict[str, Any]] = None,
#     candidate_id_value: Optional[str] = None,
#     save_outputs: bool = True,
#     make_plot: bool = True,
#     include_large_arrays_in_metadata_yaml: bool = True,
#     raise_on_nonfinite_metrics: bool = True,
# ) -> Tuple[Dict[str, Any], str]:
#     if config is None:
#         cfg = DMPFitConfig()
#     elif isinstance(config, DMPFitConfig):
#         cfg = config
#     else:
#         cfg = DMPFitConfig(**config)
#
#     traj = load_trajectory(csv_path, bar_prefix)
#     n_dof = 2
#     steps = int(traj.q.shape[0])
#     cid = candidate_id_value or candidate_id(cfg)
#
#     q = torch.from_numpy(traj.q.astype(np.float32))
#     qd = torch.from_numpy(traj.qd.astype(np.float32))
#     qdd = torch.from_numpy(traj.qdd.astype(np.float32))
#     t_tensor = torch.from_numpy(traj.t.astype(np.float32)[:, None])
#
#     dmp = DiscreteDMP(cfg.to_dmp_params(traj.dt_mean), actions_num=n_dof, num_seqs=1)
#
#     # Fit auf realer Demonstrations-Zeitachse.
#     dmp.fit_to_trajectory(q, qd, qdd, t=t_tensor)
#
#     # Rollout bewusst unverändert wie im Ursprungsskript.
#     y_roll, dy_roll = dmp.integrate2(steps - 1)
#     rollout_q = y_roll.detach().cpu().numpy()[:, 0, :].astype(np.float64)
#     rollout_qd = dy_roll.detach().cpu().numpy()[:, 0, :].astype(np.float64)
#
#     demo_q = traj.q[: len(rollout_q)].astype(np.float64)
#     err = demo_q - rollout_q
#
#     fit_rmse = np.sqrt(np.mean(err**2, axis=0))
#     fit_mae = np.mean(np.abs(err), axis=0)
#     fit_nrmse = compute_nrmse(err, demo_q)
#     score = float(np.mean(fit_nrmse))
#
#     if raise_on_nonfinite_metrics:
#         for name, arr in {
#             "rollout_q": rollout_q,
#             "rollout_qd": rollout_qd,
#             "fit_rmse": fit_rmse,
#             "fit_mae": fit_mae,
#             "fit_nrmse": fit_nrmse,
#         }.items():
#             if not np.all(np.isfinite(arr)):
#                 raise ValueError(f"Nicht-finite Werte in {name} für Kandidat {cid}")
#
#     weights = weights_2d(dmp, n_dof, cfg.n_basis)
#     centers, widths = centers_widths(dmp, cfg.n_basis)
#     y0 = first_sequence_vector(dmp.y0, n_dof)
#     g = first_sequence_vector(dmp.g, n_dof)
#     tau = float(scalar_or_list(dmp.tau))
#     alpha_y = scalar_or_list(dmp.alpha_z)
#     beta_y = scalar_or_list(dmp.beta)
#     alpha_x = scalar_or_list(dmp.alpha_x)
#
#     theta_dmp = {
#         "omega": weights,
#         "y0": y0,
#         "g": g,
#         "tau": tau,
#         "alpha_y": alpha_y,
#         "beta_y": beta_y,
#         "alpha_x": alpha_x,
#         "centers": centers,
#         "widths": widths,
#     }
#
#     weight_abs = np.abs(weights)
#     metadata: Dict[str, Any] = {
#         "timestamp_utc": utc_now(),
#         "type": "discrete",
#         "candidate_id": cid,
#         "source_file": os.path.basename(csv_path),
#         "source_path": os.path.abspath(csv_path),
#         "bar_prefix": bar_prefix,
#         "dof_names": DOF_NAMES,
#         "units": UNITS,
#         "unit_policy": "raw_dataset_units_no_si_conversion",
#         "coordinate_order": "q[:, 0]=translation [mm], q[:, 1]=rotation [deg]",
#         "n_dof": n_dof,
#         "n_basis": int(cfg.n_basis),
#         "kernel": cfg.kernel,
#         "dt_mean_s": float(traj.dt_mean),
#         "dt_min_s": float(np.min(traj.dt_series)),
#         "dt_max_s": float(np.max(traj.dt_series)),
#         "duration_s": float(traj.t[-1]),
#         "n_samples_demo": int(traj.q.shape[0]),
#         "n_samples_rollout": int(rollout_q.shape[0]),
#         "samples_per_basis": float(traj.q.shape[0] / cfg.n_basis),
#         "y0": y0,
#         "g": g,
#         "tau": tau,
#         "alpha_y": alpha_y,
#         "beta_y": beta_y,
#         "alpha_x": alpha_x,
#         "centers_shape": list(centers.shape),
#         "widths_shape": list(widths.shape),
#         "weights_shape": list(weights.shape),
#         "rollout_q_shape": list(rollout_q.shape),
#         "fit_rmse": fit_rmse,
#         "fit_mae": fit_mae,
#         "fit_nrmse": fit_nrmse,
#         "score_mean_nrmse": score,
#         "score_definition": "mean(fit_nrmse over translation and rotation); lower is better",
#         "diagnostics": {
#             "max_abs_weight": float(np.max(weight_abs)),
#             "mean_abs_weight": float(np.mean(weight_abs)),
#             "weight_l2_norm": float(np.linalg.norm(weights)),
#             "has_nan_weights": bool(np.any(np.isnan(weights))),
#             "has_inf_weights": bool(np.any(np.isinf(weights))),
#             "has_nan_rollout": bool(np.any(np.isnan(rollout_q))),
#             "has_inf_rollout": bool(np.any(np.isinf(rollout_q))),
#         },
#         "dmp_config": asdict(cfg),
#         "columns": traj.columns,
#         "fdm": {
#             "format_version": "1.0",
#             "json_replaced_by_yaml": True,
#             "sha256_checksums": False,
#             "findable": "structured directories, metadata.yaml, ranking tables",
#             "accessible": "YAML, CSV and NumPy files",
#             "interoperable": "explicit units and coordinate order",
#             "reusable": "configuration, source columns, software versions and metrics documented",
#         },
#         "software": {
#             "script": str(os.path.basename(__file__)),
#             "python": str(sys.version),
#             "platform": str(platform.platform()),
#             "numpy": str(np.__version__),
#             "pandas": str(pd.__version__),
#             "torch": str(torch.__version__),
#             "pyyaml": str(yaml.__version__),
#         },
#     }
#
#     if include_large_arrays_in_metadata_yaml:
#         metadata.update({
#             "centers": centers,
#             "widths": widths,
#             "weights": weights,
#             "rollout_q": rollout_q,
#             "theta_DMP": theta_dmp,
#         })
#
#     rollout_csv_path = ""
#     if save_outputs:
#         os.makedirs(output_dir, exist_ok=True)
#         rollout_csv_path = os.path.join(output_dir, "dmp_rollout.csv")
#
#         t_roll = traj.t[: len(rollout_q)]
#         pd.DataFrame({
#             "t_s": t_roll,
#             "translation_demo_mm": demo_q[:, 0],
#             "translation_dmp_mm": rollout_q[:, 0],
#             "rotation_demo_deg": demo_q[:, 1],
#             "rotation_dmp_deg": rollout_q[:, 1],
#             "abs_err_translation_mm": np.abs(err[:, 0]),
#             "abs_err_rotation_deg": np.abs(err[:, 1]),
#         }).to_csv(rollout_csv_path, sep=",", decimal=".", index=False)
#
#         np.save(os.path.join(output_dir, "dmp_rollout.npy"), rollout_q)
#         np.save(os.path.join(output_dir, "dmp_rollout_qd.npy"), rollout_qd)
#         np.save(os.path.join(output_dir, "demo_q.npy"), demo_q)
#         np.save(os.path.join(output_dir, "weights.npy"), weights)
#         np.savez(
#             os.path.join(output_dir, "theta_dmp.npz"),
#             omega=weights,
#             y0=y0,
#             g=g,
#             tau=np.asarray([tau], dtype=np.float64),
#             alpha_y=np.asarray(alpha_y, dtype=np.float64).reshape(-1),
#             beta_y=np.asarray(beta_y, dtype=np.float64).reshape(-1),
#             alpha_x=np.asarray(alpha_x, dtype=np.float64).reshape(-1),
#             centers=centers,
#             widths=widths,
#         )
#
#         write_yaml(os.path.join(output_dir, "metadata.yaml"), metadata)
#         write_yaml(os.path.join(output_dir, "theta_dmp.yaml"), theta_dmp)
#         write_yaml(os.path.join(output_dir, "weights.yaml"), {
#             "weights": weights,
#             "shape": list(weights.shape),
#             "dof_names": DOF_NAMES,
#             "n_basis": int(cfg.n_basis),
#         })
#
#         if make_plot:
#             plt.figure(figsize=(10, 5))
#             plt.subplot(2, 1, 1)
#             plt.plot(traj.t, traj.q[:, 0], label="translation_demo")
#             plt.plot(t_roll, rollout_q[:, 0], "--", label="translation_dmp")
#             plt.ylabel("Translation [mm]")
#             plt.grid(True)
#             plt.legend()
#             plt.subplot(2, 1, 2)
#             plt.plot(traj.t, traj.q[:, 1], label="rotation_demo")
#             plt.plot(t_roll, rollout_q[:, 1], "--", label="rotation_dmp")
#             plt.ylabel("Rotation [deg]")
#             plt.xlabel("Time [s]")
#             plt.grid(True)
#             plt.legend()
#             plt.tight_layout()
#             plt.savefig(os.path.join(output_dir, "dmp_fit_plot.png"), dpi=200)
#             plt.close()
#
#     print(
#         f"[OK] {os.path.basename(csv_path)} | {cid} | score={score:.6f} | "
#         f"RMSE=[{fit_rmse[0]:.6g} mm, {fit_rmse[1]:.6g} deg]"
#     )
#     return metadata, rollout_csv_path
#
#
# if __name__ == "__main__":
#     import argparse
#
#     parser = argparse.ArgumentParser(description="Fit eines diskreten DMPs für eine einzelne CSV-Trajektorie.")
#     parser.add_argument("csv_path", type=str)
#     parser.add_argument("output_dir", type=str)
#     parser.add_argument("--bar-prefix", type=str, default="bar_3_b")
#     parser.add_argument("--n-basis", type=int, default=25)
#     parser.add_argument("--gain-scale", type=float, default=5.0)
#     parser.add_argument("--tau-scale", type=float, default=1.0)
#     parser.add_argument("--weight-scale", type=float, default=1.0)
#     parser.add_argument("--kernel", type=str, default="gaussian")
#     parser.add_argument("--no-plot", action="store_true")
#     parser.add_argument("--compact-metadata", action="store_true")
#     args = parser.parse_args()
#
#     cfg = DMPFitConfig(
#         n_basis=args.n_basis,
#         kernel=args.kernel,
#         gain_scale=args.gain_scale,
#         tau_scale=args.tau_scale,
#         weight_scale=args.weight_scale,
#     )
#
#     fit_single_dmp(
#         csv_path=args.csv_path,
#         output_dir=args.output_dir,
#         bar_prefix=args.bar_prefix,
#         config=cfg,
#         save_outputs=True,
#         make_plot=not args.no_plot,
#         include_large_arrays_in_metadata_yaml=not args.compact_metadata,
#     )
