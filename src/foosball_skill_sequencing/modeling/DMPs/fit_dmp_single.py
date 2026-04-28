import os
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datetime import datetime
from external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP


def fit_single_dmp(csv_path: str, output_dir: str, bar_prefix: str = "bar_3_b"):
    """
    Fit a Discrete DMP to one trajectory (translation + rotation),
    then save rollout, weights, and metadata as YAML.
    """

    os.makedirs(output_dir, exist_ok=True)

    # --------------------------------------------------------
    # Load CSV (comma separated)
    # --------------------------------------------------------
    df = pd.read_csv(csv_path, sep=",", decimal=".")

    if "delta_cam_ns" not in df.columns:
        raise ValueError(f"'delta_cam_ns' column missing in {csv_path}")

    # Time in seconds
    dt_series = df["delta_cam_ns"].to_numpy(dtype=np.float64) * 1e-9
    t = np.cumsum(dt_series)
    t -= t[0]
    dt_mean = float(np.mean(dt_series))
    steps = len(t)

    # --------------------------------------------------------
    # Extract relevant bar columns
    # --------------------------------------------------------
    pos_col = f"{bar_prefix}_y_trans_mm_filtered"
    vel_col = f"{bar_prefix}_y_trans_mm_vel"
    acc_col = f"{bar_prefix}_y_trans_mm_acc"

    rot_col = f"{bar_prefix}_angle_combined_unwrapped_deg_filtered"
    rot_vel_col = f"{bar_prefix}_angle_combined_unwrapped_deg_vel"
    rot_acc_col = f"{bar_prefix}_angle_combined_unwrapped_deg_acc"

    y_pos = df[pos_col].to_numpy(dtype=np.float32)
    dy_pos = df[vel_col].to_numpy(dtype=np.float32)
    ddy_pos = df[acc_col].to_numpy(dtype=np.float32)

    y_rot = df[rot_col].to_numpy(dtype=np.float32)
    dy_rot = df[rot_vel_col].to_numpy(dtype=np.float32)
    ddy_rot = df[rot_acc_col].to_numpy(dtype=np.float32)

    # --------------------------------------------------------
    # Configure and fit DMP
    # --------------------------------------------------------
    params = {
        "dt": dt_mean,
        "rbfs": {"numRBFs": 200, "kernel": "gaussian"},
        "gains": {"scale": 5.0, "fixed": True},
        "tau": {"scale": 1, "fixed": True},
        "weight_scale": 1.0,
    }

    q = torch.from_numpy(np.stack([y_pos, y_rot], axis=1))
    qd = torch.from_numpy(np.stack([dy_pos, dy_rot], axis=1))
    qdd = torch.from_numpy(np.stack([ddy_pos, ddy_rot], axis=1))

    dmp = DiscreteDMP(params, actions_num=2, num_seqs=1)
    dmp.fit_to_trajectory(q, qd, qdd, dt=dt_mean)

    # --------------------------------------------------------
    # Integrate (rollout)
    # --------------------------------------------------------
    y_roll, dy_roll = dmp.integrate2(steps - 1)
    y_roll = y_roll.detach().cpu().numpy()[:, 0, :]
    dy_roll = dy_roll.detach().cpu().numpy()[:, 0, :]

    # --------------------------------------------------------
    # Compute metrics
    # --------------------------------------------------------
    y_demo = np.stack([y_pos, y_rot], axis=1)
    err = y_demo[:len(y_roll)] - y_roll
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))

    # --------------------------------------------------------
    # Save rollout CSV
    # --------------------------------------------------------
    df_out = pd.DataFrame({
        "t_s": t[:len(y_roll)],
        "pos_demo_mm": y_pos[:len(y_roll)],
        "pos_dmp_mm": y_roll[:, 0],
        "rot_demo_deg": y_rot[:len(y_roll)],
        "rot_dmp_deg": y_roll[:, 1],
        "abs_err_pos_mm": np.abs(err[:, 0]),
        "abs_err_rot_deg": np.abs(err[:, 1]),
    })
    csv_out = os.path.join(output_dir, "dmp_rollout.csv")
    df_out.to_csv(csv_out, sep=",", decimal=".", index=False)

    # --------------------------------------------------------
    # Save weights + metadata as YAML
    # --------------------------------------------------------
    weights = dmp.w_forcing.detach().cpu().numpy().tolist()

    meta = {
        "timestamp": datetime.now().isoformat(),
        "source_file": os.path.basename(csv_path),
        "n_rbf": params["rbfs"]["numRBFs"],
        "dt_mean": dt_mean,
        "duration_s": float(t[-1]),
        "rmse": rmse,
        "mae": mae,
        "bar_prefix": bar_prefix,
        "weights_shape": [len(weights), len(weights[0]) if weights else 0],
    }

    json_meta = os.path.join(output_dir, "metadata.json")
    json_weights = os.path.join(output_dir, "weights.json")

    # --- ensure correct shape ---
    np_weights = np.array(weights, dtype=float)
    if np_weights.ndim == 3 and np_weights.shape[0] == 1:
        np_weights = np_weights.squeeze(0)  # (1,2,200) → (2,200)
    elif np_weights.ndim > 2:
        np_weights = np_weights.reshape(np_weights.shape[-2], np_weights.shape[-1])

    meta_clean = {
        "timestamp": str(meta.get("timestamp")),
        "source_file": meta.get("source_file"),
        "n_rbf": int(meta.get("n_rbf", np_weights.shape[1] if np_weights.ndim == 2 else len(np_weights))),
        "dt_mean": float(meta.get("dt_mean", 0.0)),
        "duration_s": float(meta.get("duration_s", 0.0)),
        "rmse": float(meta.get("rmse", 0.0)),
        "mae": float(meta.get("mae", 0.0)),
        "bar_prefix": meta.get("bar_prefix"),
        "weights_shape": list(np_weights.shape),
    }

    # --- write files ---
    with open(json_meta, "w", encoding="utf-8") as f:
        json.dump(meta_clean, f, indent=2)

    with open(json_weights, "w", encoding="utf-8") as f:
        json.dump({"weights": np_weights.tolist()}, f, indent=2)

    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------
    plt.figure(figsize=(10, 5))
    plt.subplot(2, 1, 1)
    plt.plot(t, y_pos, label="pos_demo")
    plt.plot(t[:len(y_roll)], y_roll[:, 0], "--", label="pos_dmp")
    plt.ylabel("Translation [mm]")
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 1, 2)
    plt.plot(t, y_rot, label="rot_demo")
    plt.plot(t[:len(y_roll)], y_roll[:, 1], "--", label="rot_dmp")
    plt.ylabel("Rotation [deg]")
    plt.xlabel("Time [s]")
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dmp_fit_plot.png"), dpi=200)
    plt.close()

    print(f"[OK] DMP fitted for '{os.path.basename(csv_path)}' | RMSE={rmse:.4f}")

    return meta, csv_out
