import numpy as np
import pandas as pd
import torch

from src.external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter


# ---------------------------
# Pfade (anpassen!)
# ---------------------------

input_csv = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\state_space.csv"
output_csv = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\state_space_FILTERED.csv"


# =========================
# CSV laden
# =========================
df = pd.read_csv(
    input_csv,
    sep=";",
    decimal=",",
    engine="python",
    on_bad_lines="skip"
)

print("Geladene Spalten:")
print(df.columns.tolist())
print(f"Anzahl geladener Zeilen: {len(df)}")
print(df.head())


obs_cols = [
    "rod_0_y_trans_mm",
    "rod_0_angle_combined_unwrapped_deg",
    "rod_1_y_trans_mm",
    "rod_1_angle_combined_unwrapped_deg",
    "rod_2_y_trans_mm",
    "rod_2_angle_combined_unwrapped_deg",
    "rod_3_y_trans_mm",
    "rod_3_angle_combined_unwrapped_deg",
    "rod_4_y_trans_mm",
    "rod_4_angle_combined_unwrapped_deg",
]

meta_cols = ["frame_idx", "ts_cam_ns"]

missing = [c for c in meta_cols + obs_cols if c not in df.columns]
if missing:
    raise ValueError(f"Fehlende Spalten in CSV: {missing}")

# Spaltennamen vorsichtshalber säubern
df.columns = df.columns.str.strip()

# Numerisch erzwingen
for c in meta_cols + obs_cols:
    if df[c].dtype == object:
        df[c] = df[c].astype(str).str.strip()
    df[c] = pd.to_numeric(df[c], errors="coerce")

print("\nNaN-Anzahl pro Spalte:")
print(df[meta_cols + obs_cols].isna().sum())

df = df.dropna(subset=meta_cols + obs_cols).reset_index(drop=True)

print(f"\nAnzahl gültiger Zeilen nach dropna: {len(df)}")

if len(df) == 0:
    raise ValueError("Nach numerischer Umwandlung sind keine gültigen Zeilen übrig.")

data = df[obs_cols].values.astype(np.float32)
num_timesteps, num_obs = data.shape

print("data.shape =", data.shape)


# =========================
# Kalman-Filter initialisieren
# =========================
kf = KalmanFilter(
    num_obs=num_obs,
    num_envs=1,
    device="cpu"
)

filtered_states = []

# =========================
# Filter anwenden
# =========================
for t in range(num_timesteps):
    z = torch.tensor(data[t], dtype=torch.float32).unsqueeze(0)

    kf.predict()
    kf.correct(z)

    state = kf.state[0].detach().cpu().numpy().reshape(-1)
    filtered_states.append(state)

filtered_states = np.vstack(filtered_states)

print("filtered_states.shape =", filtered_states.shape)


# =========================
# Ausgabe speichern
# =========================
pos_cols = [f"{c}_kf" for c in obs_cols]
vel_cols = [f"{c}_vel_kf" for c in obs_cols]

df_out = pd.concat(
    [
        df[meta_cols].reset_index(drop=True),
        pd.DataFrame(filtered_states[:, :num_obs], columns=pos_cols),
        pd.DataFrame(filtered_states[:, num_obs:], columns=vel_cols),
    ],
    axis=1,
)

df_out.to_csv(output_csv, sep=";", decimal=",", index=False)

print("Kalman-Filter abgeschlossen.")
print(f"Datei gespeichert unter: {output_csv}")