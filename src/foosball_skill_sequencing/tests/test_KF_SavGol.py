import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter
from pathlib import Path

# Pfad zur Kalman-Klasse
from external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter
# from src.external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter

# ---------------------------
# 1. Konfiguration
# ---------------------------

# HYPERPARAMETER: Wir setzen VAR extrem niedrig und ETA extrem hoch,
# damit der Kalman-Filter fast keinen Versatz (Lag) erzeugt, aber Lücken füllt.
K_ETA = 10000.0
K_VAR = 0.01

# SAVGOL-PARAMETER: Hier findet die eigentliche Glättung statt.
# window_length muss ungerade sein. Höher = glatter, aber "runder".
S_WINDOW = 21  # Empfehlung: 7 bis 15
S_POLY = 3  # Polynomgrad (2 oder 3 ist ideal)

INPUT_CSV = r"C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\data\\tests_26-04-10_filter\\skill_004\\2026-02-12_17-19-22\\2026-02-12_17-19-22_state_space_EXTENDED_UNFILTERED.csv"

OUTPUT_CSV = Path("C:\\Users\\pfenning\\PycharmProjects\\foosball-skill-sequencing\\data\\tests_26-04-10_filter\\skill_004\\2026-02-12_17-19-22\\2026-02-12_17-19-22_state_space_FILTERED_DERIVED.csv")
# Hybrid_KF-SavGol_k-eta-"+str(K_ETA)+"_k-var-"+str(K_VAR)+"_sg-wind-"+str(S_WINDOW)+"_sg-poly-"+str(S_POLY)+".csv")



# ---------------------------
# 2. Daten laden & Reinigen
# ---------------------------
df = pd.read_csv(INPUT_CSV, sep=";", decimal=",", engine="python")
df.columns = df.columns.str.strip()

dt_col = "delta_cam_ns"
obs_cols = ["y_trans_mm", "angle_combined_unwrapped_deg", "ball_x_mm", "ball_y_mm"]

# Numerische Umwandlung
for c in obs_cols + [dt_col]:
    df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors="coerce")

# Forward Fill für den Kalman-Input
df_filled = df.copy().ffill().fillna(0)

# ---------------------------
# 3. Hybrid Filter Loop
# ---------------------------
results_kf = {col: [] for col in obs_cols}

for col in obs_cols:
    kf = KalmanFilter(num_obs=1, num_envs=1, device="cpu")
    kf.eta = kf.eye.clone() * K_ETA
    kf.var = (torch.eye(1) * K_VAR).unsqueeze(0)

    for i in range(len(df_filled)):
        dt = df_filled.iloc[i][dt_col] / 1e9
        if dt <= 0: dt = 1.0 / 250.0

        kf.stm[:, 0, 1] = dt
        kf.predict()

        z = torch.tensor([[df_filled.iloc[i][col]]], dtype=torch.float32)

        # Tor-Logik für Ball (bei Stangen immer korrigieren)
        if "ball" in col and abs(df_filled.iloc[i]["ball_x_mm"]) >= 630:
            kf.state[0, 1:] = 0.0  # Stoppen im Tor
        else:
            kf.correct(z)

        results_kf[col].append(kf.state[0, 0].item())

# ---------------------------
# 4. Savitzky-Golay Glättung
# ---------------------------
for col in obs_cols:
    # Wir nehmen die lückenlose Kurve vom Kalman und glätten sie perfekt
    raw_kf = np.array(results_kf[col])

    # Savgol anwenden
    smoothed = savgol_filter(raw_kf, window_length=S_WINDOW, polyorder=S_POLY)

    # Speichern
    df[f"final_{col}"] = smoothed

    # Optional: Geschwindigkeit direkt aus dem glatten Signal (Ableitung)
    # Savgol kann die 1. Ableitung direkt mitberechnen!
    # (delta_t ist hier im Durchschnitt ca. 1/30s oder 1/60s)
    # Für exakte Geschwindigkeiten nutzen wir besser die KF-Zustände.

# ---------------------------
# 5. Speichern
# ---------------------------
df.to_csv(OUTPUT_CSV, sep=";", decimal=",", index=False)
print(f"Hybrid-Filterung (Stangen & Ball) abgeschlossen. Datei: {OUTPUT_CSV}")