import numpy as np
import pandas as pd
import torch
from pathlib import Path

from src.external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter


# ---------------------------
# individualisierungen
# ---------------------------
"""
    Sanftes Glätten
        eta = 1.0
        var = 0.1
    Starkes Filtern
        eta = 10.0
        var = 0.01
    Fast kein Filtern
        eta = 0.01
        var = 1.0
"""
# Parameter für die mechanischen Stangen (Stabilität wichtig)
STANGEN_ETA = 10000.0  # Niedriger Wert = Stange bewegt sich "träge" und stabil
STANGEN_VAR = 0.1  # Hoher Wert = Wir trauen dem Sensor erst mal nicht (starke Glättung)

# Parameter für den Ball (Rauschunterdrückung wichtig)
BALL_ETA = 5000.0  # Etwas höher als Stange, da der Ball schneller beschleunigt
BALL_VAR = 0.1  # Sehr hoch = Ignoriere das kleine Zittern der Kamera

# ---------------------------
# Pfade (anpassen!)
# ---------------------------

# input_csv = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\state_space.csv"
# output_csv = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\state_space_FILTERED.csv"

INPUT_CSV = "D:\\tests\\Frequenzanalyse\\jet_center\\2026-02-12_17-20-20\\frequenz_test\\Mappe1.csv"

OUTPUT_CSV = "D:\\tests\\Frequenzanalyse\\jet_center\\2026-02-12_17-20-20\\frequenz_test\\KF_st-eta-"+str(STANGEN_ETA)+"_st-var-"+str(STANGEN_VAR)+"_ball-eta-"+str(BALL_ETA)+"_ball-var-"+str(BALL_VAR)+".csv"

input_path = Path(INPUT_CSV)
output_path = Path(OUTPUT_CSV)

# ---------------------------
# 2. Daten laden & Reinigen
# ---------------------------
df = pd.read_csv(input_path, sep=";", decimal=",", engine="python")
df.columns = df.columns.str.strip()

dt_col = "delta_cam_ns"
obs_cols = ["y_trans_mm", "angle_combined_unwrapped_deg", "ball_x_mm", "ball_y_mm"]
meta_cols = ["frame_idx", "ts_cam_ns"]

# Numerische Konvertierung (Wissenschaftliche Notation fixen)
for c in meta_cols + obs_cols + [dt_col]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(',', '.'), errors="coerce")

# Lücken füllen (Forward Fill), damit der Filter immer Input hat
df_filled = df.copy()
df_filled[obs_cols] = df_filled[obs_cols].ffill().fillna(0)
df_filled[dt_col] = df_filled[dt_col].fillna(1e9 / 30.0)  # Fallback 30 FPS

# ---------------------------
# 3. Filter Initialisierung (Eindimensional)
# ---------------------------
# Wir erstellen für JEDE Spalte eine eigene Filter-Instanz
filters = {}
for col in obs_cols:
    kf = KalmanFilter(num_obs=1, num_envs=1, device="cpu")

    # Individuelle Parameter zuweisen
    current_eta = BALL_ETA if "ball" in col else STANGEN_ETA
    current_var = BALL_VAR if "ball" in col else STANGEN_VAR

    kf.eta = kf.eye.clone() * current_eta
    kf.var = (torch.eye(1) * current_var).unsqueeze(0)

    filters[col] = kf

# Listen für die Ergebnisse
results_pos = {col: [] for col in obs_cols}
results_vel = {col: [] for col in obs_cols}

# ---------------------------
# 4. Filter Loop
# ---------------------------
print(f"Starte Filterung für {len(df_filled)} Zeilen...")

for i in range(len(df_filled)):
    # Zeitdifferenz in Sekunden
    dt = df_filled.iloc[i][dt_col] / 1e9
    if dt <= 0: dt = 1.0 / 30.0  # Schutz vor Null-Werten

    for col in obs_cols:
        kf = filters[col]

        # 1. Physikalisches Update (Position = Position + Geschwindigkeit * dt)
        # In einem 1D Filter ist der Zustandsvektor [pos, vel]
        # Die STM ist [[1, dt], [0, 1]]
        kf.stm[:, 0, 1] = dt
        kf.predict()

        # 2. Messung vorbereiten
        val = df_filled.iloc[i][col]
        z = torch.tensor([[val]], dtype=torch.float32)  # Shape (1, 1)

        # 3. Sonderlogik: Ball im Tor
        if "ball" in col:
            ball_x_abs = abs(df_filled.iloc[i]["ball_x_mm"])
            if ball_x_abs < 630:
                # Normaler Spielbetrieb: Korrektur mit Messwert
                kf.correct(z)
            else:
                # Ball ist im Tor: Wir stoppen die Korrektur und setzen Geschwindigkeit auf 0
                # Der Filter "friert" die Position quasi ein.
                kf.state[0, 1:] = 0.0
        else:
            # Stangen werden IMMER korrigiert, unabhängig vom Ball
            kf.correct(z)

        # 4. Ergebnisse speichern
        state = kf.state[0].detach().numpy()
        results_pos[col].append(state[0])  # Position
        results_vel[col].append(state[1])  # Geschwindigkeit (Ableitung)

# ---------------------------
# 5. Zusammenführen & Speichern
# ---------------------------
# Wir hängen die neuen Daten an das ORIGINAL df an, um alle Spalten zu behalten
for col in obs_cols:
    df[f"kf_{col}"] = results_pos[col]
    df[f"kf_vel_{col}"] = results_vel[col]

df.to_csv(output_path, sep=";", decimal=",", index=False)

print("-" * 30)
print(f"Filterung erfolgreich abgeschlossen!")
print(f"Datei gespeichert: {output_path}")
print(f"Erzeugte Spalten: {[f'kf_{c}' for c in obs_cols]}")

#
# # =========================
# # CSV laden
# # =========================
# df = pd.read_csv(
#     input_csv,
#     sep=";",
#     decimal=",",
#     engine="python",
#     on_bad_lines="skip"
# )
#
# print("Geladene Spalten:")
# print(df.columns.tolist())
# print(f"Anzahl geladener Zeilen: {len(df)}")
# print(df.head())
#
#
# # obs_cols = [
# #     "rod_0_y_trans_mm",
# #     "rod_0_angle_combined_unwrapped_deg",
# #     "rod_1_y_trans_mm",
# #     "rod_1_angle_combined_unwrapped_deg",
# #     "rod_2_y_trans_mm",
# #     "rod_2_angle_combined_unwrapped_deg",
# #     "rod_3_y_trans_mm",
# #     "rod_3_angle_combined_unwrapped_deg",
# #     "rod_4_y_trans_mm",
# #     "rod_4_angle_combined_unwrapped_deg",
# # ]
# #
# # obs_cols = [
# #     "delta_cam_ns",
# #     "y_trans_mm",
# #     "angle_combined_unwrapped_deg",
# #     "ball_x_mm",
# #     "ball_y_mm",
# # ]
# #
# # meta_cols = ["frame_idx", "ts_cam_ns"]
# #
# # missing = [c for c in meta_cols + obs_cols if c not in df.columns]
# # if missing:
# #     raise ValueError(f"Fehlende Spalten in CSV: {missing}")
# #
# # # Spaltennamen vorsichtshalber säubern
# # df.columns = df.columns.str.strip()
# #
# # # Numerisch erzwingen
# # for c in meta_cols + obs_cols:
# #     if df[c].dtype == object:
# #         df[c] = df[c].astype(str).str.strip()
# #     df[c] = pd.to_numeric(df[c], errors="coerce")
# #
# # print("\nNaN-Anzahl pro Spalte:")
# # print(df[meta_cols + obs_cols].isna().sum())
# #
# # df = df.dropna(subset=meta_cols + obs_cols).reset_index(drop=True)
# #
# # print(f"\nAnzahl gültiger Zeilen nach dropna: {len(df)}")
# #
# # if len(df) == 0:
# #     raise ValueError("Nach numerischer Umwandlung sind keine gültigen Zeilen übrig.")
# #
# # data = df[obs_cols].values.astype(np.float32)
# # num_timesteps, num_obs = data.shape
# #
# # print("data.shape =", data.shape)
# #
# #
# # # =========================
# # # Kalman-Filter initialisieren
# # # =========================
# # kf = KalmanFilter(
# #     num_obs=num_obs,
# #     num_envs=1,
# #     device="cpu"
# # )
# #
# # # eta: Prozessunsicherheit (Vertrauen in das physikalische Modell)
# # # Standardmäßig ist kf.eta eine Identitätsmatrix. Wir skalieren sie:
# # kf.eta = kf.eye.clone() * eta
# #
# # # var: Messunsicherheit (Vertrauen in die CSV-Daten)
# # # kf.var erwartet eine (num_envs, num_obs, num_obs) Matrix
# # # Identitätsmatrix der Größe num_obs erstellen und skalieren:
# # measurement_noise_matrix = torch.eye(num_obs, device="cpu") * var
# # kf.var = measurement_noise_matrix.unsqueeze(0) # Batch-Dimension hinzufügen
# #
# # filtered_states = []
# #
# # # =========================
# # # Filter anwenden
# # # =========================
# # dt_col_idx = obs_cols.index("delta_cam_ns")
# #
# # # for t in range(num_timesteps):
# # #     z = torch.tensor(data[t], dtype=torch.float32).unsqueeze(0)
# # #
# # #     kf.predict()
# # #     kf.correct(z)
# # #
# # #     state = kf.state[0].detach().cpu().numpy().reshape(-1)
# # #     filtered_states.append(state)
# #
# # for t in range(num_timesteps):
# #     dt_ns = data[t, dt_col_idx]
# #     dt = dt_ns / 1e9
# #
# #     # Sicherheitscheck: Falls dt 0 ist (z.B. erster Frame oder Messfehler)
# #     if dt <= 0:
# #         dt = 1.0 / 250.0
# #
# #     # 2. Die Vorhersage-Matrix (STM) mit dem aktuellen dt aktualisieren
# #     # Dies setzt die Beziehung: Neue_Position = Alte_Position + Geschwindigkeit * dt
# #     # adressieren den oberen rechten Quadranten der Matrix
# #     kf.stm[:, :num_obs, num_obs:] = torch.eye(num_obs, device="cpu") * dt
# #
# #     # 3. Messung vorbereiten
# #     z = torch.tensor(data[t], dtype=torch.float32).unsqueeze(0)
# #
# #     # 4. Kalman-Schritt
# #     kf.predict()
# #     kf.correct(z)
# #
# #     # 5. Ergebnis speichern
# #     state = kf.state[0].detach().cpu().numpy().reshape(-1)
# #     filtered_states.append(state)
# #
# # filtered_states = np.vstack(filtered_states)
# #
# # print("filtered_states.shape =", filtered_states.shape)
# #
# #
# # # =========================
# # # Ausgabe speichern
# # # =========================
# # pos_cols = [f"kf_{c}" for c in obs_cols]
# # vel_cols = [f"kf_vel_{c}" for c in obs_cols]
# #
# # df_out = pd.concat(
# #     [
# #         df[meta_cols].reset_index(drop=True),
# #         pd.DataFrame(filtered_states[:, :num_obs], columns=pos_cols),
# #         pd.DataFrame(filtered_states[:, num_obs:], columns=vel_cols),
# #     ],
# #     axis=1,
# # )
# #
# # df_out.to_csv(output_csv, sep=";", decimal=",", index=False)
#
# # 1. Alle Spalten definieren, die gefiltert werden sollen
#
# # 1. Trennung der Spalten
# dt_col = "delta_cam_ns"
# obs_cols = [
#     "y_trans_mm",
#     "angle_combined_unwrapped_deg",
#     "ball_x_mm",
#     "ball_y_mm"
# ]
#
# # 2. Daten vorbereiten (Nur die echten Beobachtungen filtern)
# df_processed = df.copy()
# df_processed[obs_cols] = df_processed[obs_cols].ffill().fillna(0)
#
# # Wir brauchen ein Array für die Messungen und eines für die Zeit
# data_obs = df_processed[obs_cols].values.astype(np.float32)
# data_dt = df_processed[dt_col].values.astype(np.float32)
#
# num_timesteps, num_obs = data_obs.shape
# x_idx = obs_cols.index("ball_x_mm") # Index innerhalb von data_obs
#
# # 3. Filter Initialisierung (jetzt mit der richtigen Anzahl an Zuständen)
# kf = KalmanFilter(num_obs=num_obs, num_envs=1, device="cpu")
# kf.eta = kf.eye.clone() * eta
# kf.var = (torch.eye(num_obs, device="cpu") * var).unsqueeze(0)
#
# filtered_states = []
#
# # =========================
# # Filter Loop (Global für alle Spalten)
# # =========================
# for t in range(num_timesteps):
#     # Zeit aus der separaten Spalte lesen
#     dt = data_dt[t] / 1e9
#     if dt <= 0: dt = 1.0 / 30.0
#
#     # STM aktualisieren (betrifft nur die echten obs_cols)
#     kf.stm[:, :num_obs, num_obs:] = torch.eye(num_obs) * dt
#
#     kf.predict()
#
#     # Messung z enthält jetzt KEINE Zeit mehr
#     z = torch.tensor(data_obs[t], dtype=torch.float32).unsqueeze(0)
#
#     # Tor-Logik
#     current_ball_x = abs(data_obs[t, x_idx])
#     if current_ball_x < 600:
#         kf.correct(z)
#
#     state = kf.state[0].detach().cpu().numpy().reshape(-1)
#     filtered_states.append(state)
#
# filtered_states = np.vstack(filtered_states)
#
# # =========================
# # Speichern: Original + Filter
# # =========================
# pos_cols_names = [f"kf_{c}" for c in obs_cols]
# vel_cols_names = [f"kf_vel_{c}" for c in obs_cols]
#
# df_kf = pd.DataFrame(filtered_states[:, :num_obs], columns=pos_cols_names)
# df_vel = pd.DataFrame(filtered_states[:, num_obs:], columns=vel_cols_names)
#
# # Hier kleben wir alles zusammen:
# # Original-Daten (df) + Gefilterte Positionen + Geschwindigkeiten
# df_out = pd.concat([df.reset_index(drop=True), df_kf, df_vel], axis=1)
#
# df_out.to_csv(output_csv, sep=";", decimal=",", index=False)
#
#
#
# print("Kalman-Filter abgeschlossen.")
# print(f"Datei gespeichert unter: {output_csv}")