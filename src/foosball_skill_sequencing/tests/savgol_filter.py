import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from pathlib import Path

# ============================================================
# 1) Pfade
# ============================================================
# skill_name = "tic_tac"
# run_id = "2026-02-12_17-52-34"
skill_name = "jet_center"
run_id = "2026-02-12_17-20-20"

INPUT_CSV = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test" / "Mappe1.csv"
OUTPUT_DIR = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_LENGTH = 21  # muss ungerade sein
WINDOW_LENGTH_BALL = 9
POLYORDER = 3

output_name_csv = f"rod2_savgol_{WINDOW_LENGTH}_comparison_with_ball_velocity.csv"
output_name_png = f"rod2_savgol_{WINDOW_LENGTH}_comparison_ball.png"

OUTPUT_CSV = OUTPUT_DIR / output_name_csv
OUTPUT_PLOT = OUTPUT_DIR / output_name_png

# ============================================================
# 2) Einstellungen
# ============================================================
ROD_SIGNAL_COLUMN = "angle_combined_unwrapped_deg"
BALL_X_COLUMN = "ball_x_mm"
BALL_Y_COLUMN = "ball_y_mm"
DELTA_COLUMN = "delta_cam_ns"

OPTIONAL_COLUMNS = [
    "frame_idx",
    "ts_cam_ns",
    "delta_cam_ns",
    "y_trans_mm",
    "ball_x_mm",
    "ball_y_mm"
]

# ============================================================
# 3) CSV laden
# ============================================================
df = pd.read_csv(INPUT_CSV, sep=None, engine="python", decimal=",")

required_cols = [DELTA_COLUMN, ROD_SIGNAL_COLUMN, BALL_X_COLUMN, BALL_Y_COLUMN]
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Spalte fehlt in CSV: {col}")

for col in required_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# nur für Zeitbasis: delta muss gültig und positiv sein
df_valid = df.copy()
df_valid = df_valid.dropna(subset=[DELTA_COLUMN]).copy()
df_valid = df_valid[df_valid[DELTA_COLUMN] > 0].copy()
df_valid = df_valid.reset_index(drop=False)  # alte Indizes sichern

delta_ns = df_valid[DELTA_COLUMN].to_numpy()
delta_s = delta_ns * 1e-9

# ============================================================
# 4) Zeitachse aus delta_cam_ns aufbauen
# ============================================================
time_s = np.zeros(len(delta_s), dtype=float)
time_s[1:] = np.cumsum(delta_s[1:])
df_valid["time_s"] = time_s

# ============================================================
# 5) rod2-Signal verarbeiten
# ============================================================
rod_signal = df_valid[ROD_SIGNAL_COLUMN].to_numpy()

if np.isnan(rod_signal).any():
    raise ValueError(
        f"{ROD_SIGNAL_COLUMN} enthält NaNs. Für rod2 bitte zunächst bereinigen."
    )

if len(rod_signal) < WINDOW_LENGTH:
    raise ValueError(
        f"Zu wenige Datenpunkte ({len(rod_signal)}) für WINDOW_LENGTH={WINDOW_LENGTH}."
    )

if WINDOW_LENGTH % 2 == 0:
    raise ValueError("WINDOW_LENGTH muss ungerade sein.")

if POLYORDER >= WINDOW_LENGTH:
    raise ValueError("POLYORDER muss kleiner als WINDOW_LENGTH sein.")

rod_filtered = savgol_filter(
    rod_signal,
    window_length=WINDOW_LENGTH,
    polyorder=POLYORDER
)

rod_vel_original = np.gradient(rod_signal, time_s)
rod_acc_original = np.gradient(rod_vel_original, time_s)

rod_vel_filtered = np.gradient(rod_filtered, time_s)
rod_acc_filtered = np.gradient(rod_vel_filtered, time_s)

# ============================================================
# 6) Ball x/y: Savitzky-Golay + Geschwindigkeiten
# ============================================================
ball_x = df_valid[BALL_X_COLUMN].to_numpy()
ball_y = df_valid[BALL_Y_COLUMN].to_numpy()

# Ausgabearrays in voller Länge
ball_x_filtered = np.full(len(df_valid), np.nan, dtype=float)
ball_y_filtered = np.full(len(df_valid), np.nan, dtype=float)

ball_vel_x = np.full(len(df_valid), np.nan, dtype=float)
ball_vel_y = np.full(len(df_valid), np.nan, dtype=float)
ball_speed = np.full(len(df_valid), np.nan, dtype=float)

# nur Punkte verwenden, bei denen x und y gleichzeitig gültig sind
valid_ball_mask = np.isfinite(ball_x) & np.isfinite(ball_y)

if valid_ball_mask.sum() >= WINDOW_LENGTH:
    valid_idx = np.where(valid_ball_mask)[0]

    ball_x_valid = ball_x[valid_idx]
    ball_y_valid = ball_y[valid_idx]
    time_valid = time_s[valid_idx]

    # Savitzky-Golay-Glättung auf beiden Achsen
    ball_x_filtered_valid = savgol_filter(
        ball_x_valid,
        window_length=WINDOW_LENGTH_BALL,
        polyorder=POLYORDER
    )
    ball_y_filtered_valid = savgol_filter(
        ball_y_valid,
        window_length=WINDOW_LENGTH_BALL,
        polyorder=POLYORDER
    )

    # Geschwindigkeitskomponenten
    ball_vel_x_valid = np.gradient(ball_x_filtered_valid, time_valid)
    ball_vel_y_valid = np.gradient(ball_y_filtered_valid, time_valid)

    # Betrag der physikalischen Geschwindigkeit
    ball_speed_valid = np.sqrt(ball_vel_x_valid ** 2 + ball_vel_y_valid ** 2)

    # zurück in volle Länge schreiben
    ball_x_filtered[valid_idx] = ball_x_filtered_valid
    ball_y_filtered[valid_idx] = ball_y_filtered_valid
    ball_vel_x[valid_idx] = ball_vel_x_valid
    ball_vel_y[valid_idx] = ball_vel_y_valid
    ball_speed[valid_idx] = ball_speed_valid

elif valid_ball_mask.sum() >= 2:
    # Fallback ohne SavGol, falls zu wenige gültige Punkte vorhanden sind
    valid_idx = np.where(valid_ball_mask)[0]

    ball_x_valid = ball_x[valid_idx]
    ball_y_valid = ball_y[valid_idx]
    time_valid = time_s[valid_idx]

    ball_vel_x_valid = np.gradient(ball_x_valid, time_valid)
    ball_vel_y_valid = np.gradient(ball_y_valid, time_valid)
    ball_speed_valid = np.sqrt(ball_vel_x_valid ** 2 + ball_vel_y_valid ** 2)

    ball_x_filtered[valid_idx] = ball_x_valid
    ball_y_filtered[valid_idx] = ball_y_valid
    ball_vel_x[valid_idx] = ball_vel_x_valid
    ball_vel_y[valid_idx] = ball_vel_y_valid
    ball_speed[valid_idx] = ball_speed_valid

# ============================================================
# 7) Output-CSV erzeugen
# ============================================================
output_cols = []
for col in OPTIONAL_COLUMNS:
    if col in df_valid.columns:
        output_cols.append(col)

out_df = df_valid[output_cols].copy()
out_df["time_s"] = time_s

# rod2
out_df["rod2_original_deg"] = rod_signal
out_df["rod2_savgol_deg"] = rod_filtered
out_df["rod2_residual_deg"] = rod_signal - rod_filtered

out_df["rod2_original_vel_deg_s"] = rod_vel_original
out_df["rod2_savgol_vel_deg_s"] = rod_vel_filtered

out_df["rod2_original_acc_deg_s2"] = rod_acc_original
out_df["rod2_savgol_acc_deg_s2"] = rod_acc_filtered

# Ballpositionen
out_df["ball_x_mm"] = ball_x
out_df["ball_y_mm"] = ball_y

# geglättete Ballpositionen
out_df["ball_x_mm_savgol"] = ball_x_filtered
out_df["ball_y_mm_savgol"] = ball_y_filtered

# 1) Geschwindigkeit nur in x-Richtung
out_df["ball_vel_x_mm_s"] = ball_vel_x

# 2) Geschwindigkeit nur in y-Richtung
out_df["ball_vel_y_mm_s"] = ball_vel_y

# 3) physikalische Ballgeschwindigkeit
out_df["ball_speed_mm_s"] = ball_speed

out_df.to_csv(OUTPUT_CSV, index=False)
print(f"CSV gespeichert unter: {OUTPUT_CSV}")

# ============================================================
# 8) Plot erzeugen: rod2 Original als Punkte, Filter als Linie
# ============================================================
plt.figure(figsize=(14, 6))

plt.scatter(
    time_s,
    rod_signal,
    label="Originaltrajektorie rod2",
    color="#0072B2",
    s=10,
    alpha=0.6
)

plt.plot(
    time_s,
    rod_filtered,
    label=f"Savitzky–Golay rod2 (Fenster={WINDOW_LENGTH}, Grad={POLYORDER})",
    color="#E69F00",
    linewidth=2.0
)

plt.xlabel("Zeit [s]")
plt.ylabel("Winkel [deg]")
plt.title("Vergleich Originaltrajektorie vs. Savitzky–Golay-Filter (rod2)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PLOT, dpi=300)
plt.show()

print(f"Plot gespeichert unter: {OUTPUT_PLOT}")
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.signal import savgol_filter
# from pathlib import Path
#
# # ============================================================
# # 1) Pfade
# # ============================================================
# # skill_name = "tic_tac"
# # run_id = "2026-02-12_17-52-34"
# skill_name = "jet_center"
# run_id = "2026-02-12_17-20-20"
#
# INPUT_CSV = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test" / "Mappe1.csv"
# OUTPUT_DIR = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test"
# OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
#
# WINDOW_LENGTH = 21   # ungerade
# POLYORDER = 3
#
# output_name_csv = f"rod2_savgol_{WINDOW_LENGTH}_comparison_with_derivatives_ball.csv"
# output_name_png = f"rod2_savgol_{WINDOW_LENGTH}_comparison_ball.png"
#
# OUTPUT_CSV = OUTPUT_DIR / output_name_csv
# OUTPUT_PLOT = OUTPUT_DIR / output_name_png
#
# # ============================================================
# # 2) Einstellungen
# # ============================================================
# ROD_SIGNAL_COLUMN = "angle_combined_unwrapped_deg"
# BALL_X_COLUMN = "ball_x_mm"
# BALL_Y_COLUMN = "ball_y_mm"
# DELTA_COLUMN = "delta_cam_ns"
#
# OPTIONAL_COLUMNS = [
#     "frame_idx",
#     "ts_cam_ns",
#     "delta_cam_ns",
#     "y_trans_mm",
#     "ball_x_mm",
#     "ball_y_mm"
# ]
#
# # ============================================================
# # 3) CSV laden
# # ============================================================
# df = pd.read_csv(INPUT_CSV, sep=None, engine="python", decimal=",")
#
# required_cols = [DELTA_COLUMN, ROD_SIGNAL_COLUMN]
# for col in required_cols:
#     if col not in df.columns:
#         raise ValueError(f"Spalte fehlt in CSV: {col}")
#
# # numerisch konvertieren
# for col in [DELTA_COLUMN, ROD_SIGNAL_COLUMN]:
#     df[col] = pd.to_numeric(df[col], errors="coerce")
#
# if BALL_X_COLUMN in df.columns:
#     df[BALL_X_COLUMN] = pd.to_numeric(df[BALL_X_COLUMN], errors="coerce")
# else:
#     raise ValueError(f"Spalte fehlt in CSV: {BALL_X_COLUMN}")
#
# # nur für Zeitbasis: delta muss gültig sein
# df_valid = df.copy()
# df_valid = df_valid.dropna(subset=[DELTA_COLUMN]).copy()
# df_valid = df_valid[df_valid[DELTA_COLUMN] > 0].copy()
# df_valid = df_valid.reset_index(drop=False)  # alte Indizes sichern
#
# delta_ns = df_valid[DELTA_COLUMN].to_numpy()
# delta_s = delta_ns * 1e-9
#
# # ============================================================
# # 4) Zeitachse aus delta_cam_ns aufbauen
# # ============================================================
# time_s = np.zeros(len(delta_s), dtype=float)
# time_s[1:] = np.cumsum(delta_s[1:])
#
# df_valid["time_s"] = time_s
#
# # ============================================================
# # 5) rod2-Signal verarbeiten
# # ============================================================
# rod_signal = df_valid[ROD_SIGNAL_COLUMN].to_numpy()
#
# if np.isnan(rod_signal).any():
#     raise ValueError(
#         f"{ROD_SIGNAL_COLUMN} enthält NaNs. Für rod2 bitte zunächst bereinigen."
#     )
#
# if len(rod_signal) < WINDOW_LENGTH:
#     raise ValueError(
#         f"Zu wenige Datenpunkte ({len(rod_signal)}) für WINDOW_LENGTH={WINDOW_LENGTH}."
#     )
#
# if WINDOW_LENGTH % 2 == 0:
#     raise ValueError("WINDOW_LENGTH muss ungerade sein.")
#
# if POLYORDER >= WINDOW_LENGTH:
#     raise ValueError("POLYORDER muss kleiner als WINDOW_LENGTH sein.")
#
# rod_filtered = savgol_filter(
#     rod_signal,
#     window_length=WINDOW_LENGTH,
#     polyorder=POLYORDER
# )
#
# rod_vel_original = np.gradient(rod_signal, time_s)
# rod_acc_original = np.gradient(rod_vel_original, time_s)
#
# rod_vel_filtered = np.gradient(rod_filtered, time_s)
# rod_acc_filtered = np.gradient(rod_vel_filtered, time_s)
#
# # ============================================================
# # 6) Ball x: Geschwindigkeit und Beschleunigung mit NaN-Handling
# # ============================================================
# ball_x = df_valid[BALL_X_COLUMN].to_numpy()
#
# # Ausgabearrays in voller Länge
# ball_vel_x = np.full(len(df_valid), np.nan, dtype=float)
# ball_acc_x = np.full(len(df_valid), np.nan, dtype=float)
#
# # Nur gültige Ballwerte verwenden
# valid_ball_mask = np.isfinite(ball_x)
#
# if valid_ball_mask.sum() >= 2:
#     valid_idx = np.where(valid_ball_mask)[0]
#     ball_x_valid = ball_x[valid_idx]
#     time_valid = time_s[valid_idx]
#
#     # Geschwindigkeit nur auf gültigen Ballpunkten
#     ball_vel_valid = np.gradient(ball_x_valid, time_valid)
#
#     # Beschleunigung nur auf gültigen Ballpunkten
#     if len(ball_x_valid) >= 3:
#         ball_acc_valid = np.gradient(ball_vel_valid, time_valid)
#     else:
#         ball_acc_valid = np.full(len(ball_vel_valid), np.nan, dtype=float)
#
#     # zurück in Gesamtlänge schreiben
#     ball_vel_x[valid_idx] = ball_vel_valid
#     ball_acc_x[valid_idx] = ball_acc_valid
#
# # ============================================================
# # 7) Output-CSV erzeugen
# # ============================================================
# output_cols = []
# for col in OPTIONAL_COLUMNS:
#     if col in df_valid.columns:
#         output_cols.append(col)
#
# out_df = df_valid[output_cols].copy()
# out_df["time_s"] = time_s
#
# # rod2
# out_df["rod2_original_deg"] = rod_signal
# out_df["rod2_savgol_deg"] = rod_filtered
# out_df["rod2_residual_deg"] = rod_signal - rod_filtered
#
# out_df["rod2_original_vel_deg_s"] = rod_vel_original
# out_df["rod2_savgol_vel_deg_s"] = rod_vel_filtered
#
# out_df["rod2_original_acc_deg_s2"] = rod_acc_original
# out_df["rod2_savgol_acc_deg_s2"] = rod_acc_filtered
#
# # Ball
# out_df["ball_x_mm"] = ball_x
# out_df["ball_vel_x_c_s"] = ball_vel_x
# out_df["ball_acc_x_c_s2"] = ball_acc_x
#
# out_df.to_csv(OUTPUT_CSV, index=False)
#
# print(f"CSV gespeichert unter: {OUTPUT_CSV}")
#
# # ============================================================
# # 8) Plot erzeugen: rod2 Original als Punkte, Filter als Linie
# # ============================================================
# plt.figure(figsize=(14, 6))
#
# plt.scatter(
#     time_s,
#     rod_signal,
#     label="Originaltrajektorie rod2",
#     color="#0072B2",
#     s=10,
#     alpha=0.6
# )
#
# plt.plot(
#     time_s,
#     rod_filtered,
#     label=f"Savitzky–Golay rod2 (Fenster={WINDOW_LENGTH}, Grad={POLYORDER})",
#     color="#E69F00",
#     linewidth=2.0
# )
#
# plt.xlabel("Zeit [s]")
# plt.ylabel("Winkel [deg]")
# plt.title("Vergleich Originaltrajektorie vs. Savitzky–Golay-Filter (rod2)")
# plt.grid(True, alpha=0.3)
# plt.legend()
# plt.tight_layout()
# plt.savefig(OUTPUT_PLOT, dpi=300)
# plt.show()
#
# print(f"Plot gespeichert unter: {OUTPUT_PLOT}")
#
# # import numpy as np
# # import pandas as pd
# # import matplotlib.pyplot as plt
# # from scipy.signal import savgol_filter
# # from pathlib import Path
# #
# # # ============================================================
# # # 1) Pfade
# # # ============================================================
# # # skill_name = "tic_tac"
# # # run_id = "2026-02-12_17-52-34"
# # skill_name = "jet_center"
# # run_id = "2026-02-12_17-20-20"
# #
# # INPUT_CSV = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test" / "Mappe1.csv"
# # OUTPUT_DIR = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test"
# # OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
# #
# # WINDOW_LENGTH = 39   # ungerade
# # POLYORDER = 3
# #
# # output_name_csv = "rod2_savgol_" + str(WINDOW_LENGTH) + "_comparison_with_derivatives.csv"
# # output_name_png = "rod2_savgol_" + str(WINDOW_LENGTH) + "_comparison.png"
# #
# # OUTPUT_CSV = OUTPUT_DIR / output_name_csv
# # OUTPUT_PLOT = OUTPUT_DIR / output_name_png
# #
# # # ============================================================
# # # 2) Einstellungen
# # # ============================================================
# # # SIGNAL_COLUMN = "angle_combined_unwrapped_deg"
# # # SIGNAL_COLUMN = "rod2_angle_combined_unwrapped_deg"
# # SIGNAL_COLUMN = "ball_x_c"
# # DELTA_COLUMN = "delta_cam_ns"
# #
# #
# #
# # OPTIONAL_COLUMNS = ["frame_idx", "ts_cam_ns", "delta_cam_ns", "y_trans_mm", "ball_x_c"]
# #
# # # ============================================================
# # # 3) CSV laden
# # # ============================================================
# # df = pd.read_csv(INPUT_CSV, sep=None, engine="python", decimal=",")
# #
# # required_cols = [SIGNAL_COLUMN, DELTA_COLUMN]
# # for col in required_cols:
# #     if col not in df.columns:
# #         raise ValueError(f"Spalte fehlt in CSV: {col}")
# #
# # df[SIGNAL_COLUMN] = pd.to_numeric(df[SIGNAL_COLUMN], errors="coerce")
# # df[DELTA_COLUMN] = pd.to_numeric(df[DELTA_COLUMN], errors="coerce")
# #
# # # nur gültige Zeilen behalten
# # df_valid = df.dropna(subset=[SIGNAL_COLUMN, DELTA_COLUMN]).copy()
# #
# # # nur positive delta-Zeiten zulassen
# # df_valid = df_valid[df_valid[DELTA_COLUMN] > 0].copy()
# #
# # signal = df_valid[SIGNAL_COLUMN].to_numpy()
# # delta_ns = df_valid[DELTA_COLUMN].to_numpy()
# # delta_s = delta_ns * 1e-9
# #
# # if len(signal) < WINDOW_LENGTH:
# #     raise ValueError(
# #         f"Zu wenige Datenpunkte ({len(signal)}) für WINDOW_LENGTH={WINDOW_LENGTH}."
# #     )
# #
# # if WINDOW_LENGTH % 2 == 0:
# #     raise ValueError("WINDOW_LENGTH muss ungerade sein.")
# #
# # if POLYORDER >= WINDOW_LENGTH:
# #     raise ValueError("POLYORDER muss kleiner als WINDOW_LENGTH sein.")
# #
# # # ============================================================
# # # 4) Zeitachse aus delta_cam_ns aufbauen
# # # ============================================================
# # # Start bei 0 s
# # time_s = np.zeros(len(delta_s), dtype=float)
# # time_s[1:] = np.cumsum(delta_s[1:])
# #
# # # ============================================================
# # # 5) Savitzky-Golay-Filter anwenden
# # # ============================================================
# # signal_filtered = savgol_filter(
# #     signal,
# #     window_length=WINDOW_LENGTH,
# #     polyorder=POLYORDER
# # )
# #
# # # ============================================================
# # # 6) Geschwindigkeit und Beschleunigung berechnen
# # # ============================================================
# # # numerische Ableitungen mit echter Zeitachse
# # vel_original = np.gradient(signal, time_s)
# # acc_original = np.gradient(vel_original, time_s)
# #
# # vel_filtered = np.gradient(signal_filtered, time_s)
# # acc_filtered = np.gradient(vel_filtered, time_s)
# #
# # vel_ball =np.gradient(signal, time_s)
# # acc_ball =
# #
# # # alternativ wäre auch möglich:
# # # vel_filtered = savgol_filter(signal, WINDOW_LENGTH, POLYORDER, deriv=1, delta=np.median(delta_s))
# # # acc_filtered = savgol_filter(signal, WINDOW_LENGTH, POLYORDER, deriv=2, delta=np.median(delta_s))
# # # Aber wegen variabler delta_cam_ns ist np.gradient(time_s) hier sauberer.
# #
# # # ============================================================
# # # 7) Output-CSV erzeugen
# # # ============================================================
# # output_cols = []
# # for col in OPTIONAL_COLUMNS:
# #     if col in df_valid.columns:
# #         output_cols.append(col)
# #
# # out_df = df_valid[output_cols].copy()
# # out_df["time_s"] = time_s
# #
# # out_df["rod2_original_deg"] = signal
# # out_df["rod2_savgol_deg"] = signal_filtered
# # out_df["rod2_residual_deg"] = signal - signal_filtered
# #
# # out_df["rod2_original_vel_deg_s"] = vel_original
# # out_df["rod2_savgol_vel_deg_s"] = vel_filtered
# #
# # out_df["rod2_original_acc_deg_s2"] = acc_original
# # out_df["rod2_savgol_acc_deg_s2"] = acc_filtered
# #
# # out_df["ball_vel_x_c"] =
# # out_df["ball_acc_y_c"] =
# #
# # out_df.to_csv(OUTPUT_CSV, index=False)
# #
# # print(f"CSV gespeichert unter: {OUTPUT_CSV}")
# #
# # # ============================================================
# # # 8) Plot erzeugen: Original als Punkte, Filter als Linie
# # # ============================================================
# # plt.figure(figsize=(14, 6))
# #
# # plt.scatter(
# #     time_s,
# #     signal,
# #     label="Originaltrajektorie",
# #     color="#0072B2",
# #     s=10,
# #     alpha=0.6
# # )
# #
# # plt.plot(
# #     time_s,
# #     signal_filtered,
# #     label=f"Savitzky–Golay (Fenster={WINDOW_LENGTH}, Grad={POLYORDER})",
# #     color="#E69F00",
# #     linewidth=2.0
# # )
# #
# # plt.xlabel("Zeit [s]")
# # plt.ylabel("Winkel [deg]")
# # plt.title("Vergleich Originaltrajektorie vs. Savitzky–Golay-Filter (rod2)")
# # plt.grid(True, alpha=0.3)
# # plt.legend()
# # plt.tight_layout()
# # plt.savefig(OUTPUT_PLOT, dpi=300)
# # plt.show()
# #
# # print(f"Plot gespeichert unter: {OUTPUT_PLOT}")