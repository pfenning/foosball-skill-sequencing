import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

from src.external.Robust_NDPs_IsaacSim.utilities.models.low_level_controllers.dmps.discrete import DiscreteDMP as ExistingDMP

# ============================================================
# 2) Pfade manuell anpassen
# ============================================================
INPUT_CSV = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\state_space_FILTERED.csv"
OUTPUT_DIR = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\derived\session_2026-02-12\skill_legacy\skill_021\2026-02-12_19-14-21\DMP_tryout"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CSV laden
# ============================================================
df = pd.read_csv(INPUT_CSV, sep=";", decimal=",")

signal_col = "rod_1_angle_combined_unwrapped_deg_kf"
if signal_col not in df.columns:
    raise ValueError(f"Spalte '{signal_col}' nicht gefunden.")

y_demo = df[signal_col].to_numpy(dtype=np.float32)

if len(y_demo) < 5:
    raise ValueError("Trajektorie zu kurz.")

# konstantes dt als erster Test
dt = 1.0 / 250.0
steps = len(y_demo) - 1
t = np.arange(len(y_demo), dtype=np.float32) * dt

# Start-/Zielzustand aus Demonstration
y0 = float(y_demo[0])
g = float(y_demo[-1])

# numerische Anfangsgeschwindigkeit
# dy0 = float((y_demo[1] - y_demo[0]) / dt)

dy = (y_demo[1:] - y_demo[:-1]) / dt
# dy = torch.from_numpy(np.concatenate((dy, dy[-1:])))
dy = torch.from_numpy(np.concatenate((dy[0:1], dy)))


ddy = (dy[1:] - dy[:-1]) / dt
# ddy = torch.from_numpy(np.concatenate((ddy, ddy[-1:])))
ddy = torch.from_numpy(np.concatenate((ddy[0:1], ddy)))
# ============================================================
# DMP-Konfiguration für dein vorhandenes Framework
# ============================================================
# kernel:
# Hier musst du ggf. den exakten Klassennamen aus eurer basis_functions.py einsetzen.
# Häufige Kandidaten wären z. B.:
#   "GaussianBasisFunction"
#   "GaussianRBF"
#
# Wenn hier ein NameError kommt, ist nur dieser String falsch.

params = {
    "dt": dt,
    "rbfs": {
        "numRBFs": 300,
        "kernel": "gaussian"
    },
    "gains": {
        "scale": 5.0,
        "fixed": True
    },
    "tau": {
        "scale": 1,
        "fixed": True
    },
    "weight_scale": 1.0
}


# ============================================================
# DMP instanziieren
# ============================================================
dmp = ExistingDMP(
    params,
    actions_num=1,
    num_seqs=1
)

# auf CPU setzen
# dmp = dmp.to("cpu")
dmp.fit_to_trajectory(torch.from_numpy(y_demo)[:,None], dy[:,None], ddy[:,None], dt=dt)

# ============================================================
# DMP integrieren
# ============================================================
y_rollout, dy_rollout = dmp.integrate2(steps)

# Shape typischerweise: [T, num_seqs, dof]
y_rollout = y_rollout.detach().cpu().numpy().squeeze()
dy_rollout = dy_rollout.detach().cpu().numpy().squeeze()

# Länge angleichen
min_len = min(len(y_demo), len(y_rollout))
y_demo = y_demo[:min_len]
y_rollout = y_rollout[:min_len]
dy_rollout = dy_rollout[:min_len]
t = t[:min_len]


# ============================================================
# Ergebnis speichern
# ============================================================
df_out = pd.DataFrame({
    "t_s": t,
    "rod_1_angle_combined_unwrapped_deg_kf": y_demo,
    "rod_1_angle_dmp_rollout_deg": y_rollout,
    "rod_1_angle_dmp_velocity": dy_rollout,
    "abs_error_deg": np.abs(y_demo - y_rollout),
})

csv_out = os.path.join(OUTPUT_DIR, "rod1_angle_dmp_rollout.csv")
df_out.to_csv(csv_out, sep=";", decimal=",", index=False)

plt.figure(figsize=(10, 5))
plt.plot(t, y_demo, label="KF-Signal")
plt.plot(t, y_rollout, "--", label="DMP-Rollout")
plt.xlabel("Zeit [s]")
plt.ylabel("Winkel [deg]")
plt.title("Vorhandenes DMP-Framework auf rod_1_angle_combined_unwrapped_deg_kf")
plt.grid(True)
plt.legend()
plt.tight_layout()

plot_out = os.path.join(OUTPUT_DIR, "rod1_angle_dmp_rollout.png")
plt.savefig(plot_out, dpi=200)
plt.close()

print("DMP-Test erfolgreich abgeschlossen.")
print("CSV:", csv_out)
print("Plot:", plot_out)