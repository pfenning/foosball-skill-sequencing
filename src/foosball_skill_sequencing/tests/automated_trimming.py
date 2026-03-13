import pandas as pd
import numpy as np
import os
import ruptures as rpt
from scipy.spatial.distance import cdist

# --- KONFIGURATION (HARDCODED) ---
INPUT_FILE = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_19-14-21\yolo_detection_results.csv"
OUTPUT_DIR = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_19-14-21"
# WINDOW_SIZE = 5  # Glättung für Rauschen
THRESHOLD_PERCENT = 0.05  # 5% der max. Energie als Start/Stopp-Kriterium


# --- KONFIGURATION ---

TEMPLATE_FILE = r"C:/Pfad/zu/einer/perfekten_referenz.csv"  # Für DTW Methode

ROD_PREFIXES = ["Keeper_W", "Offense_B", "Mid_B", "Defense_B", "Keeper_B"]
BUFFER = 5  # Sicherheits-Frames


def get_rod_data(df):
    prefix = next((p for p in ROD_PREFIXES if f"{p}_y_trans_corr_mm" in df.columns), None)
    if not prefix: return None, None, None

    t = df['ts_cam_ns'].values / 1e9
    dt = np.diff(t, prepend=t[0])
    dt[dt == 0] = 0.01  # Division durch Null verhindern

    v_trans = np.gradient(df[f"{prefix}_y_trans_corr_mm"].values) / dt
    v_rot = np.gradient(df[f"{prefix}_angle_combined_corr_unwrapped_deg"].values) / dt

    # Kombiniertes Signal (Normalisiert für CPD/DTW)
    combined = np.sqrt(v_trans ** 2 + v_rot ** 2)
    return combined, v_trans, v_rot


def method_threshold(signal, threshold_ratio=0.05):
    limit = np.max(np.abs(signal)) * threshold_ratio
    active = np.where(np.abs(signal) > limit)[0]
    return (active[0], active[-1]) if len(active) > 0 else (0, 0)


def method_kinetic(v, omega, threshold_ratio=0.05):
    energy = 0.5 * v ** 2 + 0.5 * omega ** 2
    limit = np.max(energy) * threshold_ratio
    active = np.where(energy > limit)[0]
    return (active[0], active[-1]) if len(active) > 0 else (0, 0)


def method_cpd(signal):
    # PELT Algorithmus sucht nach statistischen Brüchen
    algo = rpt.Pelt(model="rbf").fit(signal.reshape(-1, 1))
    # pen=10 ist ein Startwert, bei zu vielen Segmenten erhöhen
    result = algo.predict(pen=10)
    # Wir nehmen das erste und letzte signifikante Segment
    if len(result) > 2:
        return result[0], result[-2]
    return 0, len(signal)


def method_dtw_simple(signal, template_signal):
    # Vereinfachtes Subsequence Matching via gleitendem Fenster
    m = len(template_signal)
    distances = []
    for i in range(len(signal) - m):
        window = signal[i:i + m]
        dist = np.linalg.norm(window - template_signal)
        distances.append(dist)
    start = np.argmin(distances)
    return start, start + m


def run_comparison():
    df = pd.read_csv(INPUT_FILE)
    signal, v, omega = get_rod_data(df)

    # # Template für DTW laden (Erste 100 Frames der Referenz)
    # df_temp = pd.read_csv(TEMPLATE_FILE)
    # template_sig, _, _ = get_rod_data(df_temp)
    # template_sig = template_sig[50:150]  # Beispielhaft den Kern-Skill ausschneiden

    results = []

    # 1. Thresholding
    s1, e1 = method_threshold(signal)
    results.append(["Threshold_Velocity", s1, e1])

    # 2. Kinetic Energy
    s2, e2 = method_kinetic(v, omega)
    results.append(["Kinetic_Energy", s2, e2])

    # 3. Change Point Detection
    s3, e3 = method_cpd(signal)
    results.append(["CPD_Pelt", s3, e3])

    # # 4. DTW Alignment
    # s4, e4 = method_dtw_simple(signal, template_sig)
    # results.append(["DTW_Alignment", s4, e4])

    # In DataFrame umwandeln und speichern
    res_df = pd.DataFrame(results, columns=["Method", "Start_Idx", "End_Idx"])
    res_df["Filename"] = os.path.basename(INPUT_FILE)

    # Frame-IDs zuordnen
    res_df["Start_Frame"] = res_df["Start_Idx"].apply(lambda x: df.iloc[x]["frame_idx"] if x < len(df) else 0)
    res_df["End_Frame"] = res_df["End_Idx"].apply(lambda x: df.iloc[x]["frame_idx"] if x < len(df) else 0)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, f"comparison_{os.path.basename(INPUT_FILE)}")
    res_df.to_csv(out_path, index=False)
    print(f"Vergleich gespeichert in: {out_path}")


if __name__ == "__main__":
    run_comparison()