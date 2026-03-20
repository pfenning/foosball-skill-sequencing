import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.fft import rfft, rfftfreq
from scipy.signal import detrend
from pathlib import Path

# ============================================================
# 1) Pfade
# ============================================================
skill_name = "tic_tac"
run_id = "2026-02-12_17-52-34"
# skill_name = "jet_center"
# run_id = "2026-02-12_17-20-20"

INPUT_CSV = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test" / "Mappe1.csv"
OUTPUT_DIR = Path("D:/tests/Frequenzanalyse") / skill_name / run_id / "frequenz_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_FULL_PATH = OUTPUT_DIR / "frequency_all_rods_full.png"
PLOT_20HZ_PATH = OUTPUT_DIR / "frequency_all_rods_0_20Hz.png"
OUTPUT_SPECTRUM_CSV = OUTPUT_DIR / "frequency_spectra_all_rods.csv"

# ============================================================
# 2) Feste Spaltennamen
# ============================================================
DELTA_COLUMN = "delta_cam_ns"

ROD_COLUMNS = [
    "rod0_angle_combined_unwrapped_deg",
    "rod1_angle_combined_unwrapped_deg",
    "rod2_angle_combined_unwrapped_deg",
    "rod3_angle_combined_unwrapped_deg",
    "rod4_angle_combined_unwrapped_deg",
]

# ============================================================
# 3) Frequenzbereiche für farbige Hinterlegung
# ============================================================
FREQUENCY_BANDS = [
    (0, 5, "lightblue", "0–5 Hz"),
    (5, 20, "lightgreen", "5–20 Hz"),
    (20, 50, "moccasin", "20–50 Hz"),
    (50, 125, "mistyrose", "50–125 Hz"),
]

# ============================================================
# 4) CSV laden
# ============================================================
df = pd.read_csv(INPUT_CSV, sep=None, engine="python", decimal=",")

# numerisch konvertieren
for col in [DELTA_COLUMN] + ROD_COLUMNS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    else:
        raise ValueError(f"Spalte fehlt in CSV: {col}")

# ============================================================
# 5) Samplingrate bestimmen
# ============================================================
dt_array_ns = df[DELTA_COLUMN].dropna().to_numpy()
dt_array_ns = dt_array_ns[dt_array_ns > 0]

if len(dt_array_ns) == 0:
    raise ValueError("delta_cam_ns enthält keine gültigen positiven Werte.")

dt = np.median(dt_array_ns) * 1e-9
fs = 1.0 / dt
f_nyquist = fs / 2.0

print(f"Mittlere/robuste Abtastzeit dt = {dt:.6f} s")
print(f"Samplingrate fs = {fs:.2f} Hz")
print(f"Nyquist-Frequenz = {f_nyquist:.2f} Hz")

# ============================================================
# 6) Spektren berechnen
# ============================================================
spectra = {}
frequency_axis = None

for col in ROD_COLUMNS:
    signal = df[col].dropna().to_numpy()

    if len(signal) < 8:
        print(f"Spalte {col} übersprungen: zu wenige Werte.")
        continue

    # lineares Detrending
    signal_detrended = detrend(signal, type="linear")

    N = len(signal_detrended)
    window = np.hanning(N)
    signal_windowed = signal_detrended * window

    fft_values = rfft(signal_windowed)
    frequencies = rfftfreq(N, d=dt)

    amplitudes = (2.0 / np.sum(window)) * np.abs(fft_values)
    if len(amplitudes) > 0:
        amplitudes[0] /= 2.0

    spectra[col] = {
        "frequencies": frequencies,
        "amplitudes": amplitudes
    }

    if frequency_axis is None:
        frequency_axis = frequencies

if len(spectra) == 0:
    raise ValueError("Es konnten keine Spektren berechnet werden.")

# ============================================================
# 7) Gemeinsame CSV mit allen Spektren speichern
# ============================================================
min_len = min(len(spec["amplitudes"]) for spec in spectra.values())

out_df = pd.DataFrame({
    "frequency_Hz": frequency_axis[:min_len]
})

for col, spec in spectra.items():
    out_df[col] = spec["amplitudes"][:min_len]

out_df.to_csv(OUTPUT_SPECTRUM_CSV, index=False)
print(f"Spektren gespeichert unter: {OUTPUT_SPECTRUM_CSV}")

# ============================================================
# 8) Plotfunktion
# ============================================================
COLOR_PALETTE = [
    "#0072B2",  # blau
    "#E69F00",  # orange
    "#000000",  # türkis
    "#CC79A7",  # violett
    "#D55E00",  # rot-orange (nicht problematisch)
]

def plot_all_rods(spectra_dict, x_max, save_path, title):
    plt.figure(figsize=(14, 7))

    # Hintergrundbänder
    used_labels = set()
    for f0, f1, color, label in FREQUENCY_BANDS:
        left = max(f0, 0)
        right = min(f1, x_max)
        if right > left:
            band_label = label if label not in used_labels else None
            plt.axvspan(left, right, color=color, alpha=0.18, label=band_label)
            used_labels.add(label)

    # Linien der Stangen
    for i, (col, spec) in enumerate(spectra_dict.items()):
        freqs = spec["frequencies"][:min_len]
        amps = spec["amplitudes"][:min_len]
        mask = freqs <= x_max

        color = COLOR_PALETTE[i % len(COLOR_PALETTE)]

        plt.plot(
            freqs[mask],
            amps[mask],
            linewidth=1.6,
            label=col,
            color=color
        )

    plt.xlabel("Frequenz [Hz]")
    plt.ylabel("Amplitude")
    plt.title(title)
    plt.xlim(0, x_max)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="upper right", ncol=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# ============================================================
# 9) Plot 1: bis zur Nyquist-Frequenz
# ============================================================
plot_all_rods(
    spectra_dict=spectra,
    x_max=f_nyquist,
    save_path=PLOT_FULL_PATH,
    title="Frequenzspektren aller Rotationssignale bis zur Nyquist-Frequenz"
)

# ============================================================
# 10) Plot 2: bis 20 Hz
# ============================================================
plot_all_rods(
    spectra_dict=spectra,
    x_max=20,
    save_path=PLOT_20HZ_PATH,
    title="Frequenzspektren aller Rotationssignale bis 20 Hz"
)

print(f"Plot gespeichert: {PLOT_FULL_PATH}")
print(f"Plot gespeichert: {PLOT_20HZ_PATH}")

# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# from scipy.fft import rfft, rfftfreq
#
# # ============================================================
# # 1) Pfade
# # ============================================================
# skill_name = "tic_tac"
# # skill_name = "jet_center"
# run_id = "2026-02-12_17-52-34"
# INPUT_CSV = "D:\\tests\\Frequenzanalyse\\" + skill_name +"\\"+ run_id + "\\frequenz_test\\Mappe1.csv"
# OUTPUT_CSV = "D:\\tests\\Frequenzanalyse\\" + skill_name +"\\"+ run_id + "\\frequenz_test\\" + "frequency_spectrum_MR.csv"
# PLOT_PATH = "D:\\tests\\Frequenzanalyse\\" + skill_name +"\\"+ run_id + "\\frequenz_test\\" + "frequency_plot_MR.png"
#
# # # ============================================================
# # # 2) CSV laden
# # # ============================================================
# # df = pd.read_csv(INPUT_CSV, sep=";", decimal=",")
#
# # ============================================================
# # 3) Signal auswählen
# # ============================================================
# # Beispiel: Winkel oder Translation
# # SIGNAL_COLUMN = "angle_combined_unwrapped_deg"
# SIGNAL_COLUMN = "RAUSCHEN"
# TIME_COLUMN = "delta_cam_ns"   # anpassen!
#
# # mögliche Werte:
# # "s"  -> Sekunden
# # "ms" -> Millisekunden
# # "ns" -> Nanosekunden
# TIME_UNIT = "ns"
#
# # Optional: maximale Frequenz im Plot
# MAX_PLOT_FREQ =  125  # Hz
#
# # ============================================================
# # 3) CSV laden
# # ============================================================
# df = pd.read_csv(INPUT_CSV, sep=";", decimal=",")
#
# # numerisch erzwingen
# df[SIGNAL_COLUMN] = pd.to_numeric(df[SIGNAL_COLUMN], errors="coerce")
# df[TIME_COLUMN] = pd.to_numeric(df[TIME_COLUMN], errors="coerce")
#
# # NaNs entfernen
# df = df[[TIME_COLUMN, SIGNAL_COLUMN]].dropna().copy()
#
# time_raw = df[TIME_COLUMN].to_numpy()
# signal = df[SIGNAL_COLUMN].to_numpy()
#
# # ============================================================
# # 4) Zeiteinheit in Sekunden umrechnen
# # ============================================================
# if TIME_UNIT == "ns":
#     time_s = time_raw * 1e-9
# elif TIME_UNIT == "ms":
#     time_s = time_raw * 1e-3
# elif TIME_UNIT == "s":
#     time_s = time_raw.astype(float)
# else:
#     raise ValueError("TIME_UNIT muss 's', 'ms' oder 'ns' sein.")
# #
# # # Zeit bei 0 starten lassen
# # time_s = time_s - time_s[0]
# #
# # # ============================================================
# # # 5) Samplingrate bestimmen
# # # ============================================================
# # dt_array = np.diff(time_s)
# #
# # # Schutz gegen fehlerhafte oder doppelte Zeitstempel
# # dt_array = dt_array[dt_array > 0]
# #
# # if len(dt_array) == 0:
# #     raise ValueError("Keine gültigen Zeitdifferenzen gefunden.")
# #
# # dt = np.mean(dt_array)
# # fs = 1.0 / dt
#
# dt_array = time_s.astype(float)
# dt = np.median(dt_array)
# fs = 1.0 / dt
#
# print(f"Mittlere Abtastzeit dt = {dt:.6f} s")
# print(f"Samplingrate fs = {fs:.2f} Hz")
# print(f"Nyquist-Frequenz = {fs/2:.2f} Hz")
#
# # ============================================================
# # 6) Signal vorbereiten
# # ============================================================
# signal_detrended = signal - np.mean(signal)
# N = len(signal_detrended)
#
# if N < 4:
#     raise ValueError("Zu wenige Datenpunkte für FFT.")
#
# # optionales Fenster gegen Leakage
# window = np.hanning(N)
# signal_windowed = signal_detrended * window
#
# # ============================================================
# # 7) FFT berechnen
# # ============================================================
# fft_values = rfft(signal_windowed)
# frequencies = rfftfreq(N, d=dt)
#
# # Amplitudenskalierung
# amplitudes = (2.0 / np.sum(window)) * np.abs(fft_values)
# amplitudes[0] = amplitudes[0] / 2.0  # DC-Komponente korrigieren
#
# # ============================================================
# # 8) Output-CSV speichern
# # ============================================================
# df_freq = pd.DataFrame({
#     "frequency_Hz": frequencies,
#     "amplitude": amplitudes
# })
# df_freq.to_csv(OUTPUT_CSV, index=False)
#
# print(f"Frequenzspektrum gespeichert: {OUTPUT_CSV}")
#
# # ============================================================
# # 9) Plot erzeugen
# # ============================================================
# mask_plot = frequencies <= MAX_PLOT_FREQ
#
# plt.figure(figsize=(10, 5))
# plt.plot(frequencies[mask_plot], amplitudes[mask_plot], linewidth=1.2)
# plt.xlabel("Frequenz [Hz]")
# plt.xlim(0, MAX_PLOT_FREQ)
# plt.ylabel("Amplitude")
# plt.title(f"Frequenzspektrum: {SIGNAL_COLUMN}")
# plt.grid(True)
# plt.tight_layout()
# plt.savefig(PLOT_PATH, dpi=300)
# plt.show()
#
# print(f"Plot gespeichert: {PLOT_PATH}")
#
# # ============================================================
# # 10) Dominante Frequenzen ausgeben
# # ============================================================
# # DC-Anteil ausschließen
# valid = frequencies > 0
# freqs_valid = frequencies[valid]
# amps_valid = amplitudes[valid]
#
# top_n = 10
# top_idx = np.argsort(amps_valid)[-top_n:][::-1]
#
# print("\nDominante Frequenzen:")
# for i in top_idx:
#     print(f"{freqs_valid[i]:8.3f} Hz | Amplitude {amps_valid[i]:.6f}")