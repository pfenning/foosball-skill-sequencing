
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


TARGET_COLUMNS: tuple[str, ...] = (
    "ball_x_mm",
    "ball_y_mm",
    "bar_3_b_y_trans_mm",
    "bar_3_b_angle_combined_unwrapped_deg",
    "bar_5_b_y_trans_mm",
    "bar_5_b_angle_combined_unwrapped_deg",
    "bar_2_b_y_trans_mm",
    "bar_2_b_angle_combined_unwrapped_deg",
    "bar_1_b_y_trans_mm",
    "bar_1_b_angle_combined_unwrapped_deg",
)

# Spalten, die im Output bevorzugt vorne stehen sollen, falls vorhanden
META_COLUMNS_PREFERRED: tuple[str, ...] = (
    "frame_idx",
    "chunk_id",
    "index_in_chunk",
    "ts_cam_ns",
    "delta_cam_ns",
)


@dataclass(frozen=True)
class KalmanParams:
    eta: float = 10000.0
    var: float = 0.01


@dataclass(frozen=True)
class SavGolParams:
    window_length: int = 21
    polyorder: int = 3


def _read_csv_auto(csv_path: Path) -> pd.DataFrame:
    """
    Liest CSV robust ein.
    Unterstützt automatische Separator-Erkennung sowie Fallbacks.
    """
    csv_path = Path(csv_path)

    try:
        df = pd.read_csv(csv_path, sep=None, engine="python")
    except Exception:
        try:
            df = pd.read_csv(csv_path, sep=",", decimal=".", engine="python")
        except Exception:
            df = pd.read_csv(csv_path, sep=";", decimal=",", engine="python")

    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def _to_numeric_series(s: pd.Series) -> pd.Series:
    """
    Konvertiert eine Serie robust nach float.
    """
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)

    return pd.to_numeric(
        s.astype(str).str.replace(",", ".", regex=False).str.strip(),
        errors="coerce",
    )


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Fehlende Spalten in Input-CSV: {missing}\n"
            f"Vorhandene Spalten: {list(df.columns)}"
        )


def _sanitize_window_length(n: int, requested_window: int, polyorder: int) -> int:
    """
    Macht das SavGol-Fenster gültig:
    - ungerade
    - <= n
    - > polyorder
    """
    if n <= polyorder:
        raise ValueError(
            f"Zu wenige Datenpunkte für SavGol: n={n}, polyorder={polyorder}"
        )

    window = min(requested_window, n)

    if window % 2 == 0:
        window -= 1

    min_valid = polyorder + 2
    if min_valid % 2 == 0:
        min_valid += 1

    if window < min_valid:
        window = min_valid

    if window > n:
        window = n if n % 2 == 1 else n - 1

    if window <= polyorder:
        raise ValueError(
            f"Ungültiges SavGol-Fenster: window={window}, polyorder={polyorder}, n={n}"
        )

    return window


def _compute_dt_seconds(
    delta_cam_ns: np.ndarray,
    fallback_dt_s: float = 1.0 / 250.0,
) -> np.ndarray:
    """
    Wandelt delta_cam_ns in Sekunden um.
    Nicht-finite oder nicht-positive Werte werden auf fallback gesetzt.
    """
    dt_s = np.asarray(delta_cam_ns, dtype=float) * 1e-9
    invalid = ~np.isfinite(dt_s) | (dt_s <= 0.0)
    dt_s[invalid] = fallback_dt_s
    return dt_s


def _run_kalman_filter_1d(
    measurements: np.ndarray,
    delta_cam_ns: np.ndarray,
    kalman_params: KalmanParams,
    fallback_dt_s: float = 1.0 / 250.0,
) -> np.ndarray:
    """
    Führt den externen Kalman-Filter 1D aus.

    Logik gemäß test_KF_SavGol.py:
    - KalmanFilter(num_obs=1, num_envs=1, device="cpu")
    - eta / var setzen
    - pro Zeitschritt:
        predict()
        nur bei gültiger Messung -> correct(z)

    Fehlende Messwerte werden damit ausschließlich über predict() überbrückt.
    """
    import torch
    from external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter

    z_np = np.asarray(measurements, dtype=float)
    dt_s = _compute_dt_seconds(delta_cam_ns, fallback_dt_s=fallback_dt_s)

    kf = KalmanFilter(num_obs=1, num_envs=1, device="cpu")
    kf.eta = kf.eye.clone() * kalman_params.eta
    kf.var = (torch.eye(1) * kalman_params.var).unsqueeze(0)

    filtered = np.full(len(z_np), np.nan, dtype=float)
    initialized = False

    for i in range(len(z_np)):
        dt = float(dt_s[i])
        kf.stm[:, 0, 1] = dt

        # Initialisierung erst bei erster gültiger Messung
        if not initialized:
            if np.isfinite(z_np[i]):
                kf.state[0, 0] = float(z_np[i])
                kf.state[0, 1] = 0.0
                initialized = True

            filtered[i] = float(kf.state[0, 0].item()) if initialized else np.nan
            continue

        kf.predict()

        if np.isfinite(z_np[i]):
            z = torch.tensor([[z_np[i]]], dtype=torch.float32)
            kf.correct(z)

        filtered[i] = float(kf.state[0, 0].item())

    return filtered


def _apply_savgol(signal_1d: np.ndarray, sg_params: SavGolParams) -> np.ndarray:
    """
    Wendet Savitzky-Golay auf das Kalman-Positionssignal an.
    """
    x = np.asarray(signal_1d, dtype=float)

    if np.all(~np.isfinite(x)):
        return np.full_like(x, np.nan)

    # Für SavGol müssen NaNs vorher lokal ersetzt werden
    valid = np.isfinite(x)
    if not np.all(valid):
        idx = np.arange(len(x))
        x = np.interp(idx, idx[valid], x[valid])

    window = _sanitize_window_length(
        n=len(x),
        requested_window=sg_params.window_length,
        polyorder=sg_params.polyorder,
    )

    return savgol_filter(
        x,
        window_length=window,
        polyorder=sg_params.polyorder,
    )


def _differentiate_backward(signal_1d: np.ndarray, dt_s: np.ndarray) -> np.ndarray:
    """
    Diskrete Ableitung strikt als Rückwärtsdifferenz:

        y_dot[i] = (y[i] - y[i-1]) / dt[i]

    Für i = 0 wird keine Sonderbehandlung vorgenommen;
    der Wert ist dort nicht definiert und bleibt NaN.

    Ebenso werden Werte zu NaN gesetzt, wenn:
    - dt[i] nicht endlich ist
    - dt[i] <= 0 ist
    - signal_1d[i] oder signal_1d[i-1] nicht endlich ist
    """
    x = np.asarray(signal_1d, dtype=float)
    dt = np.asarray(dt_s, dtype=float)

    if len(x) == 0:
        return np.array([], dtype=float)

    deriv = np.full(len(x), np.nan, dtype=float)

    for i in range(1, len(x)):
        if not np.isfinite(dt[i]) or dt[i] <= 0.0:
            continue
        if not np.isfinite(x[i]) or not np.isfinite(x[i - 1]):
            continue

        deriv[i] = (x[i] - x[i - 1]) / dt[i]

    return deriv


def _build_output_path(input_csv: Path) -> Path:
    name = input_csv.name
    suffix_old = "_state_space_EXTENDED_UNFILTERED.csv"

    if not name.endswith(suffix_old):
        raise ValueError(
            f"Input-Datei muss auf '{suffix_old}' enden, bekommen: {name}"
        )

    out_name = name.replace(
        "_state_space_EXTENDED_UNFILTERED.csv",
        "_state_space_FILTERED.csv",
    )
    return input_csv.with_name(out_name)




def _apply_ball_position_cutoff_after_threshold(
    df_out: pd.DataFrame,
    threshold_mm: float = 617.0,
) -> pd.DataFrame:
    """
    Sobald ball_x_mm_unfiltered erstmals den threshold überschreitet,
    werden ab diesem Index bis zum Ende nur die Ballpositions-Ausgabespalten
    auf NaN gesetzt. Alle anderen Spalten bleiben unverändert.
    """
    trigger_col = "ball_x_mm_unfiltered"

    if trigger_col not in df_out.columns:
        return df_out

    trigger = _to_numeric_series(df_out[trigger_col]).to_numpy(dtype=float)
    exceed_idx = np.where(np.isfinite(trigger) & (trigger > threshold_mm))[0]

    if len(exceed_idx) == 0:
        return df_out

    start_idx = int(exceed_idx[0])

    cols_to_nan = [
        "ball_x_mm_unfiltered",
        "ball_x_mm_kf",
        "ball_x_mm_filtered",
        "ball_x_mm_vel",
        "ball_x_mm_acc",
        "ball_y_mm_unfiltered",
        "ball_y_mm_kf",
        "ball_y_mm_filtered",
        "ball_y_mm_vel",
        "ball_y_mm_acc",
    ]

    existing_cols = [c for c in cols_to_nan if c in df_out.columns]
    if existing_cols:
        df_out.loc[start_idx:, existing_cols] = np.nan

    return df_out

def _drop_unwanted_raw_pixel_columns(df_out: pd.DataFrame) -> pd.DataFrame:
    """
    Entfernt rohe Pixel-Spalten des Balles, wrapped-Winkel und der Translationen aus der finalen Output-CSV.
    Es werden nur tatsächlich vorhandene Spalten entfernt.
    """
    cols_to_drop = [
        # Ball roh in Pixeln
        "ball_x_c",
        "ball_y_c",

        # Translationen roh in Pixeln
        "bar_3_b_angle_combined_deg",
        "bar_5_b_angle_combined_deg",
        "bar_2_b_angle_combined_deg",
        "bar_1_b_angle_combined_deg",
        "bar_3_b_y_trans_px",
        "bar_5_b_y_trans_px",
        "bar_2_b_y_trans_px",
        "bar_1_b_y_trans_px",
    ]

    existing_cols = [c for c in cols_to_drop if c in df_out.columns]
    if existing_cols:
        df_out = df_out.drop(columns=existing_cols)

    return df_out


def _order_output_columns(df_out: pd.DataFrame) -> pd.DataFrame:
    """
    Ordnet die Output-Spalten sinnvoll:
    1) bevorzugte Metadaten
    2) sonstige nicht-gefilterte Restspalten
    3) pro Zielspalte:
       _unfiltered, _kf, _filtered, _vel, _acc
    """
    preferred_meta = [c for c in META_COLUMNS_PREFERRED if c in df_out.columns]

    filtered_group_cols: list[str] = []
    for col in TARGET_COLUMNS:
        filtered_group_cols.extend(
            [
                f"{col}_unfiltered",
                f"{col}_kf",
                f"{col}_filtered",
                f"{col}_vel",
                f"{col}_acc",
            ]
        )

    filtered_group_cols = [c for c in filtered_group_cols if c in df_out.columns]

    excluded = set(preferred_meta) | set(filtered_group_cols)
    other_cols = [c for c in df_out.columns if c not in excluded]

    ordered_cols = preferred_meta + other_cols + filtered_group_cols
    return df_out.loc[:, ordered_cols]


def filter_state_space_csv(
    input_csv: str | Path,
    kalman_eta: float = 10000.0,
    kalman_var: float = 0.01,
    savgol_window_length: int = 21,
    savgol_polyorder: int = 3,
    output_csv: str | Path | None = None,
) -> Path:
    """
    Hauptfunktion:
    - lädt <run-id>_state_space_EXTENDED_UNFILTERED.csv
    - filtert definierte Zielgrößen mit Kalman + SavGol
    - berechnet vel / acc
    - speichert als <run-id>_state_space_FILTERED.csv
    """
    input_csv = Path(input_csv).resolve()
    df = _read_csv_auto(input_csv)

    _validate_columns(df, ("delta_cam_ns", *TARGET_COLUMNS))

    # Arbeitskopie
    df_work = df.copy()

    # benötigte Spalten numerisch konvertieren
    for col in ("delta_cam_ns", *TARGET_COLUMNS):
        df_work[col] = _to_numeric_series(df_work[col])

    kalman_params = KalmanParams(
        eta=float(kalman_eta),
        var=float(kalman_var),
    )
    sg_params = SavGolParams(
        window_length=int(savgol_window_length),
        polyorder=int(savgol_polyorder),
    )

    dt_s = _compute_dt_seconds(df_work["delta_cam_ns"].to_numpy(dtype=float))

    # Output beginnt als Kopie der Originaldatei
    df_out = df_work.copy()

    # Original-Zielspalten aus Output entfernen, damit das Ergebnis sauber bleibt.
    # Die Rohwerte werden explizit als *_unfiltered wieder angelegt.
    df_out = df_out.drop(columns=[c for c in TARGET_COLUMNS if c in df_out.columns])

    for col in TARGET_COLUMNS:
        raw = df_work[col].to_numpy(dtype=float)

        kf_pos = _run_kalman_filter_1d(
            measurements=raw,
            delta_cam_ns=df_work["delta_cam_ns"].to_numpy(dtype=float),
            kalman_params=kalman_params,
        )

        smooth_pos = _apply_savgol(kf_pos, sg_params)
        vel = _differentiate_backward(smooth_pos, dt_s)
        acc = _differentiate_backward(vel, dt_s)

        df_out[f"{col}_unfiltered"] = raw
        df_out[f"{col}_kf"] = kf_pos
        df_out[f"{col}_filtered"] = smooth_pos
        df_out[f"{col}_vel"] = vel
        df_out[f"{col}_acc"] = acc

    # Ballposition ab erstem Überschreiten des Schwellwertes maskieren
    df_out = _apply_ball_position_cutoff_after_threshold(
        df_out=df_out,
        threshold_mm=617.0,
    )

    # Spaltenreihenfolge aufräumen, Unerwünschte rohe Pixel-Spalten aus der finalen CSV entfernen
    df_out = _drop_unwanted_raw_pixel_columns(df_out)
    df_out = _order_output_columns(df_out)

    out_path = Path(output_csv).resolve() if output_csv is not None else _build_output_path(input_csv)

    # Ausgabe als Standard-CSV
    df_out.to_csv(out_path, sep=",", decimal=".", index=False)
    return out_path

# from __future__ import annotations
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Iterable
#
# import numpy as np
# import pandas as pd
# # import torch
# from scipy.signal import savgol_filter
#
# # from src.external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter
#
#
# TARGET_COLUMNS: tuple[str, ...] = (
#     "ball_x_mm",
#     "ball_y_mm",
#     "bar_3_b_y_trans_mm",
#     "bar_3_b_angle_combined_unwrapped_deg",
#     "bar_5_b_y_trans_mm",
#     "bar_5_b_angle_combined_unwrapped_deg",
#     "bar_2_b_y_trans_mm",
#     "bar_2_b_angle_combined_unwrapped_deg",
#     "bar_1_b_y_trans_mm",
#     "bar_1_b_angle_combined_unwrapped_deg",
# )
#
# META_COLUMNS_PREFERRED: tuple[str, ...] = (
#     "frame_idx",
#     "chunk_id",
#     "index_in_chunk",
#     "ts_cam_ns",
#     "delta_cam_ns",
# )
#
#
# @dataclass(frozen=True)
# class KalmanParams:
#     eta: float = 10000.0
#     var: float = 0.01
#
#
# @dataclass(frozen=True)
# class SavGolParams:
#     window_length: int = 21
#     polyorder: int = 3
#
#
# def _read_csv_auto(csv_path: Path) -> pd.DataFrame:
#     csv_path = Path(csv_path)
#
#     try:
#         df = pd.read_csv(csv_path, sep=None, engine="python")
#     except Exception:
#         df = pd.read_csv(csv_path, sep=";", decimal=",", engine="python")
#
#     df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
#     return df
#
#
# def _to_numeric_series(s: pd.Series) -> pd.Series:
#     if pd.api.types.is_numeric_dtype(s):
#         return s.astype(float)
#
#     return pd.to_numeric(
#         s.astype(str).str.replace(",", ".", regex=False).str.strip(),
#         errors="coerce",
#     )
#
#
# def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
#     missing = [c for c in required if c not in df.columns]
#     if missing:
#         raise ValueError(
#             f"Fehlende Spalten in Input-CSV: {missing}\n"
#             f"Vorhandene Spalten: {list(df.columns)}"
#         )
#
#
# def _sanitize_window_length(n: int, requested_window: int, polyorder: int) -> int:
#     if n <= polyorder:
#         raise ValueError(
#             f"Zu wenige Datenpunkte für SavGol: n={n}, polyorder={polyorder}"
#         )
#
#     window = min(requested_window, n)
#
#     if window % 2 == 0:
#         window -= 1
#
#     min_valid = polyorder + 2
#     if min_valid % 2 == 0:
#         min_valid += 1
#
#     if window < min_valid:
#         window = min_valid
#
#     if window > n:
#         window = n if n % 2 == 1 else n - 1
#
#     if window <= polyorder:
#         raise ValueError(
#             f"Ungültiges SavGol-Fenster: window={window}, polyorder={polyorder}, n={n}"
#         )
#
#     return window
#
#
# def _compute_dt_seconds(delta_cam_ns: np.ndarray, fallback_dt_s: float = 1.0 / 250.0) -> np.ndarray:
#     dt_s = np.asarray(delta_cam_ns, dtype=float) * 1e-9
#     invalid = ~np.isfinite(dt_s) | (dt_s <= 0.0)
#     dt_s[invalid] = fallback_dt_s
#     return dt_s
#
#
# def _run_kalman_filter_1d(
#     measurements: np.ndarray,
#     delta_cam_ns: np.ndarray,
#     kalman_params: KalmanParams,
#     fallback_dt_s: float = 1.0 / 250.0,
# ) -> np.ndarray:
#     import torch
#     from external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import KalmanFilter
#     """
#     Eng an test_KF_SavGol.py:
#     - KalmanFilter(num_obs=1, num_envs=1, device="cpu")
#     - eta / var setzen
#     - pro Sample:
#         predict()
#         nur bei gültiger Messung -> correct(z)
#     - fehlende Werte werden damit über predict() getragen
#     """
#     z_np = np.asarray(measurements, dtype=float)
#     dt_s = _compute_dt_seconds(delta_cam_ns, fallback_dt_s=fallback_dt_s)
#
#     kf = KalmanFilter(num_obs=1, num_envs=1, device="cpu")
#     kf.eta = kf.eye.clone() * kalman_params.eta
#     kf.var = (torch.eye(1) * kalman_params.var).unsqueeze(0)
#
#     filtered = np.full(len(z_np), np.nan, dtype=float)
#
#     initialized = False
#
#     for i in range(len(z_np)):
#         dt = float(dt_s[i])
#         kf.stm[:, 0, 1] = dt
#
#         if not initialized:
#             if np.isfinite(z_np[i]):
#                 kf.state[0, 0] = float(z_np[i])
#                 kf.state[0, 1] = 0.0
#                 initialized = True
#             filtered[i] = (
#                 float(kf.state[0, 0].item()) if initialized else np.nan
#             )
#             continue
#
#         kf.predict()
#
#         if np.isfinite(z_np[i]):
#             z = torch.tensor([[z_np[i]]], dtype=torch.float32)
#             kf.correct(z)
#
#         filtered[i] = float(kf.state[0, 0].item())
#
#     return filtered
#
#
# def _apply_savgol(signal_1d: np.ndarray, sg_params: SavGolParams) -> np.ndarray:
#     x = np.asarray(signal_1d, dtype=float)
#
#     if np.all(~np.isfinite(x)):
#         return np.full_like(x, np.nan)
#
#     valid = np.isfinite(x)
#     if not np.all(valid):
#         idx = np.arange(len(x))
#         x = np.interp(idx, idx[valid], x[valid])
#
#     window = _sanitize_window_length(
#         n=len(x),
#         requested_window=sg_params.window_length,
#         polyorder=sg_params.polyorder,
#     )
#
#     return savgol_filter(
#         x,
#         window_length=window,
#         polyorder=sg_params.polyorder,
#     )
#
#
# def _differentiate(signal_1d: np.ndarray, dt_s: np.ndarray) -> np.ndarray:
#     x = np.asarray(signal_1d, dtype=float)
#     dt = np.asarray(dt_s, dtype=float)
#
#     if len(x) == 0:
#         return np.array([], dtype=float)
#
#     deriv = np.full(len(x), np.nan, dtype=float)
#
#     if len(x) == 1:
#         deriv[0] = 0.0
#         return deriv
#
#     deriv[0] = (x[1] - x[0]) / dt[1]
#
#     for i in range(1, len(x) - 1):
#         dt_sum = dt[i] + dt[i + 1]
#         if dt_sum <= 0.0:
#             deriv[i] = np.nan
#         else:
#             deriv[i] = (x[i + 1] - x[i - 1]) / dt_sum
#
#     deriv[-1] = (x[-1] - x[-2]) / dt[-1]
#     return deriv
#
#
# def _build_output_path(input_csv: Path) -> Path:
#     name = input_csv.name
#     suffix_old = "_state_space_EXTENDED_UNFILTERED.csv"
#
#     if not name.endswith(suffix_old):
#         raise ValueError(
#             f"Input-Datei muss auf '{suffix_old}' enden, bekommen: {name}"
#         )
#
#     out_name = name.replace(
#         "_state_space_EXTENDED_UNFILTERED.csv",
#         "_state_space_FILTERED.csv",
#     )
#     return input_csv.with_name(out_name)
#
#
# def _apply_ball_x_cutoff(
#     df_out: pd.DataFrame,
#     threshold_mm: float = 617.0,
# ) -> pd.DataFrame:
#     """
#     Sobald ball_x_mm_unfiltered > threshold_mm ist, werden ab diesem Index
#     die Ball-Ausgabespalten auf NaN gesetzt.
#
#     Es wird absichtlich die unfiltrierte Ball-x-Spalte als Trigger verwendet,
#     damit die Abschneidung nicht von der Filterung selbst abhängt.
#     """
#     trigger_col = "ball_x_mm_unfiltered"
#
#     if trigger_col not in df_out.columns:
#         return df_out
#
#     trigger = _to_numeric_series(df_out[trigger_col]).to_numpy(dtype=float)
#     exceed_idx = np.where(np.isfinite(trigger) & (trigger > threshold_mm))[0]
#
#     if len(exceed_idx) == 0:
#         return df_out
#
#     start_idx = int(exceed_idx[0])
#
#     cols_to_nan = [
#         "ball_x_mm_kf",
#         "ball_x_mm",
#         "ball_x_mm_vel",
#         "ball_x_mm_acc",
#         "ball_y_mm_kf",
#         "ball_y_mm",
#         "ball_y_mm_vel",
#         "ball_y_mm_acc",
#     ]
#
#     existing_cols = [c for c in cols_to_nan if c in df_out.columns]
#     if existing_cols:
#         df_out.loc[start_idx:, existing_cols] = np.nan
#
#     return df_out
#
# def filter_state_space_csv(
#     input_csv: str | Path,
#     kalman_eta: float = 10000.0,
#     kalman_var: float = 0.01,
#     savgol_window_length: int = 21,
#     savgol_polyorder: int = 3,
#     output_csv: str | Path | None = None,
# ) -> Path:
#     input_csv = Path(input_csv).resolve()
#     df = _read_csv_auto(input_csv)
#
#     _validate_columns(df, ("delta_cam_ns", *TARGET_COLUMNS))
#
#     df_out = df.copy()
#
#     for col in ("delta_cam_ns", *TARGET_COLUMNS):
#         df_out[col] = _to_numeric_series(df_out[col])
#
#     kalman_params = KalmanParams(
#         eta=float(kalman_eta),
#         var=float(kalman_var),
#     )
#     sg_params = SavGolParams(
#         window_length=int(savgol_window_length),
#         polyorder=int(savgol_polyorder),
#     )
#
#     dt_s = _compute_dt_seconds(df_out["delta_cam_ns"].to_numpy(dtype=float))
#
#     for col in TARGET_COLUMNS:
#         raw = df_out[col].to_numpy(dtype=float)
#
#         kf_pos = _run_kalman_filter_1d(
#             measurements=raw,
#             delta_cam_ns=df_out["delta_cam_ns"].to_numpy(dtype=float),
#             kalman_params=kalman_params,
#         )
#
#         smooth_pos = _apply_savgol(kf_pos, sg_params)
#         vel = _differentiate(smooth_pos, dt_s)
#         acc = _differentiate(vel, dt_s)
#
#         # Originalwerte sichern
#         df_out[f"{col}_unfiltered"] = raw
#
#         # Kalman-Zwischenergebnis separat ablegen
#         df_out[f"{col}_kf"] = kf_pos
#
#         # Finales gefiltertes Signal unter dem ORIGINALNAMEN zurückschreiben
#         df_out[col] = smooth_pos
#
#         # Ableitungen ergänzen
#         df_out[f"{col}_vel"] = vel
#         df_out[f"{col}_acc"] = acc
#
#     # Ball ab Überschreiten des x-Schwellenwertes maskieren
#     df_out = _apply_ball_x_cutoff(
#         df_out=df_out,
#         threshold_mm=617.0,
#     )
#
#     out_path = Path(output_csv).resolve() if output_csv is not None else _build_output_path(input_csv)
#
#     df_out.to_csv(out_path, sep=";", decimal=",", index=False)
#     return out_path