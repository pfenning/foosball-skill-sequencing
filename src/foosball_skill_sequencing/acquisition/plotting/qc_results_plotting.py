from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import ScalarFormatter

from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir


def _disable_offset_and_scientific(ax: plt.Axes, *, axis: str = "y") -> None:
    """
    Deaktiviert Matplotlib Offset-Text (z.B. +1.159e2) und wissenschaftliche Notation.
    Stabil und reproduzierbar für Publikationsplots.
    """
    fmt = ScalarFormatter(useOffset=False)
    fmt.set_scientific(False)

    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.get_offset_text().set_visible(False)

    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.get_offset_text().set_visible(False)


def _maybe_enable_pycharm_sciview(enable: bool) -> None:
    if not enable:
        return

    in_pycharm = (
        os.environ.get("PYCHARM_HOSTED") == "1"
        or "PYCHARM_DISPLAY_PORT" in os.environ
        or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
    )

    import matplotlib
    if in_pycharm:
        matplotlib.use("module://backend_interagg", force=True)
    else:
        matplotlib.use("Agg", force=True)


@dataclass(frozen=True)
class LegacyPlotConfig:
    """
    Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
    """
    csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
    out_dir_rel: str = "metadata/plots/qc_like_legacy"
    save_png: bool = True
    save_pdf_multipage: bool = True
    show: bool = False
    show_in_pycharm_sciview: bool = False
    figsize: Tuple[float, float] = (10.0, 6.0)
    dpi: int = 160

    prefer_mm: bool = True

    # Labels
    label_angle_gray: str = "Gray corr (debug)"
    label_angle_gray_cut: str = "Gray cut corr (debug)"
    label_angle_final: str = "Final angle (legacy)"
    label_angle_final_wrapped: str = "Final angle (wrapped)"
    label_angle_final_unwrapped: str = "Final angle (unwrapped)"

    label_trans_corr: str = "Translation (y_trans, physikalisch)"

    # Neu: Standardmäßig unwrapped bevorzugen, wenn vorhanden
    prefer_unwrapped: bool = True

    # Neu: Wenn qc_results_* die benötigten Spalten nicht hat, fallback auf cv_logs
    fallback_to_cv_logs: bool = True

    # --- NEU: Fixe Plot-Reihenfolge (Positions-basiert; erlaubt doppelte Namen) ---
    # Gewünscht: plot 1 = bar_1, plot 2 = bar_3, plot 3 = bar_5, plot 4 = bar_2, plot 5 = bar_1
    plot_bar_order: Tuple[str, ...] = ("bar_1", "bar_3", "bar_5", "bar_2", "bar_1")

    # --- NEU: Fixe y-Limits der Translation (mm) pro Bar ---
    trans_ylim_mm_by_bar: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "bar_1": (-128.5, 128.5),
            "bar_2": (-192.5, 192.5),
            "bar_5": (-67.5, 67.5),
            "bar_3": (-126.0, 126.0),
        }
    )


_REQUIRED_QC_COLUMNS_MIN = {
    "rod_index",
    "frame_index_global",
    "y_trans_px",
    "y_trans_mm",
    "angle_combined_deg",
    "angle_gray_corr_deg",
    "angle_gray_cut_corr_deg",
}

_OPTIONAL_UNWRAPPED_COLS = {
    "angle_combined_unwrapped_deg",
    "angle_gray_corr_unwrapped_deg",
    "angle_gray_cut_corr_unwrapped_deg",
}


def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
    run_dir = Path(run_dir)

    layout = infer_layout_from_run_dir(run_dir)
    derived_dir = layout.derived.run_dir
    legacy_metadata_dir = run_dir / "metadata"

    name = csv_basename
    if name.endswith(".csv"):
        candidates = [
            derived_dir / name,
            layout.derived.qc_results_csv,
            legacy_metadata_dir / name,
            run_dir / name,
        ]
    else:
        candidates = [
            derived_dir / f"{name}.csv",
            derived_dir / name,
            layout.derived.qc_results_csv,
            legacy_metadata_dir / f"{name}.csv",
            legacy_metadata_dir / name,
            run_dir / f"{name}.csv",
            run_dir / name,
        ]

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    raise FileNotFoundError(
        "qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
    )


def _load_qc_df_from_qc_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = sorted(list(_REQUIRED_QC_COLUMNS_MIN - set(df.columns)))
    if missing:
        raise ValueError(
            f"Missing columns in {csv_path.name}: {missing}. "
            f"Expected at least: {sorted(_REQUIRED_QC_COLUMNS_MIN)}"
        )

    df["rod_index"] = df["rod_index"].astype(int)
    df["frame_index_global"] = df["frame_index_global"].astype(int)

    df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
    return df


def _load_qc_df_from_cv_logs(run_dir: Path) -> pd.DataFrame:
    """
    Baut ein DataFrame aus .../rod*_cv_log.csv Dateien.
    """
    layout = infer_layout_from_run_dir(run_dir)
    log_dir = layout.derived.rod_cv_logs_dir
    if not log_dir.exists():
        raise FileNotFoundError(f"cv_logs dir not found: {log_dir}")

    files = sorted(log_dir.glob("rod*_cv_log.csv"))
    if not files:
        raise FileNotFoundError(f"No rod*_cv_log.csv files found in: {log_dir}")

    dfs: List[pd.DataFrame] = []
    for f in files:
        d = pd.read_csv(f)

        needed = {
            "rod_index",
            "frame_idx",
            "y_trans_px",
            "y_trans_mm",
            "angle_combined_deg",
            "angle_gray_corr_deg",
            "angle_gray_cut_corr_deg",
        }
        miss = needed - set(d.columns)
        if miss:
            raise ValueError(f"cv_log file {f.name} missing columns: {sorted(miss)}")

        d = d.rename(columns={"frame_idx": "frame_index_global"})
        d["rod_index"] = d["rod_index"].astype(int)
        d["frame_index_global"] = d["frame_index_global"].astype(int)

        cols = [
            "rod_index",
            "frame_index_global",
            "y_trans_px",
            "y_trans_mm",
            "angle_combined_deg",
            "angle_gray_corr_deg",
            "angle_gray_cut_corr_deg",
        ]
        for c in _OPTIONAL_UNWRAPPED_COLS:
            if c in d.columns:
                cols.append(c)

        dfs.append(d[cols])

    df = pd.concat(dfs, axis=0, ignore_index=True)
    df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
    return df


def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
    y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
    y_px = df_rod["y_trans_px"].to_numpy(dtype=float)

    if prefer_mm and np.isfinite(y_mm).any():
        return y_mm, "Translation [mm]"
    else:
        return y_px, "Translation [px]"


def _choose_angle_series(
    df_rod: pd.DataFrame,
    *,
    prefer_unwrapped: bool,
) -> Tuple[np.ndarray, str]:
    if prefer_unwrapped and "angle_combined_unwrapped_deg" in df_rod.columns:
        return df_rod["angle_combined_unwrapped_deg"].to_numpy(dtype=float), "unwrapped"
    return df_rod["angle_combined_deg"].to_numpy(dtype=float), "wrapped"


def plot_qc_results_like_legacy(
    *,
    run_dir: Path,
    config: LegacyPlotConfig = LegacyPlotConfig(),
    rod_names: Optional[Dict[int, str]] = None,
) -> List[Path]:
    """
    Plottet pro rod_index einen QC-Plot (Translation + Angle), aber:
      - Translation-Achse in mm wird fix anhand config.trans_ylim_mm_by_bar gesetzt
      - Plot-Reihenfolge/Bar-Label wird positionsbasiert über config.plot_bar_order vergeben
        (damit bar_1 doppelt vorkommen kann)
    """
    run_dir = Path(run_dir)

    _maybe_enable_pycharm_sciview(config.show_in_pycharm_sciview)

    df: Optional[pd.DataFrame] = None
    qc_csv_path: Optional[Path] = None
    try:
        qc_csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
        df_try = _load_qc_df_from_qc_results(qc_csv_path)

        if (
            config.prefer_unwrapped
            and ("angle_combined_unwrapped_deg" not in df_try.columns)
            and config.fallback_to_cv_logs
        ):
            df = _load_qc_df_from_cv_logs(run_dir)
        else:
            df = df_try
    except Exception:
        if not config.fallback_to_cv_logs:
            raise
        df = _load_qc_df_from_cv_logs(run_dir)

    layout = infer_layout_from_run_dir(run_dir)
    out_dir = layout.derived.rod_cv_plots_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []

    pdf_path = out_dir / "qc_like_legacy.pdf"
    pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None

    try:
        rod_indices_sorted = sorted(df["rod_index"].unique().tolist())

        # positionsbasierte Zuordnung (plot 1..N)
        for pos, rod_index in enumerate(rod_indices_sorted):
            df_rod = df[df["rod_index"] == rod_index].copy()

            x = df_rod["frame_index_global"].to_numpy(dtype=int)

            angle_final, final_kind = _choose_angle_series(
                df_rod, prefer_unwrapped=config.prefer_unwrapped
            )

            trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)

            fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)

            # -------- bottom: angles --------
            if final_kind == "unwrapped":
                ax1.plot(x, angle_final, label=config.label_angle_final_unwrapped)
            else:
                ax1.plot(x, angle_final, label=config.label_angle_final_wrapped)

            ax1.set_ylabel("Angle [deg]")
            _disable_offset_and_scientific(ax1, axis="y")
            ax1.grid(True)
            ax1.legend()

            # -------- top: translation --------
            ax3.plot(x, trans, label=config.label_trans_corr)
            ax3.set_ylabel(trans_ylabel)
            _disable_offset_and_scientific(ax3, axis="y")

            # Fixe y-limits nur wenn mm geplottet wird
            # (wenn prefer_mm=True aber y_trans_mm nicht sinnvoll ist, wird ggf. px geplottet -> dann keine mm-limits)
            if config.prefer_mm and trans_ylabel.endswith("[mm]"):
                # Bar-Name nach gewünschter Reihenfolge (pos 0 -> plot 1)
                if pos < len(config.plot_bar_order):
                    bar_name = config.plot_bar_order[pos]
                else:
                    bar_name = f"rod{rod_index:02d}"

                if bar_name in config.trans_ylim_mm_by_bar:
                    y_min, y_max = config.trans_ylim_mm_by_bar[bar_name]
                    ax3.set_ylim(y_min, y_max)

            ax3.grid(True)
            ax3.legend()

            # -------- Titel / Labels --------
            # Bar-Label für Titel: positionsbasiert (damit bar_1 doppelt möglich ist)
            if pos < len(config.plot_bar_order):
                bar_label = config.plot_bar_order[pos]
            else:
                bar_label = f"rod{rod_index:02d}"

            # Optional: zusätzlich echtes rod_names mapping in Klammern (nur informativ)
            rod_suffix = ""
            if rod_names and rod_index in rod_names:
                rod_suffix = f" ({rod_names[rod_index]})"

            title_src = qc_csv_path.name if qc_csv_path is not None else "cv_logs"
            fig.suptitle(
                f"QC Results – {run_dir.name} – plot{pos+1:02d}: {bar_label}{rod_suffix}  [{title_src}]"
            )

            ax1.set_xlabel("frame_index_global")

            fig.tight_layout()

            if config.save_png:
                png_path = out_dir / f"{run_dir.name}__plot{pos+1:02d}__{bar_label}__rod{rod_index:02d}.png"
                fig.savefig(png_path)
                written.append(png_path)

            if pdf is not None:
                pdf.savefig(fig)

            if config.show and plt.get_backend().lower() not in {"agg"}:
                plt.show()

            plt.close(fig)

    finally:
        if pdf is not None:
            pdf.close()
            if config.save_pdf_multipage and pdf_path.exists():
                written.append(pdf_path)

    return written




# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple
#
# import numpy as np
# import pandas as pd
#
# import os
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages
# from matplotlib.ticker import ScalarFormatter
#
# from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir
#
#
# def _disable_offset_and_scientific(ax: plt.Axes, *, axis: str = "y") -> None:
#     """
#     Deaktiviert Matplotlib Offset-Text (z.B. +1.159e2) und wissenschaftliche Notation.
#     Stabil und reproduzierbar für Publikationsplots.
#     """
#     fmt = ScalarFormatter(useOffset=False)
#     fmt.set_scientific(False)
#
#     if axis in ("y", "both"):
#         ax.yaxis.set_major_formatter(fmt)
#         ax.yaxis.get_offset_text().set_visible(False)
#
#     if axis in ("x", "both"):
#         ax.xaxis.set_major_formatter(fmt)
#         ax.xaxis.get_offset_text().set_visible(False)
#
#
#
# def _maybe_enable_pycharm_sciview(enable: bool) -> None:
#     if not enable:
#         return
#
#     in_pycharm = (
#         os.environ.get("PYCHARM_HOSTED") == "1"
#         or "PYCHARM_DISPLAY_PORT" in os.environ
#         or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
#     )
#
#     import matplotlib
#     if in_pycharm:
#         matplotlib.use("module://backend_interagg", force=True)
#     else:
#         matplotlib.use("Agg", force=True)
#
#
# @dataclass(frozen=True)
# class LegacyPlotConfig:
#     """
#     Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
#     """
#     csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
#     out_dir_rel: str = "metadata/plots/qc_like_legacy"
#     save_png: bool = True
#     save_pdf_multipage: bool = True
#     show: bool = False
#     show_in_pycharm_sciview: bool = False
#     figsize: Tuple[float, float] = (10.0, 6.0)
#     dpi: int = 160
#
#     prefer_mm: bool = True
#
#     # Labels
#     label_angle_gray: str = "Gray corr (debug)"
#     label_angle_gray_cut: str = "Gray cut corr (debug)"
#     label_angle_final: str = "Final angle (legacy)"
#     label_angle_final_wrapped: str = "Final angle (wrapped)"
#     label_angle_final_unwrapped: str = "Final angle (unwrapped)"
#
#     label_trans_corr: str = "Translation (y_trans, physikalisch)"
#
#     # Neu: Standardmäßig unwrapped bevorzugen, wenn vorhanden
#     prefer_unwrapped: bool = True
#
#     # Neu: Wenn qc_results_* die benötigten Spalten nicht hat, fallback auf cv_logs
#     fallback_to_cv_logs: bool = True
#
#
# _REQUIRED_QC_COLUMNS_MIN = {
#     "rod_index",
#     "frame_index_global",
#     "y_trans_px",
#     "y_trans_mm",
#     "angle_combined_deg",
#     "angle_gray_corr_deg",
#     "angle_gray_cut_corr_deg",
# }
#
# # Optional (wenn vorhanden, wird automatisch verwendet)
# _OPTIONAL_UNWRAPPED_COLS = {
#     "angle_combined_unwrapped_deg",
#     "angle_gray_corr_unwrapped_deg",
#     "angle_gray_cut_corr_unwrapped_deg",
# }
#
#
# def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
#     run_dir = Path(run_dir)
#     # Neues Layout: QC-CSV liegt unter data/derived/.../<run-id>/qc_results_for_plotting.csv
#     # (wir akzeptieren weiterhin legacy Pfade für Rückwärtskompatibilität)
#     layout = infer_layout_from_run_dir(run_dir)
#     derived_dir = layout.derived.run_dir
#     legacy_metadata_dir = run_dir / "metadata"
#
#     name = csv_basename
#     if name.endswith(".csv"):
#         candidates = [
#             derived_dir / name,
#             layout.derived.qc_results_csv,
#             legacy_metadata_dir / name,
#             run_dir / name,
#         ]
#     else:
#         candidates = [
#             derived_dir / f"{name}.csv",
#             derived_dir / name,
#             layout.derived.qc_results_csv,
#             legacy_metadata_dir / f"{name}.csv",
#             legacy_metadata_dir / name,
#             run_dir / f"{name}.csv",
#             run_dir / name,
#         ]
#
#     for p in candidates:
#         if p.exists() and p.is_file():
#             return p
#
#     raise FileNotFoundError(
#         "qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
#     )
#
#
# def _load_qc_df_from_qc_results(csv_path: Path) -> pd.DataFrame:
#     df = pd.read_csv(csv_path)
#
#     missing = sorted(list(_REQUIRED_QC_COLUMNS_MIN - set(df.columns)))
#     if missing:
#         raise ValueError(
#             f"Missing columns in {csv_path.name}: {missing}. "
#             f"Expected at least: {sorted(_REQUIRED_QC_COLUMNS_MIN)}"
#         )
#
#     df["rod_index"] = df["rod_index"].astype(int)
#     df["frame_index_global"] = df["frame_index_global"].astype(int)
#
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#     return df
#
#
# def _load_qc_df_from_cv_logs(run_dir: Path) -> pd.DataFrame:
#     """
#     Baut ein DataFrame aus run_dir/metadata/cv_logs/rodXX_cv_log.csv Dateien.
#     Erwartet dort u.a.:
#       - frame_idx, rod_index, y_trans_px, y_trans_mm
#       - angle_combined_deg und angle_combined_unwrapped_deg (neu)
#       - angle_gray_corr_deg / angle_gray_cut_corr_deg (optional unwrapped ebenfalls)
#     """
#     layout = infer_layout_from_run_dir(run_dir)
#     log_dir = layout.derived.rod_cv_logs_dir
#     if not log_dir.exists():
#         raise FileNotFoundError(f"cv_logs dir not found: {log_dir}")
#
#     files = sorted(log_dir.glob("rod*_cv_log.csv"))
#     if not files:
#         raise FileNotFoundError(f"No rod*_cv_log.csv files found in: {log_dir}")
#
#     dfs: List[pd.DataFrame] = []
#     for f in files:
#         d = pd.read_csv(f)
#
#         # Minimal required for plotting
#         needed = {"rod_index", "frame_idx", "y_trans_px", "y_trans_mm", "angle_combined_deg", "angle_gray_corr_deg", "angle_gray_cut_corr_deg"}
#         miss = needed - set(d.columns)
#         if miss:
#             raise ValueError(f"cv_log file {f.name} missing columns: {sorted(miss)}")
#
#         # normalize column names to the qc_results schema
#         d = d.rename(columns={"frame_idx": "frame_index_global"})
#         d["rod_index"] = d["rod_index"].astype(int)
#         d["frame_index_global"] = d["frame_index_global"].astype(int)
#
#         # keep only relevant columns (keep unwrapped if present)
#         cols = [
#             "rod_index",
#             "frame_index_global",
#             "y_trans_px",
#             "y_trans_mm",
#             "angle_combined_deg",
#             "angle_gray_corr_deg",
#             "angle_gray_cut_corr_deg",
#         ]
#         for c in _OPTIONAL_UNWRAPPED_COLS:
#             if c in d.columns:
#                 cols.append(c)
#
#         dfs.append(d[cols])
#
#     df = pd.concat(dfs, axis=0, ignore_index=True)
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#     return df
#
#
# def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
#     y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
#     y_px = df_rod["y_trans_px"].to_numpy(dtype=float)
#
#     if prefer_mm and np.isfinite(y_mm).any():
#         return y_mm, "Translation [mm]"
#     else:
#         return y_px, "Translation [px]"
#
#
# def _choose_angle_series(
#     df_rod: pd.DataFrame,
#     *,
#     prefer_unwrapped: bool,
# ) -> Tuple[np.ndarray, str]:
#     """
#     Returns:
#       angle_final, label
#     """
#     if prefer_unwrapped and "angle_combined_unwrapped_deg" in df_rod.columns:
#         return df_rod["angle_combined_unwrapped_deg"].to_numpy(dtype=float), "unwrapped"
#     return df_rod["angle_combined_deg"].to_numpy(dtype=float), "wrapped"
#
#
# def plot_qc_results_like_legacy(
#     *,
#     run_dir: Path,
#     config: LegacyPlotConfig = LegacyPlotConfig(),
#     rod_names: Optional[Dict[int, str]] = None,
# ) -> List[Path]:
#     run_dir = Path(run_dir)
#
#     _maybe_enable_pycharm_sciview(config.show_in_pycharm_sciview)
#
#     # 1) Try qc_results_for_plotting first (legacy behavior)
#     df: Optional[pd.DataFrame] = None
#     qc_csv_path: Optional[Path] = None
#     try:
#         qc_csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
#         df_try = _load_qc_df_from_qc_results(qc_csv_path)
#
#         # If user wants unwrapped but column missing -> fallback to cv_logs if enabled
#         if config.prefer_unwrapped and ("angle_combined_unwrapped_deg" not in df_try.columns) and config.fallback_to_cv_logs:
#             df = _load_qc_df_from_cv_logs(run_dir)
#         else:
#             df = df_try
#     except Exception:
#         if not config.fallback_to_cv_logs:
#             raise
#         df = _load_qc_df_from_cv_logs(run_dir)
#
#     # neues Layout: Plots nach data/derived/.../<run-id>/rod_cv_plots/
#     layout = infer_layout_from_run_dir(run_dir)
#     out_dir = layout.derived.rod_cv_plots_dir
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     written: List[Path] = []
#
#     pdf_path = out_dir / "qc_like_legacy.pdf"
#     pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None
#
#     try:
#         for rod_index in sorted(df["rod_index"].unique().tolist()):
#             df_rod = df[df["rod_index"] == rod_index].copy()
#
#             x = df_rod["frame_index_global"].to_numpy(dtype=int)
#
#             # Angles (debug lines always wrapped, unless you also have unwrapped cols)
#             angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
#             angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
#
#             angle_final, final_kind = _choose_angle_series(df_rod, prefer_unwrapped=config.prefer_unwrapped)
#
#             trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)
#
#             fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)
#
#             # --- bottom: angles ---
#             # ax1.plot(x, angle_final, label=config.label_angle_final)
#             if final_kind == "unwrapped":
#                 ax1.plot(x, angle_final, label=config.label_angle_final_unwrapped)
#             else:
#                 ax1.plot(x, angle_final, label=config.label_angle_final_wrapped)
#
#             # debug lines
#             # ax1.plot(x, angle_gray, linestyle="--", alpha=0.4, label=config.label_angle_gray)
#             # ax1.plot(x, angle_gray_cut, linestyle="--", alpha=0.25, label=config.label_angle_gray_cut)
#
#             # ax1.set_ylabel("Angle [deg]")
#             # ax1.grid(True)
#             # ax1.legend()
#             ax1.set_ylabel("Angle [deg]")
#
#             _disable_offset_and_scientific(ax1, axis="y")  # <-- optional, aber sauber
#
#             ax1.grid(True)
#             ax1.legend()
#
#             # --- top: translation ---
#             # ax3.plot(x, trans, label=config.label_trans_corr)
#             # ax3.set_ylabel(trans_ylabel)
#             # ax3.grid(True)
#             # ax3.legend()
#
#             # --- top: translation ---
#             ax3.plot(x, trans, label=config.label_trans_corr)
#             ax3.set_ylabel(trans_ylabel)
#
#             _disable_offset_and_scientific(ax3, axis="y")  # <-- neu (wichtig)
#
#             ax3.grid(True)
#             ax3.legend()
#
#             rod_label = f"rod{rod_index:02d}"
#             if rod_names and rod_index in rod_names:
#                 rod_label += f" ({rod_names[rod_index]})"
#             title_src = qc_csv_path.name if qc_csv_path is not None else "cv_logs"
#             fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}  [{title_src}]")
#
#             ax1.set_xlabel("frame_index_global")
#
#             fig.tight_layout()
#
#             if config.save_png:
#                 png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
#                 fig.savefig(png_path)
#                 written.append(png_path)
#
#             if pdf is not None:
#                 pdf.savefig(fig)
#
#             if config.show  and plt.get_backend().lower() not in {"agg"}:
#                 plt.show()
#
#             plt.close(fig)
#
#     finally:
#         if pdf is not None:
#             pdf.close()
#             if config.save_pdf_multipage and pdf_path.exists():
#                 written.append(pdf_path)
#
#     return written
#
#

# from __future__ import annotations
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple
#
# import numpy as np
# import pandas as pd
#
# import os
#
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages
#
# def _maybe_enable_pycharm_sciview(enable: bool) -> None:
#     if not enable:
#         return
#
#     # PyCharm-Indikatoren (Windows: PYCHARM_HOSTED ist nicht immer gesetzt)
#     in_pycharm = (
#         os.environ.get("PYCHARM_HOSTED") == "1"
#         or "PYCHARM_DISPLAY_PORT" in os.environ
#         or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
#     )
#
#     import matplotlib
#
#     if in_pycharm:
#         matplotlib.use("module://backend_interagg", force=True)
#     else:
#         # kein GUI außerhalb
#         matplotlib.use("Agg", force=True)
#
#
#
#
#
# # import matplotlib.pyplot as plt
# # from matplotlib.backends.backend_pdf import PdfPages
#
#
# @dataclass(frozen=True)
# class LegacyPlotConfig:
#     """
#     Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
#     """
#     csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
#     out_dir_rel: str = "metadata/plots/qc_like_legacy"
#     save_png: bool = True
#     save_pdf_multipage: bool = True
#     show: bool = False  # in run_acquisition typischerweise False
#     show_in_pycharm_sciview: bool = False
#     figsize: Tuple[float, float] = (10.0, 6.0)
#     dpi: int = 160
#
#     # Translation: bevorzugt mm, fallback px
#     prefer_mm: bool = True
#
#     # Labels wie in Legacy
#     label_angle_gray: str = "Gray (corr, 360−gray−307)"
#     label_angle_gray_cut: str = "Gray cut (sector)"
#     label_angle_final: str = "Final angle (legacy)"
#
#     label_trans_corr: str = "Translation (y_trans, physikalisch)"
#
#
# _REQUIRED_COLUMNS = {
#     "rod_index",
#     "frame_index_global",
#     "y_trans_px",
#     "y_trans_mm",
#     "angle_combined_deg",
#     "angle_gray_corr_deg",
#     "angle_gray_cut_corr_deg",
# }
#
#
# def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
#     """
#     Erlaubt:
#       - qc_results_for_plotting
#       - qc_results_for_plotting.csv
#     und sucht standardmäßig unter <run_dir>/metadata/
#     """
#     run_dir = Path(run_dir)
#     metadata_dir = run_dir / "metadata"
#
#     name = csv_basename
#     if name.endswith(".csv"):
#         candidates = [metadata_dir / name, run_dir / name]
#     else:
#         candidates = [
#             metadata_dir / f"{name}.csv",
#             metadata_dir / name,           # falls ohne Endung gespeichert
#             run_dir / f"{name}.csv",
#             run_dir / name,
#         ]
#
#     for p in candidates:
#         if p.exists() and p.is_file():
#             return p
#
#     raise FileNotFoundError(
#         f"qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
#     )
#
#
# def _load_qc_df(csv_path: Path) -> pd.DataFrame:
#     df = pd.read_csv(csv_path)
#
#     missing = sorted(list(_REQUIRED_COLUMNS - set(df.columns)))
#     if missing:
#         raise ValueError(
#             f"Missing columns in {csv_path.name}: {missing}. "
#             f"Expected at least: {sorted(_REQUIRED_COLUMNS)}"
#         )
#
#     # Robustheit: Typen normalisieren
#     df["rod_index"] = df["rod_index"].astype(int)
#     df["frame_index_global"] = df["frame_index_global"].astype(int)
#
#     # Sortierung für saubere Zeitreihen
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#
#     return df
#
#
# def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
#     y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
#     y_px = df_rod["y_trans_px"].to_numpy(dtype=float)
#
#     if prefer_mm and np.isfinite(y_mm).any():
#         # Wenn mm vorhanden sind (nicht nur nan), nutzen
#         return y_mm, "Translation [mm]"
#     else:
#         return y_px, "Translation [px]"
#
#
# def plot_qc_results_like_legacy(
#     *,
#     run_dir: Path,
#     config: LegacyPlotConfig = LegacyPlotConfig(),
#     rod_names: Optional[Dict[int, str]] = None,
# ) -> List[Path]:
#     """
#     Erzeugt Legacy-ähnliche Plots pro Rod:
#       - 2 Subplots (Translation oben, Winkel unten)
#       - Linien: angle_gray, angle_gray_cut, angle_final
#       - Speichert PNGs + optional Multipage-PDF
#     Liest: <run_dir>/metadata/qc_results_for_plotting(.csv)
#
#     Returns:
#         Liste der geschriebenen Dateien (PNGs und/oder PDF).
#     """
#     run_dir = Path(run_dir)
#     csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
#     df = _load_qc_df(csv_path)
#
#     out_dir = run_dir / config.out_dir_rel
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     written: List[Path] = []
#
#     # Optionales Multipage PDF
#     pdf_path = out_dir / "qc_like_legacy.pdf"
#     pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None
#
#     try:
#         for rod_index in sorted(df["rod_index"].unique().tolist()):
#             df_rod = df[df["rod_index"] == rod_index]
#
#             # X-Achse: Frames (wie Legacy: einfach Index → hier frame_index_global)
#             x = df_rod["frame_index_global"].to_numpy(dtype=int)
#
#             # Winkel
#             angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
#             angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
#             angle_final = df_rod["angle_combined_deg"].to_numpy(dtype=float)
#
#             # Translation (mm bevorzugt)
#             trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)
#
#             # Figure wie Legacy: fig,(ax3,ax1)=plt.subplots(2,1)
#             fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)
#
#             # --- unten: Winkel ---
#             # ax1.plot(x, angle_gray, label=config.label_angle_gray)
#             # ax1.plot(x, angle_gray_cut, label=config.label_angle_gray_cut)
#             ax1.plot(x, angle_final, label=config.label_angle_final)
#             ax1.plot(x, df_rod["angle_gray_corr_deg"], linestyle="--", alpha=0.4, label="Gray corr (debug)")
#             ax1.set_ylabel("Angle [deg]")
#             ax1.grid(True)
#             ax1.legend()
#
#             # --- oben: Translation ---
#             ax3.plot(x, trans, label=config.label_trans_corr)
#             ax3.set_ylabel(trans_ylabel)
#             ax3.grid(True)
#             ax3.legend()
#
#             # Titel
#             rod_label = f"rod{rod_index:02d}"
#             if rod_names and rod_index in rod_names:
#                 rod_label += f" ({rod_names[rod_index]})"
#             fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}")
#
#             # X-Label nur unten
#             ax1.set_xlabel("frame_index_global")
#
#             fig.tight_layout()
#
#             # Save PNG
#             if config.save_png:
#                 png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
#                 fig.savefig(png_path)
#                 written.append(png_path)
#
#             # Add to PDF
#             if pdf is not None:
#                 pdf.savefig(fig)
#
#
#     finally:
#         if pdf is not None:
#             pdf.close()
#             if config.save_pdf_multipage and pdf_path.exists():
#                 written.append(pdf_path)
#
#     return written


"""

    LIEF AM 11.02. SUPER
        NICHT LÖSCHEN!!
        
"""


# from __future__ import annotations
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple
#
# import numpy as np
# import pandas as pd
#
# import os
#
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages
#
# def _maybe_enable_pycharm_sciview(enable: bool) -> None:
#     if not enable:
#         return
#
#     # PyCharm-Indikatoren (Windows: PYCHARM_HOSTED ist nicht immer gesetzt)
#     in_pycharm = (
#         os.environ.get("PYCHARM_HOSTED") == "1"
#         or "PYCHARM_DISPLAY_PORT" in os.environ
#         or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
#     )
#
#     import matplotlib
#
#     if in_pycharm:
#         matplotlib.use("module://backend_interagg", force=True)
#     else:
#         # kein GUI außerhalb
#         matplotlib.use("Agg", force=True)
#
#
#
#
#
# # import matplotlib.pyplot as plt
# # from matplotlib.backends.backend_pdf import PdfPages
#
#
# @dataclass(frozen=True)
# class LegacyPlotConfig:
#     """
#     Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
#     """
#     csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
#     out_dir_rel: str = "metadata/plots/qc_like_legacy"
#     save_png: bool = True
#     save_pdf_multipage: bool = True
#     show: bool = False  # in run_acquisition typischerweise False
#     show_in_pycharm_sciview: bool = False
#     figsize: Tuple[float, float] = (10.0, 6.0)
#     dpi: int = 160
#
#     # Translation: bevorzugt mm, fallback px
#     prefer_mm: bool = True
#
#     # Labels wie in Legacy
#     label_angle_gray: str = "Gray (corr, 360−gray−307)"
#     label_angle_gray_cut: str = "Gray cut (sector)"
#     label_angle_final: str = "Final angle (legacy)"
#
#     label_trans_corr: str = "Translation (y_trans, physikalisch)"
#
#
# _REQUIRED_COLUMNS = {
#     "rod_index",
#     "frame_index_global",
#     "y_trans_px",
#     "y_trans_mm",
#     "angle_combined_deg",
#     "angle_gray_corr_deg",
#     "angle_gray_cut_corr_deg",
# }
#
#
# def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
#     """
#     Erlaubt:
#       - qc_results_for_plotting
#       - qc_results_for_plotting.csv
#     und sucht standardmäßig unter <run_dir>/metadata/
#     """
#     run_dir = Path(run_dir)
#     metadata_dir = run_dir / "metadata"
#
#     name = csv_basename
#     if name.endswith(".csv"):
#         candidates = [metadata_dir / name, run_dir / name]
#     else:
#         candidates = [
#             metadata_dir / f"{name}.csv",
#             metadata_dir / name,           # falls ohne Endung gespeichert
#             run_dir / f"{name}.csv",
#             run_dir / name,
#         ]
#
#     for p in candidates:
#         if p.exists() and p.is_file():
#             return p
#
#     raise FileNotFoundError(
#         f"qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
#     )
#
#
# def _load_qc_df(csv_path: Path) -> pd.DataFrame:
#     df = pd.read_csv(csv_path)
#
#     missing = sorted(list(_REQUIRED_COLUMNS - set(df.columns)))
#     if missing:
#         raise ValueError(
#             f"Missing columns in {csv_path.name}: {missing}. "
#             f"Expected at least: {sorted(_REQUIRED_COLUMNS)}"
#         )
#
#     # Robustheit: Typen normalisieren
#     df["rod_index"] = df["rod_index"].astype(int)
#     df["frame_index_global"] = df["frame_index_global"].astype(int)
#
#     # Sortierung für saubere Zeitreihen
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#
#     return df
#
#
# def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
#     y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
#     y_px = df_rod["y_trans_px"].to_numpy(dtype=float)
#
#     if prefer_mm and np.isfinite(y_mm).any():
#         # Wenn mm vorhanden sind (nicht nur nan), nutzen
#         return y_mm, "Translation [mm]"
#     else:
#         return y_px, "Translation [px]"
#
#
# def plot_qc_results_like_legacy(
#     *,
#     run_dir: Path,
#     config: LegacyPlotConfig = LegacyPlotConfig(),
#     rod_names: Optional[Dict[int, str]] = None,
# ) -> List[Path]:
#     """
#     Erzeugt Legacy-ähnliche Plots pro Rod:
#       - 2 Subplots (Translation oben, Winkel unten)
#       - Linien: angle_gray, angle_gray_cut, angle_final
#       - Speichert PNGs + optional Multipage-PDF
#     Liest: <run_dir>/metadata/qc_results_for_plotting(.csv)
#
#     Returns:
#         Liste der geschriebenen Dateien (PNGs und/oder PDF).
#     """
#     run_dir = Path(run_dir)
#     csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
#     df = _load_qc_df(csv_path)
#
#     out_dir = run_dir / config.out_dir_rel
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     written: List[Path] = []
#
#     # Optionales Multipage PDF
#     pdf_path = out_dir / "qc_like_legacy.pdf"
#     pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None
#
#     try:
#         for rod_index in sorted(df["rod_index"].unique().tolist()):
#             df_rod = df[df["rod_index"] == rod_index]
#
#             # X-Achse: Frames (wie Legacy: einfach Index → hier frame_index_global)
#             x = df_rod["frame_index_global"].to_numpy(dtype=int)
#
#             # Winkel
#             angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
#             angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
#             angle_final = df_rod["angle_combined_deg"].to_numpy(dtype=float)
#
#             # Translation (mm bevorzugt)
#             trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)
#
#             # Figure wie Legacy: fig,(ax3,ax1)=plt.subplots(2,1)
#             fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)
#
#             # --- unten: Winkel ---
#             # ax1.plot(x, angle_gray, label=config.label_angle_gray)
#             # ax1.plot(x, angle_gray_cut, label=config.label_angle_gray_cut)
#             ax1.plot(x, angle_final, label=config.label_angle_final)
#             ax1.plot(x, df_rod["angle_gray_corr_deg"], linestyle="--", alpha=0.4, label="Gray corr (debug)")
#             ax1.set_ylabel("Angle [deg]")
#             ax1.grid(True)
#             ax1.legend()
#
#             # --- oben: Translation ---
#             ax3.plot(x, trans, label=config.label_trans_corr)
#             ax3.set_ylabel(trans_ylabel)
#             ax3.grid(True)
#             ax3.legend()
#
#             # Titel
#             rod_label = f"rod{rod_index:02d}"
#             if rod_names and rod_index in rod_names:
#                 rod_label += f" ({rod_names[rod_index]})"
#             fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}")
#
#             # X-Label nur unten
#             ax1.set_xlabel("frame_index_global")
#
#             fig.tight_layout()
#
#             # Save PNG
#             if config.save_png:
#                 png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
#                 fig.savefig(png_path)
#                 written.append(png_path)
#
#             # Add to PDF
#             if pdf is not None:
#                 pdf.savefig(fig)
#
#
#     finally:
#         if pdf is not None:
#             pdf.close()
#             if config.save_pdf_multipage and pdf_path.exists():
#                 written.append(pdf_path)
#
#     return written




# from __future__ import annotations
#
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Dict, List, Optional, Tuple
#
# import numpy as np
# import pandas as pd
#
# import os
# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages
#
# from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir
#
# def _maybe_enable_pycharm_sciview(enable: bool) -> None:
#     if not enable:
#         return
#
#     in_pycharm = (
#         os.environ.get("PYCHARM_HOSTED") == "1"
#         or "PYCHARM_DISPLAY_PORT" in os.environ
#         or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
#     )
#
#     import matplotlib
#     if in_pycharm:
#         matplotlib.use("module://backend_interagg", force=True)
#     else:
#         matplotlib.use("Agg", force=True)
#
#
# @dataclass(frozen=True)
# class LegacyPlotConfig:
#     """
#     Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
#     """
#     csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
#     out_dir_rel: str = "metadata/plots/qc_like_legacy"
#     save_png: bool = True
#     save_pdf_multipage: bool = True
#     show: bool = False
#     show_in_pycharm_sciview: bool = False
#     figsize: Tuple[float, float] = (10.0, 6.0)
#     dpi: int = 160
#
#     prefer_mm: bool = True
#
#     # Labels
#     label_angle_gray: str = "Gray corr (debug)"
#     label_angle_gray_cut: str = "Gray cut corr (debug)"
#     label_angle_final: str = "Final angle (legacy)"
#     label_angle_final_wrapped: str = "Final angle (wrapped)"
#     label_angle_final_unwrapped: str = "Final angle (unwrapped)"
#
#     label_trans_corr: str = "Translation (y_trans, physikalisch)"
#
#     # Neu: Standardmäßig unwrapped bevorzugen, wenn vorhanden
#     prefer_unwrapped: bool = True
#
#     # Neu: Wenn qc_results_* die benötigten Spalten nicht hat, fallback auf cv_logs
#     fallback_to_cv_logs: bool = True
#
#
# _REQUIRED_QC_COLUMNS_MIN = {
#     "rod_index",
#     "frame_index_global",
#     "y_trans_px",
#     "y_trans_mm",
#     "angle_combined_deg",
#     "angle_gray_corr_deg",
#     "angle_gray_cut_corr_deg",
# }
#
# # Optional (wenn vorhanden, wird automatisch verwendet)
# _OPTIONAL_UNWRAPPED_COLS = {
#     "angle_combined_unwrapped_deg",
#     "angle_gray_corr_unwrapped_deg",
#     "angle_gray_cut_corr_unwrapped_deg",
# }
#
#
# def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
#     run_dir = Path(run_dir)
#     metadata_dir = run_dir / "metadata"
#
#     name = csv_basename
#     if name.endswith(".csv"):
#         candidates = [metadata_dir / name, run_dir / name]
#     else:
#         candidates = [
#             metadata_dir / f"{name}.csv",
#             metadata_dir / name,
#             run_dir / f"{name}.csv",
#             run_dir / name,
#         ]
#
#     for p in candidates:
#         if p.exists() and p.is_file():
#             return p
#
#     raise FileNotFoundError(
#         "qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
#     )
#
#
# def _load_qc_df_from_qc_results(csv_path: Path) -> pd.DataFrame:
#     df = pd.read_csv(csv_path)
#
#     missing = sorted(list(_REQUIRED_QC_COLUMNS_MIN - set(df.columns)))
#     if missing:
#         raise ValueError(
#             f"Missing columns in {csv_path.name}: {missing}. "
#             f"Expected at least: {sorted(_REQUIRED_QC_COLUMNS_MIN)}"
#         )
#
#     df["rod_index"] = df["rod_index"].astype(int)
#     df["frame_index_global"] = df["frame_index_global"].astype(int)
#
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#     return df
#
#
# def _load_qc_df_from_cv_logs(run_dir: Path) -> pd.DataFrame:
#     """
#     Baut ein DataFrame aus run_dir/metadata/cv_logs/rodXX_cv_log.csv Dateien.
#     Erwartet dort u.a.:
#       - frame_idx, rod_index, y_trans_px, y_trans_mm
#       - angle_combined_deg und angle_combined_unwrapped_deg (neu)
#       - angle_gray_corr_deg / angle_gray_cut_corr_deg (optional unwrapped ebenfalls)
#     """
#     log_dir = Path(run_dir) / "metadata" / "cv_logs"
#     if not log_dir.exists():
#         raise FileNotFoundError(f"cv_logs dir not found: {log_dir}")
#
#     files = sorted(log_dir.glob("rod*_cv_log.csv"))
#     if not files:
#         raise FileNotFoundError(f"No rod*_cv_log.csv files found in: {log_dir}")
#
#     dfs: List[pd.DataFrame] = []
#     for f in files:
#         d = pd.read_csv(f)
#
#         # Minimal required for plotting
#         needed = {"rod_index", "frame_idx", "y_trans_px", "y_trans_mm", "angle_combined_deg", "angle_gray_corr_deg", "angle_gray_cut_corr_deg"}
#         miss = needed - set(d.columns)
#         if miss:
#             raise ValueError(f"cv_log file {f.name} missing columns: {sorted(miss)}")
#
#         # normalize column names to the qc_results schema
#         d = d.rename(columns={"frame_idx": "frame_index_global"})
#         d["rod_index"] = d["rod_index"].astype(int)
#         d["frame_index_global"] = d["frame_index_global"].astype(int)
#
#         # keep only relevant columns (keep unwrapped if present)
#         cols = [
#             "rod_index",
#             "frame_index_global",
#             "y_trans_px",
#             "y_trans_mm",
#             "angle_combined_deg",
#             "angle_gray_corr_deg",
#             "angle_gray_cut_corr_deg",
#         ]
#         for c in _OPTIONAL_UNWRAPPED_COLS:
#             if c in d.columns:
#                 cols.append(c)
#
#         dfs.append(d[cols])
#
#     df = pd.concat(dfs, axis=0, ignore_index=True)
#     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
#     return df
#
#
# def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
#     y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
#     y_px = df_rod["y_trans_px"].to_numpy(dtype=float)
#
#     if prefer_mm and np.isfinite(y_mm).any():
#         return y_mm, "Translation [mm]"
#     else:
#         return y_px, "Translation [px]"
#
#
# def _choose_angle_series(
#     df_rod: pd.DataFrame,
#     *,
#     prefer_unwrapped: bool,
# ) -> Tuple[np.ndarray, str]:
#     """
#     Returns:
#       angle_final, label
#     """
#     if prefer_unwrapped and "angle_combined_unwrapped_deg" in df_rod.columns:
#         return df_rod["angle_combined_unwrapped_deg"].to_numpy(dtype=float), "unwrapped"
#     return df_rod["angle_combined_deg"].to_numpy(dtype=float), "wrapped"
#
#
# def plot_qc_results_like_legacy(
#     *,
#     run_dir: Path,
#     config: LegacyPlotConfig = LegacyPlotConfig(),
#     rod_names: Optional[Dict[int, str]] = None,
# ) -> List[Path]:
#     run_dir = Path(run_dir)
#
#     _maybe_enable_pycharm_sciview(config.show_in_pycharm_sciview)
#
#     # 1) Try qc_results_for_plotting first (legacy behavior)
#     df: Optional[pd.DataFrame] = None
#     qc_csv_path: Optional[Path] = None
#     try:
#         qc_csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
#         df_try = _load_qc_df_from_qc_results(qc_csv_path)
#
#         # If user wants unwrapped but column missing -> fallback to cv_logs if enabled
#         if config.prefer_unwrapped and ("angle_combined_unwrapped_deg" not in df_try.columns) and config.fallback_to_cv_logs:
#             df = _load_qc_df_from_cv_logs(run_dir)
#         else:
#             df = df_try
#     except Exception:
#         if not config.fallback_to_cv_logs:
#             raise
#         df = _load_qc_df_from_cv_logs(run_dir)
#
#     out_dir = run_dir / config.out_dir_rel
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     written: List[Path] = []
#
#     pdf_path = out_dir / "qc_like_legacy.pdf"
#     pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None
#
#     try:
#         for rod_index in sorted(df["rod_index"].unique().tolist()):
#             df_rod = df[df["rod_index"] == rod_index].copy()
#
#             x = df_rod["frame_index_global"].to_numpy(dtype=int)
#
#             # Angles (debug lines always wrapped, unless you also have unwrapped cols)
#             angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
#             angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
#
#             angle_final, final_kind = _choose_angle_series(df_rod, prefer_unwrapped=config.prefer_unwrapped)
#
#             trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)
#
#             fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)
#
#             # --- bottom: angles ---
#             # ax1.plot(x, angle_final, label=config.label_angle_final)
#             if final_kind == "unwrapped":
#                 ax1.plot(x, angle_final, label=config.label_angle_final_unwrapped)
#             else:
#                 ax1.plot(x, angle_final, label=config.label_angle_final_wrapped)
#
#             # debug lines
#             # ax1.plot(x, angle_gray, linestyle="--", alpha=0.4, label=config.label_angle_gray)
#             # ax1.plot(x, angle_gray_cut, linestyle="--", alpha=0.25, label=config.label_angle_gray_cut)
#
#             ax1.set_ylabel("Angle [deg]")
#             ax1.grid(True)
#             ax1.legend()
#
#             # --- top: translation ---
#             ax3.plot(x, trans, label=config.label_trans_corr)
#             ax3.set_ylabel(trans_ylabel)
#             ax3.grid(True)
#             ax3.legend()
#
#             rod_label = f"rod{rod_index:02d}"
#             if rod_names and rod_index in rod_names:
#                 rod_label += f" ({rod_names[rod_index]})"
#             title_src = qc_csv_path.name if qc_csv_path is not None else "cv_logs"
#             fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}  [{title_src}]")
#
#             ax1.set_xlabel("frame_index_global")
#
#             fig.tight_layout()
#
#             if config.save_png:
#                 png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
#                 fig.savefig(png_path)
#                 written.append(png_path)
#
#             if pdf is not None:
#                 pdf.savefig(fig)
#
#             if config.show  and plt.get_backend().lower() not in {"agg"}:
#                 plt.show()
#
#             plt.close(fig)
#
#     finally:
#         if pdf is not None:
#             pdf.close()
#             if config.save_pdf_multipage and pdf_path.exists():
#                 written.append(pdf_path)
#
#     return written
#
#
#
# # from __future__ import annotations
# #
# # from dataclasses import dataclass
# # from pathlib import Path
# # from typing import Dict, List, Optional, Tuple
# #
# # import numpy as np
# # import pandas as pd
# #
# # import os
# #
# # import matplotlib.pyplot as plt
# # from matplotlib.backends.backend_pdf import PdfPages
# #
# # def _maybe_enable_pycharm_sciview(enable: bool) -> None:
# #     if not enable:
# #         return
# #
# #     # PyCharm-Indikatoren (Windows: PYCHARM_HOSTED ist nicht immer gesetzt)
# #     in_pycharm = (
# #         os.environ.get("PYCHARM_HOSTED") == "1"
# #         or "PYCHARM_DISPLAY_PORT" in os.environ
# #         or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
# #     )
# #
# #     import matplotlib
# #
# #     if in_pycharm:
# #         matplotlib.use("module://backend_interagg", force=True)
# #     else:
# #         # kein GUI außerhalb
# #         matplotlib.use("Agg", force=True)
# #
# #
# #
# #
# #
# # # import matplotlib.pyplot as plt
# # # from matplotlib.backends.backend_pdf import PdfPages
# #
# #
# # @dataclass(frozen=True)
# # class LegacyPlotConfig:
# #     """
# #     Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
# #     """
# #     csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
# #     out_dir_rel: str = "metadata/plots/qc_like_legacy"
# #     save_png: bool = True
# #     save_pdf_multipage: bool = True
# #     show: bool = False  # in run_acquisition typischerweise False
# #     show_in_pycharm_sciview: bool = False
# #     figsize: Tuple[float, float] = (10.0, 6.0)
# #     dpi: int = 160
# #
# #     # Translation: bevorzugt mm, fallback px
# #     prefer_mm: bool = True
# #
# #     # Labels wie in Legacy
# #     label_angle_gray: str = "Gray (corr, 360−gray−307)"
# #     label_angle_gray_cut: str = "Gray cut (sector)"
# #     label_angle_final: str = "Final angle (legacy)"
# #
# #     label_trans_corr: str = "Translation (y_trans, physikalisch)"
# #
# #
# # _REQUIRED_COLUMNS = {
# #     "rod_index",
# #     "frame_index_global",
# #     "y_trans_px",
# #     "y_trans_mm",
# #     "angle_combined_deg",
# #     "angle_gray_corr_deg",
# #     "angle_gray_cut_corr_deg",
# # }
# #
# #
# # def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
# #     """
# #     Erlaubt:
# #       - qc_results_for_plotting
# #       - qc_results_for_plotting.csv
# #     und sucht standardmäßig unter <run_dir>/metadata/
# #     """
# #     run_dir = Path(run_dir)
# #     metadata_dir = run_dir / "metadata"
# #
# #     name = csv_basename
# #     if name.endswith(".csv"):
# #         candidates = [metadata_dir / name, run_dir / name]
# #     else:
# #         candidates = [
# #             metadata_dir / f"{name}.csv",
# #             metadata_dir / name,           # falls ohne Endung gespeichert
# #             run_dir / f"{name}.csv",
# #             run_dir / name,
# #         ]
# #
# #     for p in candidates:
# #         if p.exists() and p.is_file():
# #             return p
# #
# #     raise FileNotFoundError(
# #         f"qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
# #     )
# #
# #
# # def _load_qc_df(csv_path: Path) -> pd.DataFrame:
# #     df = pd.read_csv(csv_path)
# #
# #     missing = sorted(list(_REQUIRED_COLUMNS - set(df.columns)))
# #     if missing:
# #         raise ValueError(
# #             f"Missing columns in {csv_path.name}: {missing}. "
# #             f"Expected at least: {sorted(_REQUIRED_COLUMNS)}"
# #         )
# #
# #     # Robustheit: Typen normalisieren
# #     df["rod_index"] = df["rod_index"].astype(int)
# #     df["frame_index_global"] = df["frame_index_global"].astype(int)
# #
# #     # Sortierung für saubere Zeitreihen
# #     df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)
# #
# #     return df
# #
# #
# # def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
# #     y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
# #     y_px = df_rod["y_trans_px"].to_numpy(dtype=float)
# #
# #     if prefer_mm and np.isfinite(y_mm).any():
# #         # Wenn mm vorhanden sind (nicht nur nan), nutzen
# #         return y_mm, "Translation [mm]"
# #     else:
# #         return y_px, "Translation [px]"
# #
# #
# # def plot_qc_results_like_legacy(
# #     *,
# #     run_dir: Path,
# #     config: LegacyPlotConfig = LegacyPlotConfig(),
# #     rod_names: Optional[Dict[int, str]] = None,
# # ) -> List[Path]:
# #     """
# #     Erzeugt Legacy-ähnliche Plots pro Rod:
# #       - 2 Subplots (Translation oben, Winkel unten)
# #       - Linien: angle_gray, angle_gray_cut, angle_final
# #       - Speichert PNGs + optional Multipage-PDF
# #     Liest: <run_dir>/metadata/qc_results_for_plotting(.csv)
# #
# #     Returns:
# #         Liste der geschriebenen Dateien (PNGs und/oder PDF).
# #     """
# #     run_dir = Path(run_dir)
# #     csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
# #     df = _load_qc_df(csv_path)
# #
# #     out_dir = run_dir / config.out_dir_rel
# #     out_dir.mkdir(parents=True, exist_ok=True)
# #
# #     written: List[Path] = []
# #
# #     # Optionales Multipage PDF
# #     pdf_path = out_dir / "qc_like_legacy.pdf"
# #     pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None
# #
# #     try:
# #         for rod_index in sorted(df["rod_index"].unique().tolist()):
# #             df_rod = df[df["rod_index"] == rod_index]
# #
# #             # X-Achse: Frames (wie Legacy: einfach Index → hier frame_index_global)
# #             x = df_rod["frame_index_global"].to_numpy(dtype=int)
# #
# #             # Winkel
# #             angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
# #             angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
# #             angle_final = df_rod["angle_combined_deg"].to_numpy(dtype=float)
# #
# #             # Translation (mm bevorzugt)
# #             trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)
# #
# #             # Figure wie Legacy: fig,(ax3,ax1)=plt.subplots(2,1)
# #             fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)
# #
# #             # --- unten: Winkel ---
# #             # ax1.plot(x, angle_gray, label=config.label_angle_gray)
# #             # ax1.plot(x, angle_gray_cut, label=config.label_angle_gray_cut)
# #             ax1.plot(x, angle_final, label=config.label_angle_final)
# #             ax1.plot(x, df_rod["angle_gray_corr_deg"], linestyle="--", alpha=0.4, label="Gray corr (debug)")
# #             ax1.set_ylabel("Angle [deg]")
# #             ax1.grid(True)
# #             ax1.legend()
# #
# #             # --- oben: Translation ---
# #             ax3.plot(x, trans, label=config.label_trans_corr)
# #             ax3.set_ylabel(trans_ylabel)
# #             ax3.grid(True)
# #             ax3.legend()
# #
# #             # Titel
# #             rod_label = f"rod{rod_index:02d}"
# #             if rod_names and rod_index in rod_names:
# #                 rod_label += f" ({rod_names[rod_index]})"
# #             fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}")
# #
# #             # X-Label nur unten
# #             ax1.set_xlabel("frame_index_global")
# #
# #             fig.tight_layout()
# #
# #             # Save PNG
# #             if config.save_png:
# #                 png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
# #                 fig.savefig(png_path)
# #                 written.append(png_path)
# #
# #             # Add to PDF
# #             if pdf is not None:
# #                 pdf.savefig(fig)
# #
# #
# #     finally:
# #         if pdf is not None:
# #             pdf.close()
# #             if config.save_pdf_multipage and pdf_path.exists():
# #                 written.append(pdf_path)
# #
# #     return written
