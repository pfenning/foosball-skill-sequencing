from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import os

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def _maybe_enable_pycharm_sciview(enable: bool) -> None:
    if not enable:
        return

    # PyCharm-Indikatoren (Windows: PYCHARM_HOSTED ist nicht immer gesetzt)
    in_pycharm = (
        os.environ.get("PYCHARM_HOSTED") == "1"
        or "PYCHARM_DISPLAY_PORT" in os.environ
        or "PYCHARM_MATPLOTLIB_BACKEND" in os.environ
    )

    import matplotlib

    if in_pycharm:
        matplotlib.use("module://backend_interagg", force=True)
    else:
        # kein GUI außerhalb
        matplotlib.use("Agg", force=True)





# import matplotlib.pyplot as plt
# from matplotlib.backends.backend_pdf import PdfPages


@dataclass(frozen=True)
class LegacyPlotConfig:
    """
    Plot-Config, die sich an der Legacy-Funktion plot_angle(...) orientiert.
    """
    csv_basename: str = "qc_results_for_plotting"  # ohne .csv erlaubt
    out_dir_rel: str = "metadata/plots/qc_like_legacy"
    save_png: bool = True
    save_pdf_multipage: bool = True
    show: bool = False  # in run_acquisition typischerweise False
    show_in_pycharm_sciview: bool = False
    figsize: Tuple[float, float] = (10.0, 6.0)
    dpi: int = 160

    # Translation: bevorzugt mm, fallback px
    prefer_mm: bool = True

    # Labels wie in Legacy
    label_angle_gray: str = "Gray (corr, 360−gray−307)"
    label_angle_gray_cut: str = "Gray cut (sector)"
    label_angle_final: str = "Final angle (legacy)"

    label_trans_corr: str = "Translation (y_trans, physikalisch)"


_REQUIRED_COLUMNS = {
    "rod_index",
    "frame_index_global",
    "y_trans_px",
    "y_trans_mm",
    "angle_combined_deg",
    "angle_gray_corr_deg",
    "angle_gray_cut_corr_deg",
}


def _resolve_qc_csv(run_dir: Path, csv_basename: str) -> Path:
    """
    Erlaubt:
      - qc_results_for_plotting
      - qc_results_for_plotting.csv
    und sucht standardmäßig unter <run_dir>/metadata/
    """
    run_dir = Path(run_dir)
    metadata_dir = run_dir / "metadata"

    name = csv_basename
    if name.endswith(".csv"):
        candidates = [metadata_dir / name, run_dir / name]
    else:
        candidates = [
            metadata_dir / f"{name}.csv",
            metadata_dir / name,           # falls ohne Endung gespeichert
            run_dir / f"{name}.csv",
            run_dir / name,
        ]

    for p in candidates:
        if p.exists() and p.is_file():
            return p

    raise FileNotFoundError(
        f"qc csv not found. Looked for: " + ", ".join(str(c) for c in candidates)
    )


def _load_qc_df(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    missing = sorted(list(_REQUIRED_COLUMNS - set(df.columns)))
    if missing:
        raise ValueError(
            f"Missing columns in {csv_path.name}: {missing}. "
            f"Expected at least: {sorted(_REQUIRED_COLUMNS)}"
        )

    # Robustheit: Typen normalisieren
    df["rod_index"] = df["rod_index"].astype(int)
    df["frame_index_global"] = df["frame_index_global"].astype(int)

    # Sortierung für saubere Zeitreihen
    df = df.sort_values(["rod_index", "frame_index_global"]).reset_index(drop=True)

    return df


def _choose_translation_series(df_rod: pd.DataFrame, prefer_mm: bool) -> Tuple[np.ndarray, str]:
    y_mm = df_rod["y_trans_mm"].to_numpy(dtype=float)
    y_px = df_rod["y_trans_px"].to_numpy(dtype=float)

    if prefer_mm and np.isfinite(y_mm).any():
        # Wenn mm vorhanden sind (nicht nur nan), nutzen
        return y_mm, "Translation [mm]"
    else:
        return y_px, "Translation [px]"


def plot_qc_results_like_legacy(
    *,
    run_dir: Path,
    config: LegacyPlotConfig = LegacyPlotConfig(),
    rod_names: Optional[Dict[int, str]] = None,
) -> List[Path]:
    """
    Erzeugt Legacy-ähnliche Plots pro Rod:
      - 2 Subplots (Translation oben, Winkel unten)
      - Linien: angle_gray, angle_gray_cut, angle_final
      - Speichert PNGs + optional Multipage-PDF
    Liest: <run_dir>/metadata/qc_results_for_plotting(.csv)

    Returns:
        Liste der geschriebenen Dateien (PNGs und/oder PDF).
    """
    run_dir = Path(run_dir)
    csv_path = _resolve_qc_csv(run_dir, config.csv_basename)
    df = _load_qc_df(csv_path)

    out_dir = run_dir / config.out_dir_rel
    out_dir.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []

    # Optionales Multipage PDF
    pdf_path = out_dir / "qc_like_legacy.pdf"
    pdf: Optional[PdfPages] = PdfPages(pdf_path) if config.save_pdf_multipage else None

    try:
        for rod_index in sorted(df["rod_index"].unique().tolist()):
            df_rod = df[df["rod_index"] == rod_index]

            # X-Achse: Frames (wie Legacy: einfach Index → hier frame_index_global)
            x = df_rod["frame_index_global"].to_numpy(dtype=int)

            # Winkel
            angle_gray = df_rod["angle_gray_corr_deg"].to_numpy(dtype=float)
            angle_gray_cut = df_rod["angle_gray_cut_corr_deg"].to_numpy(dtype=float)
            angle_final = df_rod["angle_combined_deg"].to_numpy(dtype=float)

            # Translation (mm bevorzugt)
            trans, trans_ylabel = _choose_translation_series(df_rod, config.prefer_mm)

            # Figure wie Legacy: fig,(ax3,ax1)=plt.subplots(2,1)
            fig, (ax3, ax1) = plt.subplots(2, 1, figsize=config.figsize, dpi=config.dpi)

            # --- unten: Winkel ---
            ax1.plot(x, angle_gray, label=config.label_angle_gray)
            ax1.plot(x, angle_gray_cut, label=config.label_angle_gray_cut)
            ax1.plot(x, angle_final, label=config.label_angle_final)
            ax1.plot(x, df_rod["angle_gray_corr_deg"], linestyle="--", alpha=0.4, label="Gray corr (debug)")
            ax1.set_ylabel("Angle [deg]")
            ax1.grid(True)
            ax1.legend()

            # --- oben: Translation ---
            ax3.plot(x, trans, label=config.label_trans_corr)
            ax3.set_ylabel(trans_ylabel)
            ax3.grid(True)
            ax3.legend()

            # Titel
            rod_label = f"rod{rod_index:02d}"
            if rod_names and rod_index in rod_names:
                rod_label += f" ({rod_names[rod_index]})"
            fig.suptitle(f"QC Results – {run_dir.name} – {rod_label}")

            # X-Label nur unten
            ax1.set_xlabel("frame_index_global")

            fig.tight_layout()

            # Save PNG
            if config.save_png:
                png_path = out_dir / f"{run_dir.name}__rod{rod_index:02d}.png"
                fig.savefig(png_path)
                written.append(png_path)

            # Add to PDF
            if pdf is not None:
                pdf.savefig(fig)


    finally:
        if pdf is not None:
            pdf.close()
            if config.save_pdf_multipage and pdf_path.exists():
                written.append(pdf_path)

    return written
