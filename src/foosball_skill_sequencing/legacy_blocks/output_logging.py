"""Block 4: Output logging (CSV + optional images)

This module keeps outputs deterministic and separated from acquisition/CV.

Datatypes
---------
- Measurements are stored in-memory as list[dict] and written as CSV.
- Images (optional) are numpy.ndarray written via OpenCV.

Output protocol (compatible with "legacy" thinking)
--------------------------------------------------
- one CSV per rod, with time + key variables

"""
#
# from __future__ import annotations
#
# import csv
# from dataclasses import dataclass, field
# from pathlib import Path
# from typing import Dict, List, Iterable, Optional
#
# import numpy as np
#
# try:
#     import cv2
# except Exception:
#     cv2 = None  # optional
#
#
# @dataclass
# class MeasurementStore:
#     """Collect per-rod time series and write them out."""
#
#     per_rod: Dict[str, List[dict]] = field(default_factory=dict)
#
#     def add_frame(self, measurements: Dict[str, "RodMeasurementLike"]) -> None:
#         for rod, m in measurements.items():
#             self.per_rod.setdefault(rod, []).append(
#                 {
#                     "time": float(m.timestamp),
#                     "angle_mess_deg": float(m.angle_mess_deg),
#                     "angle_gray_deg": float(m.angle_gray_deg),
#                     "angle_gray_cut_deg": float(m.angle_gray_cut_deg),
#                     "phase": float(m.phase),
#                     "translation_corr": float(m.translation_corr),
#                     "translation_corr_interpolated": float(m.translation_corr_interpolated),
#                 }
#             )
#
#     def save_csv_per_rod(self, out_dir: str | Path) -> Dict[str, Path]:
#         out_dir = Path(out_dir)
#         out_dir.mkdir(parents=True, exist_ok=True)
#
#         written: Dict[str, Path] = {}
#         for rod, rows in self.per_rod.items():
#             if not rows:
#                 continue
#             out_path = out_dir / f"{rod}.csv"
#             with out_path.open("w", newline="", encoding="utf-8") as f:
#                 writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
#                 writer.writeheader()
#                 writer.writerows(rows)
#             written[rod] = out_path
#         return written
#
#
# def save_image_sequence(images: Iterable[np.ndarray], out_dir: str | Path, prefix: str = "img") -> None:
#     """Optional helper: persist frames for offline replay."""
#     if cv2 is None:
#         raise RuntimeError("OpenCV (cv2) required to save images")
#
#     out_dir = Path(out_dir)
#     out_dir.mkdir(parents=True, exist_ok=True)
#     for i, img in enumerate(images):
#         cv2.imwrite(str(out_dir / f"{prefix}_{i:06d}.png"), img)
#
#
# # Protocol type: avoid hard dependency on state_estimation at import time.
# class RodMeasurementLike:
#     timestamp: float
#     angle_mess_deg: float
#     angle_gray_deg: float
#     angle_gray_cut_deg: float
#     phase: float
#     translation_corr: float
#     translation_corr_interpolated: float

