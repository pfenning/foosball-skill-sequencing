from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .algorithms import QcCvParams, estimate_translation_and_rotation
from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id, load_x_lines_json
from .raw_chunks import index_raw_chunks, load_frames_by_global_indices, select_frame_indices, total_frames
from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _to_int_scalar(x: np.ndarray) -> int:
    if x.ndim == 0:
        return int(x.item())
    raise ValueError(f"Expected scalar array, got shape={x.shape}")


def _normalize_ref_marker(ref_marker: np.ndarray) -> np.ndarray:
    """
    Erwartet 1D Pattern. Falls 2D gespeichert, wird auf 1D projiziert.
    """
    if ref_marker.ndim == 1:
        return ref_marker.astype(np.float32)
    if ref_marker.ndim == 2:
        # häufig: als (L,1) oder (1,L)
        if 1 in ref_marker.shape:
            return ref_marker.reshape(-1).astype(np.float32)
        # fallback: mitteln
        return np.mean(ref_marker, axis=1).astype(np.float32)
    raise ValueError(f"Unsupported ref_marker shape: {ref_marker.shape}")


def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
    out: List[RodSummaryQc] = []
    for r in range(n_rods):
        vals = [x for x in per_frame if x.rod_index == r]
        if not vals:
            out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
            continue
        y = np.array([v.y_trans_px for v in vals], dtype=np.float32)
        a = np.array([v.angle_combined_deg for v in vals], dtype=np.float32)
        out.append(
            RodSummaryQc(
                rod_index=r,
                n=int(len(vals)),
                y_trans_median_px=float(np.median(y)),
                y_trans_std_px=float(np.std(y)),
                angle_median_deg=float(np.median(a)),
                angle_std_deg=float(np.std(a)),
            )
        )
    return out


def _write_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rod_index",
                "frame_index_global",
                "corr_pos_int",
                "y_trans_px",
                "angle_combined_deg",
                "angle_gray_deg",
                "angle_gray_cut_deg",
                "phase_scaled_deg",
            ]
        )
        for r in per_frame:
            w.writerow(
                [
                    r.rod_index,
                    r.frame_index_global,
                    f"{r.corr_pos_int:.6f}",
                    f"{r.y_trans_px:.6f}",
                    f"{r.angle_combined_deg:.6f}",
                    f"{r.angle_gray_deg:.6f}",
                    f"{r.angle_gray_cut_deg:.6f}",
                    f"{r.phase_scaled_deg:.6f}",
                ]
            )

# STET BESSER IN IO.py
# def load_x_lines_json(artifacts_root: Path, calib_id: str) -> np.ndarray:
#     p = artifacts_root / "calibrations" / calib_id / "json" / "x_lines.json"
#     if not p.exists():
#         raise FileNotFoundError(f"x_lines.json not found: {p}")
#     obj = json.loads(p.read_text(encoding="utf-8"))
#     data = obj["x_lines"] if isinstance(obj, dict) and "x_lines" in obj else obj
#     return np.asarray(data, dtype=np.int32).reshape(-1)


def run_posthoc_qc(
    *,
    run_dir: Path,
    config: LiveQcConfig = LiveQcConfig(),
) -> LiveQcResult:
    """
    Hauptfunktion: QC nach Speicherung der RAW-Chunks.

    Erwartete Inputs:
      - run_dir/raw_chunks/*.npy  (Chunks mit Frames)
      - artifacts/calibrations/registry/active_calibration_pointer.json
      - artifacts/calibrations/<calib-id>/arrays/*.npy  (x_lines, o_m_list_mid, ref_marker, optional line_width)

    Outputs:
      - run_dir/metadata/qc_results.json (optional)
      - run_dir/metadata/qc_results.csv  (optional)
    """
    run_dir = Path(run_dir)
    artifacts_root = Path(config.artifacts_root)

    calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
    arrays = load_calibration_arrays(artifacts_root, calib_id)
    arrays_dir = get_arrays_dir(artifacts_root, calib_id)

    # x_lines aus JSON (weil nicht als npy in arrays vorhanden)
    # x_lines = load_x_lines_json(artifacts_root, calib_id).astype(np.int32).reshape(-1)  # TODO hier fallback, am besten in calibration auch als npy erstellen
    x_lines = load_x_lines_json(artifacts_root, calib_id)

    # TEMP: hardcoded legacy offsets (dtype explizit)
    o_m_list_mid = np.array(
        [230, 105 + 43.75, 94 + 43.75, 78 + 43.75, 106 + 43.75],
        dtype=np.float32
    ).reshape(-1)

    # TEMP: hardcoded reference marker (normalize erwartet ndarray)
    ref_marker_global = np.array(
        [17.875, 18.25, 22.375, 33.375, 53.75, 76.5, 84.75, 87.5, 80.375, 55., 21.875, 18., 22., 29.875, 49., 74.5,
         85.625, 88.375, 88.5, 89.25, 89.625, 89.75, 89.5, 89.625, 89.625, 89.125, 89., 88.875, 88.5, 88.375, 88.875,
         89.,
         88.875, 86.875, 73.25, 38.875, 20.875, 21.25, 26.625, 39.875, 66.25, 82., 87.625, 87.75, 77.25, 39.125, 18.25,
         21.875,
         25.875, 33.375, 61.625, 83.125, 89.375, 87.875, 82.25, 51.625, 14.875, 17.125, 18.625, 19.875, 19.25, 18.375,
         18.875, 22.75, 31.5, 51.5, 78.625, 85.5, 89.5, 89.25, 89.875, 90.25, 89.75, 88., 82., 57., 28.5, 27., 38.375],
        dtype=np.float32
    )
    ref_marker = _normalize_ref_marker(ref_marker_global)

    n_rods = int(x_lines.shape[0])
    if o_m_list_mid.shape[0] != n_rods:
        raise ValueError(f"Mismatch: x_lines has {n_rods} rods but o_m_list_mid has {o_m_list_mid.shape[0]}")

    line_width_px = config.line_width_px
    if "line_width_px" in arrays:
        try:
            line_width_px = _to_int_scalar(arrays["line_width_px"])
        except Exception:
            # wenn als Vektor gespeichert: nimm Median
            lw = arrays["line_width_px"].reshape(-1)
            line_width_px = int(np.median(lw))

    params = QcCvParams(
        o_m_list_mid=o_m_list_mid,
    )

    raw_chunks_dir = run_dir / config.raw_chunks_relpath
    chunks = index_raw_chunks(raw_chunks_dir)
    n_total = total_frames(chunks)
    sample_idx = select_frame_indices(n_total, config.sample_n_frames, config.sample_strategy)

    per_frame: List[RodFrameQc] = []

    for gi, frame_gray in load_frames_by_global_indices(chunks, sample_idx):
        # robuste Typen
        frame_gray = frame_gray.astype(np.float32)

        for r in range(n_rods):
            corr_pos_int, angle_combined, angle_gray, angle_gray_cut, phase_scaled = estimate_translation_and_rotation(
                frame_gray,
                x_line=int(x_lines[r]),
                line_width=int(line_width_px),
                ref_marker=ref_marker,
                rod_index=int(r),
                params=params,
            )
            y_trans_px = float(corr_pos_int + params.o_c)

            per_frame.append(
                RodFrameQc(
                    rod_index=int(r),
                    frame_index_global=int(gi),
                    corr_pos_int=float(corr_pos_int),
                    y_trans_px=float(y_trans_px),
                    angle_combined_deg=float(angle_combined),
                    angle_gray_deg=float(angle_gray),
                    angle_gray_cut_deg=float(angle_gray_cut),
                    phase_scaled_deg=float(phase_scaled),
                )
            )

    per_rod_summary = _summarize_per_rod(per_frame, n_rods)

    notes: Dict[str, Any] = {
        "n_total_frames": int(n_total),
        "n_sampled_frames": int(len(sample_idx)),
        "sample_strategy": config.sample_strategy,
        "line_width_px": int(line_width_px),
        "arrays_present": sorted(list(arrays.keys())),
    }

    result = LiveQcResult(
        calib_id=str(calib_id),
        run_dir=run_dir,
        arrays_dir=arrays_dir,
        per_frame=per_frame,
        per_rod_summary=per_rod_summary,
        notes=notes,
    )

    # write outputs
    metadata_dir = run_dir / config.metadata_relpath
    _ensure_dir(metadata_dir)

    if config.write_json:
        (metadata_dir / f"{config.out_basename}.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if config.write_csv:
        _write_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)

    return result


