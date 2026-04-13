from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Iterator, Tuple, Optional

import numpy as np

# NOTE: OpenCV wird für die Kalibrierung (remap) benötigt.
import cv2  # type: ignore

from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc

from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir
from foosball_skill_sequencing.common.registry import read_active_calibration_pointer

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    QcCvParams,
    estimate_and_log,
    PerRodPerFrame_Recorder,
    CV_LOG_HEADER,
    YMmCalibrationPerRod,
    AngleZeroPerRod,
    RodAngleZeroCalibration,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


# -----------------------
#   Fixed rod mapping for the 5 observed rods
# -----------------------

_FIXED_ROD_INDEX_TO_BAR_NAME: Dict[int, str] = {
    0: "bar_1_w",
    1: "bar_3_b",
    2: "bar_5_b",
    3: "bar_2_b",
    4: "bar_1_b",
}


# -----------------------
#   Helpers
# -----------------------

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _to_int_scalar(x: np.ndarray) -> int:
    if x.ndim == 0:
        return int(x.item())
    raise ValueError(f"Expected scalar array, got shape={x.shape}")


def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
    out: List[RodSummaryQc] = []
    for r in range(n_rods):
        vals_r = [x for x in per_frame if x.rod_index == r]
        if not vals_r:
            out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
            continue

        y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
        a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)

        out.append(
            RodSummaryQc(
                rod_index=r,
                n=int(len(vals_r)),
                y_trans_median_px=float(np.median(y_px)),
                y_trans_std_px=float(np.std(y_px)),
                angle_median_deg=float(np.median(a)),
                angle_std_deg=float(np.std(a)),
            )
        )
    return out


def _open_per_rod_recorders(log_dir: Path, n_rods: int, run_id: str) -> Dict[int, PerRodPerFrame_Recorder]:
    log_dir.mkdir(parents=True, exist_ok=True)
    recs: Dict[int, PerRodPerFrame_Recorder] = {}
    for r in range(n_rods):
        # p = log_dir / f"rod{r:02d}_cv_log.csv"
        bar_name = _FIXED_ROD_INDEX_TO_BAR_NAME.get(r, f"rod{r + 1:02d}")
        p = log_dir / f"{run_id}_{bar_name}_cv_log.csv"
        recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
    return recs


def _close_recorders(recs: Dict[int, PerRodPerFrame_Recorder]) -> None:
    for rec in recs.values():
        rec.close()


def _write_qc_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "rod_index",
                "frame_index_global",
                "corr_pos_int_px",
                "y_trans_px",
                "y_trans_mm",
                "angle_combined_deg",
                "angle_gray_corr_deg",
                "angle_gray_cut_corr_deg",
                "phase_corrected_deg",
            ]
        )
        for r in per_frame:
            w.writerow(
                [
                    r.rod_index,
                    r.frame_index_global,
                    f"{r.corr_pos_int:.6f}",
                    f"{r.y_trans_px:.6f}",
                    f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
                    f"{r.angle_combined_deg:.6f}",
                    f"{r.angle_gray_corr_deg:.6f}",
                    f"{r.angle_gray_cut_corr_deg:.6f}",
                    f"{r.phase_corrected_deg:.6f}",
                ]
            )


def _decode_name_array(arr: np.ndarray) -> List[str]:
    out: List[str] = []
    for v in arr.tolist():
        if isinstance(v, bytes):
            out.append(v.decode("utf-8"))
        else:
            out.append(str(v))
    return out


def _index_map_from_names(names: List[str]) -> Dict[str, int]:
    idx_map: Dict[str, int] = {}
    for i, name in enumerate(names):
        if name in idx_map:
            raise ValueError(f"Duplicate rod name '{name}' in calibration arrays")
        idx_map[name] = i
    return idx_map


def _check_required_bar_names_present(
    *,
    available_names: List[str],
    context: str,
) -> None:
    missing = [name for name in _FIXED_ROD_INDEX_TO_BAR_NAME.values() if name not in available_names]
    if missing:
        raise KeyError(
            f"{context} is missing required rod names: {missing}\n"
            f"Available names: {available_names}"
        )


class _RodYScalingAdapter:
    """
    Adapter für bereits vorhandene World-Scaling-Parameter:
        y_mm = (y_px - o_y_px) * k_y_mm_per_px

    Wird in YMmCalibrationPerRod abgelegt und nur über px_to_mm(...) verwendet.
    """

    def __init__(
        self,
        *,
        o_y_px: float,
        k_y_mm_per_px: float,
        y_min_mm: Optional[float] = None,
        y_max_mm: Optional[float] = None,
    ) -> None:
        self.o_y_px = float(o_y_px)
        self.k_y_mm_per_px = float(k_y_mm_per_px)
        self.y_min_mm = None if y_min_mm is None else float(y_min_mm)
        self.y_max_mm = None if y_max_mm is None else float(y_max_mm)

    def px_to_mm(self, y_px: float, *, clamp: bool = True) -> float:
        y_mm = (float(y_px) - self.o_y_px) * self.k_y_mm_per_px

        if not clamp or self.y_min_mm is None or self.y_max_mm is None:
            return float(y_mm)

        lo, hi = (
            (self.y_min_mm, self.y_max_mm)
            if self.y_min_mm <= self.y_max_mm
            else (self.y_max_mm, self.y_min_mm)
        )
        return float(np.clip(y_mm, lo, hi))


def _build_y_mm_calibration_from_active_world_scaling(
    *,
    artifacts_root: Path,
    world_scaling_id: str,
) -> YMmCalibrationPerRod:
    ws_arrays_dir = artifacts_root / "world_scaling" / str(world_scaling_id) / "arrays"
    if not ws_arrays_dir.exists():
        raise FileNotFoundError(f"Missing world scaling arrays dir: {ws_arrays_dir}")

    rod_names = _decode_name_array(np.load(ws_arrays_dir / "rod_names.npy", allow_pickle=False))
    o_y_px_rods = np.asarray(
        np.load(ws_arrays_dir / "o_y_px_rods.npy", allow_pickle=False),
        dtype=np.float32,
    ).reshape(-1)
    k_y_mm_per_px_rods = np.asarray(
        np.load(ws_arrays_dir / "k_y_mm_per_px_rods.npy", allow_pickle=False),
        dtype=np.float32,
    ).reshape(-1)

    if not (len(rod_names) == len(o_y_px_rods) == len(k_y_mm_per_px_rods)):
        raise ValueError(
            "World scaling arrays length mismatch:\n"
            f"len(rod_names)={len(rod_names)}, "
            f"len(o_y_px_rods)={len(o_y_px_rods)}, "
            f"len(k_y_mm_per_px_rods)={len(k_y_mm_per_px_rods)}"
        )

    y_min_mm_rods = None
    y_max_mm_rods = None
    y_min_mm_path = ws_arrays_dir / "y_min_mm_rods.npy"
    y_max_mm_path = ws_arrays_dir / "y_max_mm_rods.npy"

    if y_min_mm_path.exists() and y_max_mm_path.exists():
        y_min_mm_rods = np.asarray(np.load(y_min_mm_path, allow_pickle=False), dtype=np.float32).reshape(-1)
        y_max_mm_rods = np.asarray(np.load(y_max_mm_path, allow_pickle=False), dtype=np.float32).reshape(-1)

        if not (len(rod_names) == len(y_min_mm_rods) == len(y_max_mm_rods)):
            raise ValueError(
                "World scaling clamp arrays length mismatch:\n"
                f"len(rod_names)={len(rod_names)}, "
                f"len(y_min_mm_rods)={len(y_min_mm_rods)}, "
                f"len(y_max_mm_rods)={len(y_max_mm_rods)}"
            )

    _check_required_bar_names_present(
        available_names=rod_names,
        context=f"world scaling '{world_scaling_id}'",
    )

    name_to_idx = _index_map_from_names(rod_names)

    rods: Dict[int, Any] = {}
    for rod_index, bar_name in _FIXED_ROD_INDEX_TO_BAR_NAME.items():
        i = name_to_idx[bar_name]
        rods[int(rod_index)] = _RodYScalingAdapter(
            o_y_px=float(o_y_px_rods[i]),
            k_y_mm_per_px=float(k_y_mm_per_px_rods[i]),
            y_min_mm=float(y_min_mm_rods[i]) if y_min_mm_rods is not None else None,
            y_max_mm=float(y_max_mm_rods[i]) if y_max_mm_rods is not None else None,
        )

    return YMmCalibrationPerRod(rods=rods)


def _build_angle_zero_calibration_from_active_rod_calibration(
    *,
    artifacts_root: Path,
    rod_calib_id: str,
) -> AngleZeroPerRod:
    rc_arrays_dir = artifacts_root / "calibrations" / str(rod_calib_id) / "arrays"
    if not rc_arrays_dir.exists():
        raise FileNotFoundError(f"Missing rod calibration arrays dir: {rc_arrays_dir}")

    rod_names = _decode_name_array(np.load(rc_arrays_dir / "rod_names.npy", allow_pickle=False))
    rod_angle_zero_deg = np.asarray(
        np.load(rc_arrays_dir / "rod_angle_zero_deg.npy", allow_pickle=False),
        dtype=np.float32,
    ).reshape(-1)

    if len(rod_names) != len(rod_angle_zero_deg):
        raise ValueError(
            "Rod calibration arrays length mismatch:\n"
            f"len(rod_names)={len(rod_names)}, "
            f"len(rod_angle_zero_deg)={len(rod_angle_zero_deg)}"
        )

    _check_required_bar_names_present(
        available_names=rod_names,
        context=f"rod calibration '{rod_calib_id}'",
    )

    name_to_idx = _index_map_from_names(rod_names)

    rods: Dict[int, RodAngleZeroCalibration] = {}
    for rod_index, bar_name in _FIXED_ROD_INDEX_TO_BAR_NAME.items():
        i = name_to_idx[bar_name]
        rods[int(rod_index)] = RodAngleZeroCalibration(
            angle_zero_deg=float(rod_angle_zero_deg[i])
        )

    return AngleZeroPerRod(rods=rods)


# -----------------------
#   CV config (YAML)
# -----------------------

def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
    cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")

    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")

    return cfg


def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int]:
    """
    Baut:
      - params (QcCvParams) aus YAML
      - ref_marker (1D float32)
      - line_width_px default aus YAML
    ACHTUNG: n_rods NICHT aus YAML erzwingen, sondern später aus x_lines (Calibration Arrays).
    """
    for k in ("ref_marker", "o_m_list_mid"):
        if k not in cfg:
            raise KeyError(f"cv_config.yaml missing required key: {k}")

    ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
    o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
    line_width_px = int(cfg.get("line_width", 10))

    params = QcCvParams(
        o_c=float(cfg.get("o_c", 40.0)),
        n_b=int(cfg.get("n_b", 3)),
        n_ph=int(cfg.get("n_ph", 5)),
        s_m=float(cfg.get("s_m_all", 13.0)),
        o_m_list_mid=o_m_list_mid,
        d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
        d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
        T_s_1=float(cfg.get("T_s_1", 16.0)),
        phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
        dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
        dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
    )

    return params, ref_marker, line_width_px


# -----------------------
#   Main (offline CV pass)
# -----------------------

def iter_frames_from_raw_chunks(
    chunks_dir: Path,
    *,
    show_progress: bool = False,
    progress_every_s: float = 0.5,
    mmap: bool = True,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Iteriert alle Frames in raw_chunks/chunk_*.npy in globaler Reihenfolge.
    Gibt (frame_idx_global, frame_gray_uint8_or_uint16) zurück.

    RAM-schonend:
      - mit mmap=True wird jeder Chunk via np.load(..., mmap_mode="r") gemappt,
        sodass nicht der ganze Chunk in den RAM geladen wird.
    """
    chunks_dir = Path(chunks_dir)
    chunk_paths = sorted(chunks_dir.glob("chunk_*.npy"))
    if not chunk_paths:
        raise FileNotFoundError(f"No chunk_*.npy found in {chunks_dir}")

    # 1) total_frames bestimmen
    total_frames = 0
    for cp in chunk_paths:
        try:  #         # arr = np.load(cp, mmap_mode="r" if mmap else None, allow_pickle=False)
            arr = np.load(cp, mmap_mode="r" if mmap else None, allow_pickle=False)
        except ValueError:
            arr = np.load(cp, allow_pickle=True)
        if arr.ndim != 3:
            raise ValueError(f"Chunk has unexpected shape {arr.shape} in {cp} (expected (N,H,W))")
        total_frames += int(arr.shape[0])

    # 2) Iteration + optional progress
    frame_idx = 0
    t_start = time.time()
    last_print = 0.0

    for cp in chunk_paths:
        arr = np.load(cp, mmap_mode="r" if mmap else None, allow_pickle=False)

        for i in range(int(arr.shape[0])):
            frame = arr[i]
            yield frame_idx, frame

            frame_idx += 1

            if show_progress:
                now = time.time()
                if (now - last_print) > progress_every_s or frame_idx == total_frames:
                    elapsed = now - t_start
                    progress = frame_idx / total_frames if total_frames > 0 else 1.0
                    eta = (elapsed / frame_idx) * (total_frames - frame_idx) if frame_idx > 0 else 0.0
                    print(
                        f"[RUN_CV] {frame_idx:6d}/{total_frames} "
                        f"({progress:6.2%}) | elapsed {elapsed:6.1f}s | ETA {eta:6.1f}s",
                        end="\r",
                        flush=True,
                    )
                    last_print = now

    if show_progress:
        print()


# def run_posthoc_qc(
#     *,
#     run_dir: Path,
#     config: LiveQcConfig = LiveQcConfig(),
# ) -> LiveQcResult:
def run_posthoc_qc(
        *,
        run_dir: Path,
        config: LiveQcConfig = LiveQcConfig(),
        output_dir: Path | None = None,
    ) -> LiveQcResult:
    """
    Offline CV-Auswertung (KEIN live):
      - Iteriert ALLE Frames aus <run_dir>/raw_chunks/chunk_*.npy (RAM-schonend via mmap)
      - Kalibriert jeden Frame mit combined_map (cv2.remap)
      - Ruft pro Frame und pro Rod estimate_and_log(...) auf (schreibt cv_logs.csv)
      - Erstellt zusätzlich qc_results.{json,csv} (kompakte Auswertung: Translation/Rotation pro Rod×Frame + Summary)

    Erwartete Calibration Arrays in artifacts/calibrations/<calib_id>/arrays:
      - combined_map.npy
      - x_lines.npy
      - optional: line_width_px.npy (sonst YAML default)
    """
    run_dir = Path(run_dir)

    cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
    _ensure_dir(cv_logging_csv.parent)

    # ---------- CV params aus YAML ----------
    cv_cfg = _load_cv_config_yaml(REPO_ROOT)
    params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)

    # ---------- Calibration Arrays ----------
    artifacts_root = (
        (REPO_ROOT / config.artifacts_root).resolve()
        if not Path(config.artifacts_root).is_absolute()
        else Path(config.artifacts_root)
    )
    calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
    arrays = load_calibration_arrays(artifacts_root, calib_id)
    arrays_dir = get_arrays_dir(artifacts_root, calib_id)

    if "combined_map" not in arrays:
        raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
    if "x_lines" not in arrays:
        raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")

    combined_map = np.asarray(arrays["combined_map"])
    x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
    n_rods = int(x_lines.shape[0])

    if n_rods != len(_FIXED_ROD_INDEX_TO_BAR_NAME):
        raise ValueError(
            f"Expected exactly {len(_FIXED_ROD_INDEX_TO_BAR_NAME)} observed rods, got {n_rods} from x_lines."
        )

    if params.o_m_list_mid is None:
        raise ValueError("params.o_m_list_mid is None (required).")
    if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
        raise ValueError(
            f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
            f"but x_lines has {n_rods} rods."
        )

    line_width_px = int(line_width_yaml)
    if "line_width_px" in arrays:
        try:
            line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
        except Exception:
            lw = np.asarray(arrays["line_width_px"]).reshape(-1)
            line_width_px = int(np.median(lw))

    interpolation = "linear"
    interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST

    # ---------- Optional: y-mm + angle-zero calibration ----------
    y_mm_calib: Optional[YMmCalibrationPerRod] = None
    angle_zero_calib: Optional[AngleZeroPerRod] = None
    rod_calib_id: Optional[str] = None
    world_scaling_id: Optional[str] = None

    try:
        pointer = read_active_calibration_pointer()
        if pointer is None:
            raise RuntimeError("No active calibration pointer found")

        world_scaling_id = getattr(pointer, "world_scaling_id", None)
        rod_calib_id = getattr(pointer, "rod_calib_id", None)

        if not world_scaling_id:
            raise KeyError("Active calibration pointer has no world_scaling_id")
        if not rod_calib_id:
            raise KeyError("Active calibration pointer has no rod_calib_id")

        y_mm_calib = _build_y_mm_calibration_from_active_world_scaling(
            artifacts_root=artifacts_root,
            world_scaling_id=str(world_scaling_id),
        )
        angle_zero_calib = _build_angle_zero_calibration_from_active_rod_calibration(
            artifacts_root=artifacts_root,
            rod_calib_id=str(rod_calib_id),
        )
    except Exception as e:
        print(f"[RUN_CV] calibration fallback: disabling y_mm/zero-angle because: {e}")
        y_mm_calib = None
        angle_zero_calib = None

    # ---------- Iterate ALL frames ----------
    raw_chunks_dir = run_dir / config.raw_chunks_relpath
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")

    per_frame: List[RodFrameQc] = []

    # layout = infer_layout_from_run_dir(run_dir)
    # log_dir = layout.derived.rod_cv_logs_dir
    layout = None
    if output_dir is None:
        layout = infer_layout_from_run_dir(run_dir)
        derived_dir = layout.derived.run_dir
    else:
        derived_dir = Path(output_dir).expanduser().resolve()
        derived_dir.mkdir(parents=True, exist_ok=True)

    log_dir = derived_dir / "rod_cv_logs"

    recs = _open_per_rod_recorders(log_dir, n_rods, run_dir.name)

    try:
        for gi, frame_raw in iter_frames_from_raw_chunks(raw_chunks_dir, mmap=True, show_progress=True):
            frame_raw = np.ascontiguousarray(frame_raw)
            frame_cal = cv2.remap(frame_raw, combined_map, None, interp)
            frame_gray = frame_cal.astype(np.float32)

            for r in range(n_rods):
                outputs = estimate_and_log(
                    recs[r],
                    run_id=run_dir.name,
                    frame_idx=int(gi),
                    timestamp_ns=None,
                    img_gray=frame_gray,
                    x_line=int(x_lines[r]),
                    line_width=int(line_width_px),
                    ref_marker=ref_marker,
                    rod_index=int(r),
                    params=params,
                    y_trans_hint=0.0,
                    y_mm_calib=y_mm_calib,
                    angle_zero_calib=angle_zero_calib,
                )

                pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
                y_trans_px = float(pos_int_px + params.o_c)

                per_frame.append(
                    RodFrameQc(
                        rod_index=int(r),
                        frame_index_global=int(gi),
                        corr_pos_int=float(pos_int_px),
                        y_trans_px=float(y_trans_px),
                        y_trans_mm=float(y_trans_mm),
                        angle_combined_deg=float(angle_combined),
                        angle_gray_corr_deg=float(angle_gray_corr),
                        angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
                        phase_corrected_deg=float(phase_corrected),
                    )
                )
    finally:
        _close_recorders(recs)

    # ---------- Summaries / Outputs ----------
    per_rod_summary = _summarize_per_rod(per_frame, n_rods)

    notes: Dict[str, Any] = {
        "repo_root": str(REPO_ROOT),
        "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
        "cv_logging_csv": str(cv_logging_csv),
        "run_dir": str(run_dir),
        "calib_id": str(calib_id),
        "arrays_dir": str(arrays_dir),
        "arrays_present": sorted(list(arrays.keys())),
        "n_frames_processed": int(len(per_frame) // max(1, n_rods)),
        "n_rods": int(n_rods),
        "x_lines": x_lines.astype(int).tolist(),
        "line_width_px": int(line_width_px),
        "interpolation": interpolation,
        "y_mm_calib_enabled": bool(y_mm_calib is not None),
        "world_scaling_id": str(world_scaling_id) if world_scaling_id else None,
        "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
        "angle_zero_calib_enabled": bool(angle_zero_calib is not None),
        "calibration_applied": True,
    }

    result = LiveQcResult(
        calib_id=str(calib_id),
        run_dir=run_dir,
        arrays_dir=arrays_dir,
        per_frame=per_frame,
        per_rod_summary=per_rod_summary,
        notes=notes,
    )

    # derived_dir = layout.derived.run_dir
    # _ensure_dir(derived_dir)
    _ensure_dir(derived_dir)

    if config.write_json:
        (derived_dir / f"{config.out_basename}.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if config.write_csv:
        _write_qc_csv(derived_dir / f"{config.out_basename}.csv", per_frame)

    return result


































# from __future__ import annotations
#
# import csv
# import json
# import math
# import time
# from pathlib import Path
# from typing import Any, Dict, List, Iterator, Tuple
#
# import numpy as np
#
# # NOTE: OpenCV wird für die Kalibrierung (remap) benötigt.
# import cv2  # type: ignore
#
# from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
#
# from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir
# from foosball_skill_sequencing.common.registry import read_active_calibration_pointer
# # from foosball_skill_sequencing.calibration.rod_range_calibration.io import load_rod_calibration_arrays
#
# from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
#     QcCvParams,
#     estimate_and_log,
#     PerRodPerFrame_Recorder,
#     CV_LOG_HEADER,
#     YMmCalibrationPerRod,
#     RodYCalibration,
#     AngleZeroPerRod,
#     RodAngleZeroCalibration,
# )
#
# REPO_ROOT = Path(__file__).resolve().parents[4]
#
#
# # -----------------------
# #   Helpers
# # -----------------------
#
# def _ensure_dir(p: Path) -> None:
#     p.mkdir(parents=True, exist_ok=True)
#
#
# def _to_int_scalar(x: np.ndarray) -> int:
#     if x.ndim == 0:
#         return int(x.item())
#     raise ValueError(f"Expected scalar array, got shape={x.shape}")
#
#
# def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
#     out: List[RodSummaryQc] = []
#     for r in range(n_rods):
#         vals_r = [x for x in per_frame if x.rod_index == r]
#         if not vals_r:
#             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
#             continue
#
#         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
#         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
#
#         out.append(
#             RodSummaryQc(
#                 rod_index=r,
#                 n=int(len(vals_r)),
#                 y_trans_median_px=float(np.median(y_px)),
#                 y_trans_std_px=float(np.std(y_px)),
#                 angle_median_deg=float(np.median(a)),
#                 angle_std_deg=float(np.std(a)),
#             )
#         )
#     return out
#
#
# def _open_per_rod_recorders(log_dir: Path, n_rods: int) -> Dict[int, PerRodPerFrame_Recorder]:
#     log_dir.mkdir(parents=True, exist_ok=True)
#     recs: Dict[int, PerRodPerFrame_Recorder] = {}
#     for r in range(n_rods):
#         p = log_dir / f"rod{r:02d}_cv_log.csv"
#         recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
#     return recs
#
# def _close_recorders(recs: Dict[int, PerRodPerFrame_Recorder]) -> None:
#     for rec in recs.values():
#         rec.close()
#
#
# def _write_qc_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
#     import csv
#
#     with path.open("w", newline="", encoding="utf-8") as f:
#         w = csv.writer(f)
#         w.writerow(
#             [
#                 "rod_index",
#                 "frame_index_global",
#                 "corr_pos_int_px",
#                 "y_trans_px",
#                 "y_trans_mm",
#                 "angle_combined_deg",
#                 "angle_gray_corr_deg",
#                 "angle_gray_cut_corr_deg",
#                 "phase_corrected_deg",
#             ]
#         )
#         for r in per_frame:
#             w.writerow(
#                 [
#                     r.rod_index,
#                     r.frame_index_global,
#                     f"{r.corr_pos_int:.6f}",
#                     f"{r.y_trans_px:.6f}",
#                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
#                     f"{r.angle_combined_deg:.6f}",
#                     f"{r.angle_gray_corr_deg:.6f}",
#                     f"{r.angle_gray_cut_corr_deg:.6f}",
#                     f"{r.phase_corrected_deg:.6f}",
#                 ]
#             )
#
#
# _FIXED_ROD_INDEX_TO_BAR_NAME: Dict[int, str] = {
#     0: "bar_1_w",
#     1: "bar_3_b",
#     2: "bar_5_b",
#     3: "bar_2_b",
#     4: "bar_1_b",
# }
#
#
# def _pointer_get(pointer: Any, key: str) -> Any:
#     if isinstance(pointer, dict):
#         return pointer.get(key, None)
#     return getattr(pointer, key, None)
#
#
# def _decode_name_array(arr: np.ndarray) -> List[str]:
#     out: List[str] = []
#     for v in arr.tolist():
#         if isinstance(v, bytes):
#             out.append(v.decode("utf-8"))
#         else:
#             out.append(str(v))
#     return out
#
#
# def _index_map_from_names(names: List[str]) -> Dict[str, int]:
#     idx_map: Dict[str, int] = {}
#     for i, name in enumerate(names):
#         if name in idx_map:
#             raise ValueError(f"Duplicate rod name '{name}' in calibration arrays")
#         idx_map[name] = i
#     return idx_map
#
#
# class _RodYScalingAdapter:
#     """
#     Lokaler Adapter für die bereits vorhandenen world-scaling Parameter:
#         y_mm = (y_px - o_y_px) * k_y_mm_per_px
#     """
#     def __init__(
#         self,
#         *,
#         o_y_px: float,
#         k_y_mm_per_px: float,
#         y_min_mm: float | None = None,
#         y_max_mm: float | None = None,
#     ) -> None:
#         self.o_y_px = float(o_y_px)
#         self.k_y_mm_per_px = float(k_y_mm_per_px)
#         self.y_min_mm = None if y_min_mm is None else float(y_min_mm)
#         self.y_max_mm = None if y_max_mm is None else float(y_max_mm)
#
#     def px_to_mm(self, y_px: float, *, clamp: bool = True) -> float:
#         y_mm = (float(y_px) - self.o_y_px) * self.k_y_mm_per_px
#
#         if not clamp or self.y_min_mm is None or self.y_max_mm is None:
#             return float(y_mm)
#
#         lo, hi = (
#             (self.y_min_mm, self.y_max_mm)
#             if self.y_min_mm <= self.y_max_mm
#             else (self.y_max_mm, self.y_min_mm)
#         )
#         return float(np.clip(y_mm, lo, hi))
#
#
# def _build_y_mm_calibration_from_active_world_scaling(
#     *,
#     artifacts_root: Path,
# ) -> YMmCalibrationPerRod:
#     pointer = read_active_calibration_pointer()
#     world_scaling_id = _pointer_get(pointer, "world_scaling_id")
#     if world_scaling_id is None:
#         raise KeyError("Active calibration pointer has no world_scaling_id")
#
#     ws_arrays_dir = artifacts_root / "world_scaling" / str(world_scaling_id) / "arrays"
#     if not ws_arrays_dir.exists():
#         raise FileNotFoundError(f"Missing world scaling arrays dir: {ws_arrays_dir}")
#
#     rod_names = _decode_name_array(np.load(ws_arrays_dir / "rod_names.npy", allow_pickle=False))
#     o_y_px_rods = np.asarray(np.load(ws_arrays_dir / "o_y_px_rods.npy", allow_pickle=False), dtype=np.float32).reshape(-1)
#     k_y_mm_per_px_rods = np.asarray(np.load(ws_arrays_dir / "k_y_mm_per_px_rods.npy", allow_pickle=False), dtype=np.float32).reshape(-1)
#
#     if not (len(rod_names) == len(o_y_px_rods) == len(k_y_mm_per_px_rods)):
#         raise ValueError(
#             "World scaling arrays length mismatch:\n"
#             f"len(rod_names)={len(rod_names)}, "
#             f"len(o_y_px_rods)={len(o_y_px_rods)}, "
#             f"len(k_y_mm_per_px_rods)={len(k_y_mm_per_px_rods)}"
#         )
#
#     y_min_mm_rods = None
#     y_max_mm_rods = None
#
#     if (ws_arrays_dir / "y_min_mm_rods.npy").exists() and (ws_arrays_dir / "y_max_mm_rods.npy").exists():
#         y_min_mm_rods = np.asarray(np.load(ws_arrays_dir / "y_min_mm_rods.npy", allow_pickle=False), dtype=np.float32).reshape(-1)
#         y_max_mm_rods = np.asarray(np.load(ws_arrays_dir / "y_max_mm_rods.npy", allow_pickle=False), dtype=np.float32).reshape(-1)
#
#     name_to_idx = _index_map_from_names(rod_names)
#
#     missing = [name for name in _FIXED_ROD_INDEX_TO_BAR_NAME.values() if name not in name_to_idx]
#     if missing:
#         raise KeyError(
#             f"World scaling is missing required rod names: {missing}\n"
#             f"Available names: {rod_names}"
#         )
#
#     rods: Dict[int, Any] = {}
#     for rod_index, bar_name in _FIXED_ROD_INDEX_TO_BAR_NAME.items():
#         i = name_to_idx[bar_name]
#         rods[int(rod_index)] = _RodYScalingAdapter(
#             o_y_px=float(o_y_px_rods[i]),
#             k_y_mm_per_px=float(k_y_mm_per_px_rods[i]),
#             y_min_mm=float(y_min_mm_rods[i]) if y_min_mm_rods is not None else None,
#             y_max_mm=float(y_max_mm_rods[i]) if y_max_mm_rods is not None else None,
#         )
#
#     return YMmCalibrationPerRod(rods=rods)  # runtime okay, weil nur px_to_mm(...) benutzt wird
#
#
# def _build_angle_zero_calibration_from_active_rod_calibration(
#     *,
#     artifacts_root: Path,
# ) -> AngleZeroPerRod:
#     pointer = read_active_calibration_pointer()
#     rod_calib_id = _pointer_get(pointer, "rod_calib_id")
#     if rod_calib_id is None:
#         raise KeyError("Active calibration pointer has no rod_calib_id")
#
#     rc_arrays_dir = artifacts_root / "calibrations" / str(rod_calib_id) / "arrays"
#     if not rc_arrays_dir.exists():
#         raise FileNotFoundError(f"Missing rod calibration arrays dir: {rc_arrays_dir}")
#
#     rod_names = _decode_name_array(np.load(rc_arrays_dir / "rod_names.npy", allow_pickle=False))
#     rod_angle_zero_deg = np.asarray(np.load(rc_arrays_dir / "rod_angle_zero_deg.npy", allow_pickle=False), dtype=np.float32).reshape(-1)
#
#     if len(rod_names) != len(rod_angle_zero_deg):
#         raise ValueError(
#             "Rod calibration arrays length mismatch:\n"
#             f"len(rod_names)={len(rod_names)}, "
#             f"len(rod_angle_zero_deg)={len(rod_angle_zero_deg)}"
#         )
#
#     name_to_idx = _index_map_from_names(rod_names)
#
#     missing = [name for name in _FIXED_ROD_INDEX_TO_BAR_NAME.values() if name not in name_to_idx]
#     if missing:
#         raise KeyError(
#             f"Rod calibration is missing required rod names: {missing}\n"
#             f"Available names: {rod_names}"
#         )
#
#     rods: Dict[int, RodAngleZeroCalibration] = {}
#     for rod_index, bar_name in _FIXED_ROD_INDEX_TO_BAR_NAME.items():
#         i = name_to_idx[bar_name]
#         rods[int(rod_index)] = RodAngleZeroCalibration(
#             angle_zero_deg=float(rod_angle_zero_deg[i])
#         )
#
#     return AngleZeroPerRod(rods=rods)
#
#
# # -----------------------
# #   CV config (YAML)
# # -----------------------
#
# def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
#     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
#     if not cfg_path.exists():
#         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
#
#     try:
#         import yaml  # type: ignore
#     except Exception as e:
#         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
#
#     with cfg_path.open("r", encoding="utf-8") as f:
#         cfg = yaml.safe_load(f)
#
#     if not isinstance(cfg, dict):
#         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
#
#     return cfg
#
#
# def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int]:
#     """
#     Baut:
#       - params (QcCvParams) aus YAML
#       - ref_marker (1D float32)
#       - line_width_px default aus YAML
#     ACHTUNG: n_rods NICHT aus YAML erzwingen, sondern später aus x_lines (Calibration Arrays).
#     """
#     for k in ("ref_marker", "o_m_list_mid"):
#         if k not in cfg:
#             raise KeyError(f"cv_config.yaml missing required key: {k}")
#
#     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
#     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
#     line_width_px = int(cfg.get("line_width", 10))
#
#     params = QcCvParams(
#         o_c=float(cfg.get("o_c", 40.0)),
#         n_b=int(cfg.get("n_b", 3)),
#         n_ph=int(cfg.get("n_ph", 5)),
#         s_m=float(cfg.get("s_m_all", 13.0)),
#         o_m_list_mid=o_m_list_mid,
#         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
#         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
#         T_s_1=float(cfg.get("T_s_1", 16.0)),
#         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
#         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
#         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
#     )
#
#     return params, ref_marker, line_width_px
#
#
# # -----------------------
# #   Main (offline CV pass)
# # -----------------------
#
# def iter_frames_from_raw_chunks(
#     chunks_dir: Path,
#     *,
#     show_progress: bool = False,
#     progress_every_s: float = 0.5,
#     mmap: bool = True,
# ) -> Iterator[Tuple[int, np.ndarray]]:
#     """
#     Iteriert alle Frames in raw_chunks/chunk_*.npy in globaler Reihenfolge.
#     Gibt (frame_idx_global, frame_gray_uint8_or_uint16) zurück.
#
#     RAM-schonend:
#       - mit mmap=True wird jeder Chunk via np.load(..., mmap_mode="r") gemappt,
#         sodass nicht der ganze Chunk in den RAM geladen wird.
#     """
#     chunks_dir = Path(chunks_dir)
#     chunk_paths = sorted(chunks_dir.glob("chunk_*.npy"))
#     if not chunk_paths:
#         raise FileNotFoundError(f"No chunk_*.npy found in {chunks_dir}")
#
#     # 1) total_frames bestimmen
#     total_frames = 0
#     for cp in chunk_paths:
#         arr = np.load(cp, mmap_mode="r" if mmap else None, allow_pickle=False)
#         if arr.ndim != 3:
#             raise ValueError(f"Chunk has unexpected shape {arr.shape} in {cp} (expected (N,H,W))")
#         total_frames += int(arr.shape[0])
#
#     # 2) Iteration + optional progress
#     frame_idx = 0
#     t_start = time.time()
#     last_print = 0.0
#
#     for cp in chunk_paths:
#         arr = np.load(cp, mmap_mode="r" if mmap else None, allow_pickle=False)  # shape: (N,H,W)
#
#         for i in range(int(arr.shape[0])):
#             frame = arr[i]  # view (bei mmap) oder array (ohne mmap)
#
#             # IMPORTANT:
#             # frame ist ggf. nicht contiguous; für OpenCV-remap ist contiguous oft sicherer.
#             # -> erst im Caller vor remap: np.ascontiguousarray(frame)
#             yield frame_idx, frame
#
#             frame_idx += 1
#
#             if show_progress:
#                 now = time.time()
#                 if (now - last_print) > progress_every_s or frame_idx == total_frames:
#                     elapsed = now - t_start
#                     progress = frame_idx / total_frames if total_frames > 0 else 1.0
#                     eta = (elapsed / frame_idx) * (total_frames - frame_idx) if frame_idx > 0 else 0.0
#                     print(
#                         f"[RUN_CV] {frame_idx:6d}/{total_frames} "
#                         f"({progress:6.2%}) | elapsed {elapsed:6.1f}s | ETA {eta:6.1f}s",
#                         end="\r",
#                         flush=True,
#                     )
#                     last_print = now
#
#     if show_progress:
#         print()  # newline after progress
#
#
#
# def run_posthoc_qc(
#     *,
#     run_dir: Path,
#     config: LiveQcConfig = LiveQcConfig(),
# ) -> LiveQcResult:
#     """
#     Offline CV-Auswertung (KEIN live):
#       - Iteriert ALLE Frames aus <run_dir>/raw_chunks/chunk_*.npy (RAM-schonend via mmap)
#       - Kalibriert jeden Frame mit combined_map (cv2.remap)
#       - Ruft pro Frame und pro Rod estimate_and_log(...) auf (schreibt cv_logs.csv)
#       - Erstellt zusätzlich qc_results.{json,csv} (kompakte Auswertung: Translation/Rotation pro Rod×Frame + Summary)
#
#     Erwartete Calibration Arrays in artifacts/calibrations/<calib_id>/arrays:
#       - combined_map.npy
#       - x_lines.npy
#       - optional: line_width_px.npy (sonst YAML default)
#       - optional: interpolation in metadata (hier: default linear; falls du es gespeichert hast, kannst du es nachziehen)
#     """
#     run_dir = Path(run_dir)
#
#     # ---------- Log-Pfad (wie gewünscht) ----------
#     cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
#     _ensure_dir(cv_logging_csv.parent)
#
#     # ---------- CV params aus YAML ----------
#     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
#     params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)
#
#     # ---------- Calibration Arrays ----------
#     artifacts_root = (REPO_ROOT / config.artifacts_root).resolve() if not Path(config.artifacts_root).is_absolute() else Path(config.artifacts_root)
#     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
#     arrays = load_calibration_arrays(artifacts_root, calib_id)
#     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
#
#
#
#     # Pflicht: combined_map + x_lines
#     if "combined_map" not in arrays:
#         raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
#     if "x_lines" not in arrays:
#         raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")
#
#     combined_map = np.asarray(arrays["combined_map"])
#     x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
#     n_rods = int(x_lines.shape[0])
#     if x_lines.shape[0] != n_rods:
#         raise ValueError("x_lines length mismatch")
#
#     # Sanity: params.o_m_list_mid muss zu n_rods passen
#     if params.o_m_list_mid is None:
#         raise ValueError("params.o_m_list_mid is None (required).")
#     if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
#         raise ValueError(
#             f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
#             f"but x_lines has {n_rods} rods."
#         )
#
#     # line_width: YAML default, arrays override falls vorhanden
#     line_width_px = int(line_width_yaml)
#     if "line_width_px" in arrays:
#         try:
#             line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
#         except Exception:
#             lw = np.asarray(arrays["line_width_px"]).reshape(-1)
#             line_width_px = int(np.median(lw))
#
#     # interpolation: default linear (du kannst es später aus calibration metadata ziehen)
#     interpolation = "linear"
#     interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST
#
#     # y-mm calibration aus aktivem world-scaling
#     # zero-angle calibration aus aktiver rod-calibration
#     y_mm_calib: YMmCalibrationPerRod | None = None
#     angle_zero_calib: AngleZeroPerRod | None = None
#     rod_calib_id: str | None = None
#
#     pointer = read_active_calibration_pointer()
#     rod_calib_id = _pointer_get(pointer, "rod_calib_id")
#
#     try:
#         y_mm_calib = _build_y_mm_calibration_from_active_world_scaling(
#             artifacts_root=artifacts_root,
#         )
#         angle_zero_calib = _build_angle_zero_calibration_from_active_rod_calibration(
#             artifacts_root=artifacts_root,
#         )
#     except Exception as e:
#         print(f"[RUN_CV] calibration fallback: disabling y_mm/zero-angle because: {e}")
#         y_mm_calib = None
#         angle_zero_calib = None
#
# # # ----
# #     # y-mm + angle-zero calibration (optional; comes from rod_range_calibration)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     angle_zero_calib: AngleZeroPerRod | None = None
# #     rod_calib_id: str | None = None
# #
# #     # pointer = read_active_calibration_pointer(artifacts_root / config.registry_relpath)
# #     pointer = read_active_calibration_pointer()
# #     rod_calib_id = pointer.rod_calib_id
# #
# #     try:
# #         # rod_calib_id = read_active_rod_calibration_id(artifacts_root, config.registr#y_relpath)
# #         rod_arrays = load_rod_calibration_arrays(rod_calib_id=rod_calib_id, artifacts_root=artifacts_root)
# #
# #         y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
# #         y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
# #         y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
# #         y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
# #         angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)
# #
# #         if y_min_px.shape[0] == n_rods:
# #             y_mm_calib = YMmCalibrationPerRod(
# #                 rods={
# #                     int(r): RodYCalibration(
# #                         y_min_px=float(y_min_px[r]),
# #                         y_max_px=float(y_max_px[r]),
# #                         y_min_mm=float(y_min_mm[r]),
# #                         y_max_mm=float(y_max_mm[r]),
# #                     )
# #                     for r in range(n_rods)
# #                 }
# #             )
# #             angle_zero_calib = AngleZeroPerRod(
# #                 rods={int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r])) for r in range(n_rods)}
# #             )
# #         else:
# #             # silently disable if mismatch (keeps CV runnable)
# #             y_mm_calib = None
# #             angle_zero_calib = None
# #     except Exception:
# #         # Rod calibration is optional
# #         y_mm_calib = None
# #         angle_zero_calib = None
# # # -----
#
#     # ---------- Iterate ALL frames ----------
#     raw_chunks_dir = run_dir / config.raw_chunks_relpath
#     if not raw_chunks_dir.exists():
#         raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")
#
#     per_frame: List[RodFrameQc] = []
#
#     # --- neues Layout: CV-Logs unter data/derived/.../<run-id>/rod_cv_logs/
#     layout = infer_layout_from_run_dir(run_dir)
#     log_dir = layout.derived.rod_cv_logs_dir
#     recs = _open_per_rod_recorders(log_dir, n_rods)
#
#     try:
#         for gi, frame_raw in iter_frames_from_raw_chunks(raw_chunks_dir, mmap=True, show_progress=True):
#             # 1) ensure contiguous for OpenCV remap
#             frame_raw = np.ascontiguousarray(frame_raw)
#
#             # 2) calibrate frame (undistort + homography via combined_map)
#             frame_cal = cv2.remap(frame_raw, combined_map, None, interp)
#
#             # 3) algorithms expects float32 grayscale 2D
#             frame_gray = frame_cal.astype(np.float32)
#
#             # 4) per rod: estimate + log
#             for r in range(n_rods):
#                 outputs = estimate_and_log(
#                     recs[r],  # <-- pro Rod eigener Recorder
#                     run_id=run_dir.name,
#                     frame_idx=int(gi),
#                     timestamp_ns=None,
#                     img_gray=frame_gray,
#                     x_line=int(x_lines[r]),
#                     line_width=int(line_width_px),
#                     ref_marker=ref_marker,
#                     rod_index=int(r),
#                     params=params,
#                     y_trans_hint=0.0,
#                     y_mm_calib=y_mm_calib,
#                     angle_zero_calib=angle_zero_calib,
#                 )
#
#                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
#                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
#
#                 # y_trans_px ist *definiert* als pos_int_px + o_c (gleiches wie dbg["y_trans"])
#                 y_trans_px = float(pos_int_px + params.o_c)
#
#                 per_frame.append(
#                     RodFrameQc(
#                         rod_index=int(r),
#                         frame_index_global=int(gi),
#                         corr_pos_int=float(pos_int_px),
#                         y_trans_px=float(y_trans_px),
#                         y_trans_mm=float(y_trans_mm),
#                         angle_combined_deg=float(angle_combined),
#                         angle_gray_corr_deg=float(angle_gray_corr),
#                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
#                         phase_corrected_deg=float(phase_corrected),
#                     )
#                 )
#     finally:
#         _close_recorders(recs)
#
#     # ---------- Summaries / Outputs ----------
#     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
#
#     notes: Dict[str, Any] = {
#         "repo_root": str(REPO_ROOT),
#         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
#         "cv_logging_csv": str(cv_logging_csv),
#         "run_dir": str(run_dir),
#         "calib_id": str(calib_id),
#         "arrays_dir": str(arrays_dir),
#         "arrays_present": sorted(list(arrays.keys())),
#         "n_frames_processed": int(len(per_frame) // max(1, n_rods)),
#         "n_rods": int(n_rods),
#         "x_lines": x_lines.astype(int).tolist(),
#         "line_width_px": int(line_width_px),
#         "interpolation": interpolation,
#         "y_mm_calib_enabled": bool(y_mm_calib is not None),
#         "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
#         "angle_zero_calib_enabled": bool(angle_zero_calib is not None),
#         "calibration_applied": True,
#     }
#
#     result = LiveQcResult(
#         calib_id=str(calib_id),
#         run_dir=run_dir,
#         arrays_dir=arrays_dir,
#         per_frame=per_frame,
#         per_rod_summary=per_rod_summary,
#         notes=notes,
#     )
#
#     # --- neues Layout: QC-Outputs unter data/derived/.../<run-id>/
#     derived_dir = layout.derived.run_dir
#     _ensure_dir(derived_dir)
#
#     if config.write_json:
#         (derived_dir / f"{config.out_basename}.json").write_text(
#             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
#             encoding="utf-8",
#         )
#
#     if config.write_csv:
#         _write_qc_csv(derived_dir / f"{config.out_basename}.csv", per_frame)
#
#     return result
#
#
# """
#
#     HAT AM 11.02. SUPER FUNKTIONIERT!!
#         NICHT LÖSCHEN!!
#
# """
#
# # import json
# # from pathlib import Path
# # from typing import Any, Dict, List, Tuple
# #
# # import numpy as np
# #
# # from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# # from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
# #
# # from .algorithms import (
# #     QcCvParams,
# #     estimate_and_log,
# #     PerRodPerFrame_Recorder,
# #     CV_LOG_HEADER,
# #     YMmCalibrationPerRod,
# # )
# #
# # REPO_ROOT = Path(__file__).resolve().parents[4]
# #
# #
# # def _ensure_dir(p: Path) -> None:
# #     p.mkdir(parents=True, exist_ok=True)
# #
# #
# # def _to_int_scalar(x: np.ndarray) -> int:
# #     if x.ndim == 0:
# #         return int(x.item())
# #     raise ValueError(f"Expected scalar array, got shape={x.shape}")
# #
# #
# # def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
# #     out: List[RodSummaryQc] = []
# #     for r in range(n_rods):
# #         vals_r = [x for x in per_frame if x.rod_index == r]  # <- kein unresolved "vals"
# #         if not vals_r:
# #             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
# #             continue
# #
# #         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
# #         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
# #
# #         out.append(
# #             RodSummaryQc(
# #                 rod_index=r,
# #                 n=int(len(vals_r)),
# #                 y_trans_median_px=float(np.median(y_px)),
# #                 y_trans_std_px=float(np.std(y_px)),
# #                 angle_median_deg=float(np.median(a)),
# #                 angle_std_deg=float(np.std(a)),
# #             )
# #         )
# #     return out
# #
# #
# # def _write_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
# #     import csv
# #
# #     with path.open("w", newline="", encoding="utf-8") as f:
# #         w = csv.writer(f)
# #         w.writerow(
# #             [
# #                 "rod_index",
# #                 "frame_index_global",
# #                 "corr_pos_int_px",
# #                 "y_trans_px",
# #                 "y_trans_mm",
# #                 "angle_combined_deg",
# #                 "angle_gray_corr_deg",
# #                 "angle_gray_cut_corr_deg",
# #                 "phase_corrected_deg",
# #             ]
# #         )
# #         for r in per_frame:
# #             w.writerow(
# #                 [
# #                     r.rod_index,
# #                     r.frame_index_global,
# #                     f"{r.corr_pos_int:.6f}",
# #                     f"{r.y_trans_px:.6f}",
# #                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
# #                     f"{r.angle_combined_deg:.6f}",
# #                     f"{r.angle_gray_corr_deg:.6f}",
# #                     f"{r.angle_gray_cut_corr_deg:.6f}",
# #                     f"{r.phase_corrected_deg:.6f}",
# #                 ]
# #             )
# #
# #
# # # -----------------------
# # #   CV config (YAML)
# # # -----------------------
# #
# # def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
# #     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
# #     if not cfg_path.exists():
# #         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
# #
# #     try:
# #         import yaml  # type: ignore
# #     except Exception as e:
# #         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
# #
# #     with cfg_path.open("r", encoding="utf-8") as f:
# #         cfg = yaml.safe_load(f)
# #
# #     if not isinstance(cfg, dict):
# #         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
# #
# #     return cfg
# #
# #
# # def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int, int]:
# #
# #     # Sicherheitsstep, um abzusichern, dass Backup-Werte vorhanden sind
# #     for k in ("ref_marker", "o_m_list_mid"):  #"x_lines", (das wird ja berechnet! die anderen sind intrinsische kamera-matrizen, die Leoni berechnet hat --> aus legacy VORGEGEBEN)
# #         if k not in cfg:
# #             raise KeyError(f"cv_config.yaml missing required key: {k}")
# #
# #     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
# #     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
# #
# #     n_rods = int(cfg.get("n_detected_rods")) #, x_lines.shape[0]))
# #     if o_m_list_mid.shape[0] != n_rods:
# #         raise ValueError(f"o_m_list_mid has {o_m_list_mid.shape[0]} but expected {n_rods}")
# #
# #     line_width_px = int(cfg.get("line_width", 10))
# #
# #     """
# #     QcCvParams gibt vor, was für Variablen existieren in diesem Objekt und besitzt auch default-Werte.
# #     Hier werden diese Werte gesetzt mit Werten, die in der cv_config.yaml vorgegeben sind!
# #     Falls diese nicht vorhanden sind, erhalten sie hier default-Werte.
# #     """
# #     params = QcCvParams(
# #         o_c=float(cfg.get("o_c", 40.0)),
# #         n_b=int(cfg.get("n_b", 3)),
# #         n_ph=int(cfg.get("n_ph", 5)),
# #         s_m=float(cfg.get("s_m_all", 13.0)),
# #         o_m_list_mid=o_m_list_mid, # o_m_list_mid,
# #         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
# #         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
# #         T_s_1=float(cfg.get("T_s_1", 16.0)),
# #         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
# #         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
# #         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
# #     )
# #
# #     return params, ref_marker, line_width_px, n_rods
# #
# #
# # # -----------------------
# # #   Main
# # # -----------------------
# #
# # def run_posthoc_qc(
# #     *,
# #     run_dir: Path,
# #     config: LiveQcConfig = LiveQcConfig(),
# # ) -> LiveQcResult:
# #     run_dir = Path(run_dir)
# #
# #     # CV-Log: wie gewünscht
# #     cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
# #     _ensure_dir(cv_logging_csv.parent)
# #
# #     # CV params aus YAML
# #     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
# #     params, ref_marker, line_width_cfg, n_rods = _build_cv_from_yaml(cv_cfg)
# #
# #     # calibration registry (Metadaten)
# #     artifacts_root = Path(config.artifacts_root)
# #     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
# #
# #     # liest hier alle Elemente aus dem arrays-folder
# #     """
# #     ("homography_H.npy", "homography_H", "homography.npy", "H.npy"),
# #     "intrinsics_mtx": ("intrinsics_mtx.npy", "intrinsics_mtx"),
# #     "camera_mtx": ("camera_mtx.npy", "camera_mtx"),
# #     "dist": ("dist.npy", "dist"),
# #     "undistort_map1": ("undistort_map1.npy", "undistort_map1"),
# #     "undistort_map2": ("undistort_map2.npy", "undistort_map2"),
# #     "combined_map": ("combined_map.npy", "combined_map"),
# #     "x_lines": ("x_lines.npy", "x_lines"),
# #     """
# #     arrays = load_calibration_arrays(artifacts_root, calib_id)
# #     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
# #
# #     x_lines = arrays["line_width_px"]
# #
# #     # line_width: YAML default, arrays override falls vorhanden
# #     line_width_px = int(line_width_cfg)
# #     if "line_width_px" in arrays:
# #         try:
# #             line_width_px = _to_int_scalar(arrays["line_width_px"])
# #         except Exception:
# #             lw = arrays["line_width_px"].reshape(-1)
# #             line_width_px = int(np.median(lw))
# #
# #     # y-mm calibration (aktuell deaktiviert)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     # TODO
# #     # entweder aus config ziehen oder hier setzen!
# #     # y_mm_calib = YMmCalibrationPerRod(rods={
# #         # 0: RodYCalibration(y_min_px=..., y_max_px=..., y_min_mm=..., y_max_mm=...),
# #         # 1: RodYCalibration(...),
# #         # 2: RodYCalibration(...),
# #         # 3: RodYCalibration(...),
# #         # 4: RodYCalibration(...),
# #     # })
# #
# #     raw_chunks_dir = run_dir / config.raw_chunks_relpath
# #     chunks = index_raw_chunks(raw_chunks_dir)
# #     n_total = total_frames(chunks)
# #     sample_idx = select_frame_indices(n_total, config.sample_n_frames, config.sample_strategy)
# #
# #     per_frame: List[RodFrameQc] = []
# #
# #     with PerRodPerFrame_Recorder(cv_logging_csv, header=CV_LOG_HEADER) as rec:
# #         # TODO
# #         # frame_cal = calibrator(frame_raw)  # <-- HIER
# #         # gi is the frame_idx
# #         for gi, frame_gray in load_frames_by_global_indices(chunks, sample_idx):
# #             frame_gray = frame_gray.astype(np.float32)
# #
# #             for r in range(n_rods):
# #                 outputs = estimate_and_log(
# #                     rec,
# #                     run_id=run_dir.name,
# #                     frame_idx=int(gi),
# #                     timestamp_ns=None,
# #                     img_gray=frame_gray,
# #                     x_line=int(x_lines[r]),
# #                     line_width=int(line_width_px),
# #                     ref_marker=ref_marker,
# #                     rod_index=int(r),
# #                     params=params,
# #                     y_trans_hint=0.0,
# #                     y_mm_calib=y_mm_calib,
# #                 )
# #
# #                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
# #                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
# #
# #                 # px-Translation (definiert über peak + o_c)
# #                 y_trans_px = float(pos_int_px + params.o_c)
# #
# #                 per_frame.append(
# #                     RodFrameQc(
# #                         rod_index=int(r),
# #                         frame_index_global=int(gi),
# #                         corr_pos_int=float(pos_int_px),
# #                         y_trans_px=float(y_trans_px),
# #                         y_trans_mm=float(y_trans_mm),
# #                         angle_combined_deg=float(angle_combined),
# #                         angle_gray_corr_deg=float(angle_gray_corr),
# #                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
# #                         phase_corrected_deg=float(phase_corrected),
# #                     )
# #                 )
# #
# #     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
# #
# #     notes: Dict[str, Any] = {
# #         "repo_root": str(REPO_ROOT),
# #         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
# #         "cv_logging_csv": str(cv_logging_csv),
# #         "n_total_frames": int(n_total),
# #         "n_sampled_frames": int(len(sample_idx)),
# #         "sample_strategy": config.sample_strategy,
# #         "line_width_px": int(line_width_px),
# #         "n_rods": int(n_rods),
# #         "x_lines": x_lines.astype(int).tolist(),
# #         "arrays_present": sorted(list(arrays.keys())),
# #         "y_mm_calib_enabled": bool(y_mm_calib is not None),
# #     }
# #
# #     result = LiveQcResult(
# #         calib_id=str(calib_id),
# #         run_dir=run_dir,
# #         arrays_dir=arrays_dir,
# #         per_frame=per_frame,
# #         per_rod_summary=per_rod_summary,
# #         notes=notes,
# #     )
# #
# #     metadata_dir = run_dir / config.metadata_relpath
# #     _ensure_dir(metadata_dir)
# #
# #     if config.write_json:
# #         (metadata_dir / f"{config.out_basename}.json").write_text(
# #             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
# #             encoding="utf-8",
# #         )
# #
# #     if config.write_csv:
# #         _write_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)
# #
# #     return result
# #
#
#
#
#
#
#
#
#
# # from __future__ import annotations
# #
# # import json
# # from pathlib import Path
# # from typing import Any, Dict, List, Tuple
# #
# # import numpy as np
# #
# # # NOTE: OpenCV wird für die Kalibrierung (remap) benötigt.
# # import cv2  # type: ignore
# #
# # from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# # from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
# #
# # from .algorithms_transl_rot import (
# #     QcCvParams,
# #     estimate_and_log,
# #     PerRodPerFrame_Recorder,
# #     CV_LOG_HEADER,
# #     YMmCalibrationPerRod,
# #     RodYCalibration,
# #     AngleZeroPerRod,
# #     RodAngleZeroCalibration,
# # )
# #
# # REPO_ROOT = Path(__file__).resolve().parents[4]
# #
# #
# # # -----------------------
# # #   Helpers
# # # -----------------------
# #
# # def _ensure_dir(p: Path) -> None:
# #     p.mkdir(parents=True, exist_ok=True)
# #
# #
# # def _to_int_scalar(x: np.ndarray) -> int:
# #     if x.ndim == 0:
# #         return int(x.item())
# #     raise ValueError(f"Expected scalar array, got shape={x.shape}")
# #
# #
# # def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
# #     out: List[RodSummaryQc] = []
# #     for r in range(n_rods):
# #         vals_r = [x for x in per_frame if x.rod_index == r]
# #         if not vals_r:
# #             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
# #             continue
# #
# #         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
# #         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
# #
# #         out.append(
# #             RodSummaryQc(
# #                 rod_index=r,
# #                 n=int(len(vals_r)),
# #                 y_trans_median_px=float(np.median(y_px)),
# #                 y_trans_std_px=float(np.std(y_px)),
# #                 angle_median_deg=float(np.median(a)),
# #                 angle_std_deg=float(np.std(a)),
# #             )
# #         )
# #     return out
# #
# #
# # def _open_per_rod_recorders(log_dir: Path, n_rods: int) -> Dict[int, PerRodPerFrame_Recorder]:
# #     log_dir.mkdir(parents=True, exist_ok=True)
# #     recs: Dict[int, PerRodPerFrame_Recorder] = {}
# #     for r in range(n_rods):
# #         p = log_dir / f"rod{r:02d}_cv_log.csv"
# #         recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
# #     return recs
# #
# # def _close_recorders(recs: Dict[int, PerRodPerFrame_Recorder]) -> None:
# #     for rec in recs.values():
# #         rec.close()
# #
# #
# # def _write_qc_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
# #     import csv
# #
# #     with path.open("w", newline="", encoding="utf-8") as f:
# #         w = csv.writer(f)
# #         w.writerow(
# #             [
# #                 "rod_index",
# #                 "frame_index_global",
# #                 "corr_pos_int_px",
# #                 "y_trans_px",
# #                 "y_trans_mm",
# #                 "angle_combined_deg",
# #                 "angle_gray_corr_deg",
# #                 "angle_gray_cut_corr_deg",
# #                 "phase_corrected_deg",
# #             ]
# #         )
# #         for r in per_frame:
# #             w.writerow(
# #                 [
# #                     r.rod_index,
# #                     r.frame_index_global,
# #                     f"{r.corr_pos_int:.6f}",
# #                     f"{r.y_trans_px:.6f}",
# #                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
# #                     f"{r.angle_combined_deg:.6f}",
# #                     f"{r.angle_gray_corr_deg:.6f}",
# #                     f"{r.angle_gray_cut_corr_deg:.6f}",
# #                     f"{r.phase_corrected_deg:.6f}",
# #                 ]
# #             )
# #
# #
# # # -----------------------
# # #   CV config (YAML)
# # # -----------------------
# #
# # def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
# #     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
# #     if not cfg_path.exists():
# #         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
# #
# #     try:
# #         import yaml  # type: ignore
# #     except Exception as e:
# #         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
# #
# #     with cfg_path.open("r", encoding="utf-8") as f:
# #         cfg = yaml.safe_load(f)
# #
# #     if not isinstance(cfg, dict):
# #         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
# #
# #     return cfg
# #
# #
# # def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int]:
# #     """
# #     Baut:
# #       - params (QcCvParams) aus YAML
# #       - ref_marker (1D float32)
# #       - line_width_px default aus YAML
# #     ACHTUNG: n_rods NICHT aus YAML erzwingen, sondern später aus x_lines (Calibration Arrays).
# #     """
# #     for k in ("ref_marker", "o_m_list_mid"):
# #         if k not in cfg:
# #             raise KeyError(f"cv_config.yaml missing required key: {k}")
# #
# #     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
# #     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
# #     line_width_px = int(cfg.get("line_width", 10))
# #
# #
# #     params = QcCvParams(
# #         o_c=float(cfg.get("o_c", 40.0)),
# #         n_b=int(cfg.get("n_b", 3)),
# #         n_ph=int(cfg.get("n_ph", 5)),
# #         s_m=float(cfg.get("s_m_all", 13.0)),
# #         o_m_list_mid=o_m_list_mid,
# #         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
# #         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
# #         T_s_1=float(cfg.get("T_s_1", 16.0)),
# #         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
# #         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
# #         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
# #     )
# #
# #     return params, ref_marker, line_width_px
# #
# #
# # # -----------------------
# # #   Main (offline CV pass)
# # # -----------------------
# #
# # def run_posthoc_qc(
# #     *,
# #     run_dir: Path,
# #     config: LiveQcConfig = LiveQcConfig(),
# # ) -> LiveQcResult:
# #     """
# #     Offline CV-Auswertung (KEIN live):
# #       - Iteriert ALLE Frames aus <run_dir>/raw_chunks/chunk_*.npy (RAM-schonend via mmap)
# #       - Kalibriert jeden Frame mit combined_map (cv2.remap)
# #       - Ruft pro Frame und pro Rod estimate_and_log(...) auf (schreibt cv_logs.csv)
# #       - Erstellt zusätzlich qc_results.{json,csv} (kompakte Auswertung: Translation/Rotation pro Rod×Frame + Summary)
# #
# #     Erwartete Calibration Arrays in artifacts/calibrations/<calib_id>/arrays:
# #       - combined_map.npy
# #       - x_lines.npy
# #       - optional: line_width_px.npy (sonst YAML default)
# #       - optional: interpolation in metadata (hier: default linear; falls du es gespeichert hast, kannst du es nachziehen)
# #     """
# #     run_dir = Path(run_dir)
# #
# #     # ---------- Log-Pfad (wie gewünscht) ----------
# #     # cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
# #     # _ensure_dir(cv_logging_csv.parent)
# #
# #     # ---------- CV params aus YAML ----------
# #     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
# #     params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)
# #
# #     # ---------- Calibration Arrays ----------
# #     artifacts_root = (REPO_ROOT / config.artifacts_root).resolve() if not Path(config.artifacts_root).is_absolute() else Path(config.artifacts_root)
# #     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
# #     arrays = load_calibration_arrays(artifacts_root, calib_id)
# #     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
# #
# #     # Pflicht: combined_map + x_lines
# #     if "combined_map" not in arrays:
# #         raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
# #     if "x_lines" not in arrays:
# #         raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")
# #
# #     combined_map = np.asarray(arrays["combined_map"])
# #     x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
# #     n_rods = int(x_lines.shape[0])
# #     if x_lines.shape[0] != n_rods:
# #         raise ValueError("x_lines length mismatch")
# #
# #     # Sanity: params.o_m_list_mid muss zu n_rods passen
# #     if params.o_m_list_mid is None:
# #         raise ValueError("params.o_m_list_mid is None (required).")
# #     if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
# #         raise ValueError(
# #             f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
# #             f"but x_lines has {n_rods} rods."
# #         )
# #
# #     # line_width: YAML default, arrays override falls vorhanden
# #     line_width_px = int(line_width_yaml)
# #     if "line_width_px" in arrays:
# #         try:
# #             line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
# #         except Exception:
# #             lw = np.asarray(arrays["line_width_px"]).reshape(-1)
# #             line_width_px = int(np.median(lw))
# #
# #     # interpolation: default linear (du kannst es später aus calibration metadata ziehen)
# #     interpolation = "linear"
# #     interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST
# #
# #     # y-mm + angle-zero calibration (optional; comes from rod_range_calibration)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     angle_zero_calib: AngleZeroPerRod | None = None
# #     rod_calib_id: str | None = None
# #
# #     try:
# #         from foosball_skill_sequencing.calibration.rod_range_calibration.io import read_active_rod_calibration_id
# #         from foosball_skill_sequencing.calibration.rod_range_calibration.io import load_rod_calibration_arrays
# #
# #         rod_calib_id = read_active_rod_calibration_id(artifacts_root, config.registry_relpath)
# #         rod_arrays = load_rod_calibration_arrays(rod_calib_id=rod_calib_id, artifacts_root=artifacts_root)
# #
# #         y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
# #         y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
# #         y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
# #         y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
# #         angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)
# #
# #         if y_min_px.shape[0] == n_rods:
# #             y_mm_calib = YMmCalibrationPerRod(
# #                 rods={
# #                     int(r): RodYCalibration(
# #                         y_min_px=float(y_min_px[r]),
# #                         y_max_px=float(y_max_px[r]),
# #                         y_min_mm=float(y_min_mm[r]),
# #                         y_max_mm=float(y_max_mm[r]),
# #                     )
# #                     for r in range(n_rods)
# #                 }
# #             )
# #             angle_zero_calib = AngleZeroPerRod(
# #                 rods={int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r])) for r in range(n_rods)}
# #             )
# #         else:
# #             # silently disable if mismatch (keeps CV runnable)
# #             y_mm_calib = None
# #             angle_zero_calib = None
# #     except Exception:
# #         # Rod calibration is optional
# #         y_mm_calib = None
# #         angle_zero_calib = None
# #
# #     # ---------- Iterate ALL frames ----------
# #     raw_chunks_dir = run_dir / config.raw_chunks_relpath
# #     if not raw_chunks_dir.exists():
# #         raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")
# #
# #     per_frame: List[RodFrameQc] = []
# #
# #     log_dir = run_dir / config.metadata_relpath / "cv_logs"
# #     recs = _open_per_rod_recorders(log_dir, n_rods)
# #
# #     try:
# #         for gi, frame_raw in iter_frames_from_raw_chunks(raw_chunks_dir, mmap=True, show_progress=True):
# #             # 1) ensure contiguous for OpenCV remap
# #             frame_raw = np.ascontiguousarray(frame_raw)
# #
# #             # 2) calibrate frame (undistort + homography via combined_map)
# #             frame_cal = cv2.remap(frame_raw, combined_map, None, interp)
# #
# #             # 3) algorithms expects float32 grayscale 2D
# #             frame_gray = frame_cal.astype(np.float32)
# #
# #             # 4) per rod: estimate + log
# #             for r in range(n_rods):
# #                 outputs = estimate_and_log(
# #                     recs[r],  # <-- pro Rod eigener Recorder
# #                     run_id=run_dir.name,
# #                     frame_idx=int(gi),
# #                     timestamp_ns=None,
# #                     img_gray=frame_gray,
# #                     x_line=int(x_lines[r]),
# #                     line_width=int(line_width_px),
# #                     ref_marker=ref_marker,
# #                     rod_index=int(r),
# #                     params=params,
# #                     y_trans_hint=0.0,
# #                     y_mm_calib=y_mm_calib,
# #                     angle_zero_calib=angle_zero_calib,
# #                 )
# #
# #                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
# #                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
# #
# #                 # y_trans_px ist *definiert* als pos_int_px + o_c (gleiches wie dbg["y_trans"])
# #                 y_trans_px = float(pos_int_px + params.o_c)
# #
# #                 #TODO
# #                 # DAS HIER WERDEN DIE PARAMETER, DIE ICH FÜRS PLOTTEN NUTZE!!
# #                 per_frame.append(
# #                     RodFrameQc(
# #                         rod_index=int(r),
# #                         frame_index_global=int(gi),
# #                         corr_pos_int=float(pos_int_px),
# #                         y_trans_px=float(y_trans_px),
# #                         y_trans_mm=float(y_trans_mm),
# #                         angle_combined_deg=float(angle_combined),
# #                         angle_gray_corr_deg=float(angle_gray_corr),
# #                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
# #                         phase_corrected_deg=float(phase_corrected),
# #                     )
# #                 )
# #     finally:
# #         _close_recorders(recs)
# #
# #     # ---------- Summaries / Outputs ----------
# #     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
# #
# #     notes: Dict[str, Any] = {
# #         "repo_root": str(REPO_ROOT),
# #         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
# #         "cv_logging_csv": str(cv_logging_csv),
# #         "run_dir": str(run_dir),
# #         "calib_id": str(calib_id),
# #         "arrays_dir": str(arrays_dir),
# #         "arrays_present": sorted(list(arrays.keys())),
# #         "n_frames_processed": int(len(per_frame) // max(1, n_rods)),
# #         "n_rods": int(n_rods),
# #         "x_lines": x_lines.astype(int).tolist(),
# #         "line_width_px": int(line_width_px),
# #         "interpolation": interpolation,
# #         "y_mm_calib_enabled": bool(y_mm_calib is not None),
# #         "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
# #         "angle_zero_calib_enabled": bool(angle_zero_calib is not None),
# #         "calibration_applied": True,
# #     }
# #
# #     result = LiveQcResult(
# #         calib_id=str(calib_id),
# #         run_dir=run_dir,
# #         arrays_dir=arrays_dir,
# #         per_frame=per_frame,
# #         per_rod_summary=per_rod_summary,
# #         notes=notes,
# #     )
# #
# #     metadata_dir = run_dir / config.metadata_relpath
# #     _ensure_dir(metadata_dir)
# #
# #     if config.write_json:
# #         (metadata_dir / f"{config.out_basename}.json").write_text(
# #             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
# #             encoding="utf-8",
# #         )
# #
# #     if config.write_csv:
# #         _write_qc_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)
# #
# #     return result
#
#
#
#
#
#
# # import json
# # from pathlib import Path
# # from typing import Any, Dict, List, Tuple
# #
# # import numpy as np
# #
# # from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# # from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
# #
# # from .algorithms import (
# #     QcCvParams,
# #     estimate_and_log,
# #     PerRodPerFrame_Recorder,
# #     CV_LOG_HEADER,
# #     YMmCalibrationPerRod,
# # )
# #
# # REPO_ROOT = Path(__file__).resolve().parents[4]
# #
# #
# # def _ensure_dir(p: Path) -> None:
# #     p.mkdir(parents=True, exist_ok=True)
# #
# #
# # def _to_int_scalar(x: np.ndarray) -> int:
# #     if x.ndim == 0:
# #         return int(x.item())
# #     raise ValueError(f"Expected scalar array, got shape={x.shape}")
# #
# #
# # def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
# #     out: List[RodSummaryQc] = []
# #     for r in range(n_rods):
# #         vals_r = [x for x in per_frame if x.rod_index == r]  # <- kein unresolved "vals"
# #         if not vals_r:
# #             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
# #             continue
# #
# #         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
# #         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
# #
# #         out.append(
# #             RodSummaryQc(
# #                 rod_index=r,
# #                 n=int(len(vals_r)),
# #                 y_trans_median_px=float(np.median(y_px)),
# #                 y_trans_std_px=float(np.std(y_px)),
# #                 angle_median_deg=float(np.median(a)),
# #                 angle_std_deg=float(np.std(a)),
# #             )
# #         )
# #     return out
# #
# #
# # def _write_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
# #     import csv
# #
# #     with path.open("w", newline="", encoding="utf-8") as f:
# #         w = csv.writer(f)
# #         w.writerow(
# #             [
# #                 "rod_index",
# #                 "frame_index_global",
# #                 "corr_pos_int_px",
# #                 "y_trans_px",
# #                 "y_trans_mm",
# #                 "angle_combined_deg",
# #                 "angle_gray_corr_deg",
# #                 "angle_gray_cut_corr_deg",
# #                 "phase_corrected_deg",
# #             ]
# #         )
# #         for r in per_frame:
# #             w.writerow(
# #                 [
# #                     r.rod_index,
# #                     r.frame_index_global,
# #                     f"{r.corr_pos_int:.6f}",
# #                     f"{r.y_trans_px:.6f}",
# #                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
# #                     f"{r.angle_combined_deg:.6f}",
# #                     f"{r.angle_gray_corr_deg:.6f}",
# #                     f"{r.angle_gray_cut_corr_deg:.6f}",
# #                     f"{r.phase_corrected_deg:.6f}",
# #                 ]
# #             )
# #
# #
# # # -----------------------
# # #   CV config (YAML)
# # # -----------------------
# #
# # def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
# #     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
# #     if not cfg_path.exists():
# #         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
# #
# #     try:
# #         import yaml  # type: ignore
# #     except Exception as e:
# #         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
# #
# #     with cfg_path.open("r", encoding="utf-8") as f:
# #         cfg = yaml.safe_load(f)
# #
# #     if not isinstance(cfg, dict):
# #         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
# #
# #     return cfg
# #
# #
# # def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int, int]:
# #
# #     # Sicherheitsstep, um abzusichern, dass Backup-Werte vorhanden sind
# #     for k in ("ref_marker", "o_m_list_mid"):  #"x_lines", (das wird ja berechnet! die anderen sind intrinsische kamera-matrizen, die Leoni berechnet hat --> aus legacy VORGEGEBEN)
# #         if k not in cfg:
# #             raise KeyError(f"cv_config.yaml missing required key: {k}")
# #
# #     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
# #     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
# #
# #     n_rods = int(cfg.get("n_detected_rods")) #, x_lines.shape[0]))
# #     if o_m_list_mid.shape[0] != n_rods:
# #         raise ValueError(f"o_m_list_mid has {o_m_list_mid.shape[0]} but expected {n_rods}")
# #
# #     line_width_px = int(cfg.get("line_width", 10))
# #
# #     """
# #     QcCvParams gibt vor, was für Variablen existieren in diesem Objekt und besitzt auch default-Werte.
# #     Hier werden diese Werte gesetzt mit Werten, die in der cv_config.yaml vorgegeben sind!
# #     Falls diese nicht vorhanden sind, erhalten sie hier default-Werte.
# #     """
# #     params = QcCvParams(
# #         o_c=float(cfg.get("o_c", 40.0)),
# #         n_b=int(cfg.get("n_b", 3)),
# #         n_ph=int(cfg.get("n_ph", 5)),
# #         s_m=float(cfg.get("s_m_all", 13.0)),
# #         o_m_list_mid=o_m_list_mid, # o_m_list_mid,
# #         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
# #         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
# #         T_s_1=float(cfg.get("T_s_1", 16.0)),
# #         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
# #         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
# #         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
# #     )
# #
# #     return params, ref_marker, line_width_px, n_rods
# #
# #
# # # -----------------------
# # #   Main
# # # -----------------------
# #
# # def run_posthoc_qc(
# #     *,
# #     run_dir: Path,
# #     config: LiveQcConfig = LiveQcConfig(),
# # ) -> LiveQcResult:
# #     run_dir = Path(run_dir)
# #
# #     # CV-Log: wie gewünscht
# #     cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
# #     _ensure_dir(cv_logging_csv.parent)
# #
# #     # CV params aus YAML
# #     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
# #     params, ref_marker, line_width_cfg, n_rods = _build_cv_from_yaml(cv_cfg)
# #
# #     # calibration registry (Metadaten)
# #     artifacts_root = Path(config.artifacts_root)
# #     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
# #
# #     # liest hier alle Elemente aus dem arrays-folder
# #     """
# #     ("homography_H.npy", "homography_H", "homography.npy", "H.npy"),
# #     "intrinsics_mtx": ("intrinsics_mtx.npy", "intrinsics_mtx"),
# #     "camera_mtx": ("camera_mtx.npy", "camera_mtx"),
# #     "dist": ("dist.npy", "dist"),
# #     "undistort_map1": ("undistort_map1.npy", "undistort_map1"),
# #     "undistort_map2": ("undistort_map2.npy", "undistort_map2"),
# #     "combined_map": ("combined_map.npy", "combined_map"),
# #     "x_lines": ("x_lines.npy", "x_lines"),
# #     """
# #     arrays = load_calibration_arrays(artifacts_root, calib_id)
# #     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
# #
# #     x_lines = arrays["line_width_px"]
# #
# #     # line_width: YAML default, arrays override falls vorhanden
# #     line_width_px = int(line_width_cfg)
# #     if "line_width_px" in arrays:
# #         try:
# #             line_width_px = _to_int_scalar(arrays["line_width_px"])
# #         except Exception:
# #             lw = arrays["line_width_px"].reshape(-1)
# #             line_width_px = int(np.median(lw))
# #
# #     # y-mm calibration (aktuell deaktiviert)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     # TODO
# #     # entweder aus config ziehen oder hier setzen!
# #     # y_mm_calib = YMmCalibrationPerRod(rods={
# #         # 0: RodYCalibration(y_min_px=..., y_max_px=..., y_min_mm=..., y_max_mm=...),
# #         # 1: RodYCalibration(...),
# #         # 2: RodYCalibration(...),
# #         # 3: RodYCalibration(...),
# #         # 4: RodYCalibration(...),
# #     # })
# #
# #     raw_chunks_dir = run_dir / config.raw_chunks_relpath
# #     chunks = index_raw_chunks(raw_chunks_dir)
# #     n_total = total_frames(chunks)
# #     sample_idx = select_frame_indices(n_total, config.sample_n_frames, config.sample_strategy)
# #
# #     per_frame: List[RodFrameQc] = []
# #
# #     with PerRodPerFrame_Recorder(cv_logging_csv, header=CV_LOG_HEADER) as rec:
# #         # TODO
# #         # frame_cal = calibrator(frame_raw)  # <-- HIER
# #         # gi is the frame_idx
# #         for gi, frame_gray in load_frames_by_global_indices(chunks, sample_idx):
# #             frame_gray = frame_gray.astype(np.float32)
# #
# #             for r in range(n_rods):
# #                 outputs = estimate_and_log(
# #                     rec,
# #                     run_id=run_dir.name,
# #                     frame_idx=int(gi),
# #                     timestamp_ns=None,
# #                     img_gray=frame_gray,
# #                     x_line=int(x_lines[r]),
# #                     line_width=int(line_width_px),
# #                     ref_marker=ref_marker,
# #                     rod_index=int(r),
# #                     params=params,
# #                     y_trans_hint=0.0,
# #                     y_mm_calib=y_mm_calib,
# #                 )
# #
# #                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
# #                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
# #
# #                 # px-Translation (definiert über peak + o_c)
# #                 y_trans_px = float(pos_int_px + params.o_c)
# #
# #                 per_frame.append(
# #                     RodFrameQc(
# #                         rod_index=int(r),
# #                         frame_index_global=int(gi),
# #                         corr_pos_int=float(pos_int_px),
# #                         y_trans_px=float(y_trans_px),
# #                         y_trans_mm=float(y_trans_mm),
# #                         angle_combined_deg=float(angle_combined),
# #                         angle_gray_corr_deg=float(angle_gray_corr),
# #                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
# #                         phase_corrected_deg=float(phase_corrected),
# #                     )
# #                 )
# #
# #     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
# #
# #     notes: Dict[str, Any] = {
# #         "repo_root": str(REPO_ROOT),
# #         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
# #         "cv_logging_csv": str(cv_logging_csv),
# #         "n_total_frames": int(n_total),
# #         "n_sampled_frames": int(len(sample_idx)),
# #         "sample_strategy": config.sample_strategy,
# #         "line_width_px": int(line_width_px),
# #         "n_rods": int(n_rods),
# #         "x_lines": x_lines.astype(int).tolist(),
# #         "arrays_present": sorted(list(arrays.keys())),
# #         "y_mm_calib_enabled": bool(y_mm_calib is not None),
# #     }
# #
# #     result = LiveQcResult(
# #         calib_id=str(calib_id),
# #         run_dir=run_dir,
# #         arrays_dir=arrays_dir,
# #         per_frame=per_frame,
# #         per_rod_summary=per_rod_summary,
# #         notes=notes,
# #     )
# #
# #     metadata_dir = run_dir / config.metadata_relpath
# #     _ensure_dir(metadata_dir)
# #
# #     if config.write_json:
# #         (metadata_dir / f"{config.out_basename}.json").write_text(
# #             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
# #             encoding="utf-8",
# #         )
# #
# #     if config.write_csv:
# #         _write_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)
# #
# #     return result
# #
#
#
# # from __future__ import annotations
# #
# # import json
# # from pathlib import Path
# # from typing import Any, Dict, List, Tuple
# #
# # import numpy as np
# #
# # # NOTE: OpenCV wird für die Kalibrierung (remap) benötigt.
# # import cv2  # type: ignore
# #
# # from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# # from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
# #
# # from .algorithms_transl_rot import (
# #     QcCvParams,
# #     estimate_and_log,
# #     PerRodPerFrame_Recorder,
# #     CV_LOG_HEADER,
# #     YMmCalibrationPerRod,
# #     RodYCalibration,
# #     AngleZeroPerRod,
# #     RodAngleZeroCalibration,
# # )
# #
# # REPO_ROOT = Path(__file__).resolve().parents[4]
# #
# #
# # # -----------------------
# # #   Helpers
# # # -----------------------
# #
# # def _ensure_dir(p: Path) -> None:
# #     p.mkdir(parents=True, exist_ok=True)
# #
# #
# # def _to_int_scalar(x: np.ndarray) -> int:
# #     if x.ndim == 0:
# #         return int(x.item())
# #     raise ValueError(f"Expected scalar array, got shape={x.shape}")
# #
# #
# # def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
# #     out: List[RodSummaryQc] = []
# #     for r in range(n_rods):
# #         vals_r = [x for x in per_frame if x.rod_index == r]
# #         if not vals_r:
# #             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
# #             continue
# #
# #         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
# #         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
# #
# #         out.append(
# #             RodSummaryQc(
# #                 rod_index=r,
# #                 n=int(len(vals_r)),
# #                 y_trans_median_px=float(np.median(y_px)),
# #                 y_trans_std_px=float(np.std(y_px)),
# #                 angle_median_deg=float(np.median(a)),
# #                 angle_std_deg=float(np.std(a)),
# #             )
# #         )
# #     return out
# #
# #
# # def _open_per_rod_recorders(log_dir: Path, n_rods: int) -> Dict[int, PerRodPerFrame_Recorder]:
# #     log_dir.mkdir(parents=True, exist_ok=True)
# #     recs: Dict[int, PerRodPerFrame_Recorder] = {}
# #     for r in range(n_rods):
# #         p = log_dir / f"rod{r:02d}_cv_log.csv"
# #         recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
# #     return recs
# #
# # def _close_recorders(recs: Dict[int, PerRodPerFrame_Recorder]) -> None:
# #     for rec in recs.values():
# #         rec.close()
# #
# #
# # def _write_qc_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
# #     import csv
# #
# #     with path.open("w", newline="", encoding="utf-8") as f:
# #         w = csv.writer(f)
# #         w.writerow(
# #             [
# #                 "rod_index",
# #                 "frame_index_global",
# #                 "corr_pos_int_px",
# #                 "y_trans_px",
# #                 "y_trans_mm",
# #                 "angle_combined_deg",
# #                 "angle_gray_corr_deg",
# #                 "angle_gray_cut_corr_deg",
# #                 "phase_corrected_deg",
# #             ]
# #         )
# #         for r in per_frame:
# #             w.writerow(
# #                 [
# #                     r.rod_index,
# #                     r.frame_index_global,
# #                     f"{r.corr_pos_int:.6f}",
# #                     f"{r.y_trans_px:.6f}",
# #                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
# #                     f"{r.angle_combined_deg:.6f}",
# #                     f"{r.angle_gray_corr_deg:.6f}",
# #                     f"{r.angle_gray_cut_corr_deg:.6f}",
# #                     f"{r.phase_corrected_deg:.6f}",
# #                 ]
# #             )
# #
# #
# # # -----------------------
# # #   CV config (YAML)
# # # -----------------------
# #
# # def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
# #     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
# #     if not cfg_path.exists():
# #         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
# #
# #     try:
# #         import yaml  # type: ignore
# #     except Exception as e:
# #         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
# #
# #     with cfg_path.open("r", encoding="utf-8") as f:
# #         cfg = yaml.safe_load(f)
# #
# #     if not isinstance(cfg, dict):
# #         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
# #
# #     return cfg
# #
# #
# # def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int]:
# #     """
# #     Baut:
# #       - params (QcCvParams) aus YAML
# #       - ref_marker (1D float32)
# #       - line_width_px default aus YAML
# #     ACHTUNG: n_rods NICHT aus YAML erzwingen, sondern später aus x_lines (Calibration Arrays).
# #     """
# #     for k in ("ref_marker", "o_m_list_mid"):
# #         if k not in cfg:
# #             raise KeyError(f"cv_config.yaml missing required key: {k}")
# #
# #     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
# #     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
# #     line_width_px = int(cfg.get("line_width", 10))
# #
# #
# #     params = QcCvParams(
# #         o_c=float(cfg.get("o_c", 40.0)),
# #         n_b=int(cfg.get("n_b", 3)),
# #         n_ph=int(cfg.get("n_ph", 5)),
# #         s_m=float(cfg.get("s_m_all", 13.0)),
# #         o_m_list_mid=o_m_list_mid,
# #         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
# #         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
# #         T_s_1=float(cfg.get("T_s_1", 16.0)),
# #         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
# #         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
# #         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
# #     )
# #
# #     return params, ref_marker, line_width_px
# #
# #
# # # -----------------------
# # #   Main (offline CV pass)
# # # -----------------------
# #
# # def run_posthoc_qc(
# #     *,
# #     run_dir: Path,
# #     config: LiveQcConfig = LiveQcConfig(),
# # ) -> LiveQcResult:
# #     """
# #     Offline CV-Auswertung (KEIN live):
# #       - Iteriert ALLE Frames aus <run_dir>/raw_chunks/chunk_*.npy (RAM-schonend via mmap)
# #       - Kalibriert jeden Frame mit combined_map (cv2.remap)
# #       - Ruft pro Frame und pro Rod estimate_and_log(...) auf (schreibt cv_logs.csv)
# #       - Erstellt zusätzlich qc_results.{json,csv} (kompakte Auswertung: Translation/Rotation pro Rod×Frame + Summary)
# #
# #     Erwartete Calibration Arrays in artifacts/calibrations/<calib_id>/arrays:
# #       - combined_map.npy
# #       - x_lines.npy
# #       - optional: line_width_px.npy (sonst YAML default)
# #       - optional: interpolation in metadata (hier: default linear; falls du es gespeichert hast, kannst du es nachziehen)
# #     """
# #     run_dir = Path(run_dir)
# #
# #     # ---------- Log-Pfad (wie gewünscht) ----------
# #     # cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
# #     # _ensure_dir(cv_logging_csv.parent)
# #
# #     # ---------- CV params aus YAML ----------
# #     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
# #     params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)
# #
# #     # ---------- Calibration Arrays ----------
# #     artifacts_root = (REPO_ROOT / config.artifacts_root).resolve() if not Path(config.artifacts_root).is_absolute() else Path(config.artifacts_root)
# #     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
# #     arrays = load_calibration_arrays(artifacts_root, calib_id)
# #     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
# #
# #     # Pflicht: combined_map + x_lines
# #     if "combined_map" not in arrays:
# #         raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
# #     if "x_lines" not in arrays:
# #         raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")
# #
# #     combined_map = np.asarray(arrays["combined_map"])
# #     x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
# #     n_rods = int(x_lines.shape[0])
# #     if x_lines.shape[0] != n_rods:
# #         raise ValueError("x_lines length mismatch")
# #
# #     # Sanity: params.o_m_list_mid muss zu n_rods passen
# #     if params.o_m_list_mid is None:
# #         raise ValueError("params.o_m_list_mid is None (required).")
# #     if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
# #         raise ValueError(
# #             f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
# #             f"but x_lines has {n_rods} rods."
# #         )
# #
# #     # line_width: YAML default, arrays override falls vorhanden
# #     line_width_px = int(line_width_yaml)
# #     if "line_width_px" in arrays:
# #         try:
# #             line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
# #         except Exception:
# #             lw = np.asarray(arrays["line_width_px"]).reshape(-1)
# #             line_width_px = int(np.median(lw))
# #
# #     # interpolation: default linear (du kannst es später aus calibration metadata ziehen)
# #     interpolation = "linear"
# #     interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST
# #
# #     # y-mm + angle-zero calibration (optional; comes from rod_range_calibration)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     angle_zero_calib: AngleZeroPerRod | None = None
# #     rod_calib_id: str | None = None
# #
# #     try:
# #         from foosball_skill_sequencing.calibration.rod_range_calibration.io import read_active_rod_calibration_id
# #         from foosball_skill_sequencing.calibration.rod_range_calibration.io import load_rod_calibration_arrays
# #
# #         rod_calib_id = read_active_rod_calibration_id(artifacts_root, config.registry_relpath)
# #         rod_arrays = load_rod_calibration_arrays(rod_calib_id=rod_calib_id, artifacts_root=artifacts_root)
# #
# #         y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
# #         y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
# #         y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
# #         y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
# #         angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)
# #
# #         if y_min_px.shape[0] == n_rods:
# #             y_mm_calib = YMmCalibrationPerRod(
# #                 rods={
# #                     int(r): RodYCalibration(
# #                         y_min_px=float(y_min_px[r]),
# #                         y_max_px=float(y_max_px[r]),
# #                         y_min_mm=float(y_min_mm[r]),
# #                         y_max_mm=float(y_max_mm[r]),
# #                     )
# #                     for r in range(n_rods)
# #                 }
# #             )
# #             angle_zero_calib = AngleZeroPerRod(
# #                 rods={int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r])) for r in range(n_rods)}
# #             )
# #         else:
# #             # silently disable if mismatch (keeps CV runnable)
# #             y_mm_calib = None
# #             angle_zero_calib = None
# #     except Exception:
# #         # Rod calibration is optional
# #         y_mm_calib = None
# #         angle_zero_calib = None
# #
# #     # ---------- Iterate ALL frames ----------
# #     raw_chunks_dir = run_dir / config.raw_chunks_relpath
# #     if not raw_chunks_dir.exists():
# #         raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")
# #
# #     per_frame: List[RodFrameQc] = []
# #
# #     log_dir = run_dir / config.metadata_relpath / "cv_logs"
# #     recs = _open_per_rod_recorders(log_dir, n_rods)
# #
# #     try:
# #         for gi, frame_raw in iter_frames_from_raw_chunks(raw_chunks_dir, mmap=True, show_progress=True):
# #             # 1) ensure contiguous for OpenCV remap
# #             frame_raw = np.ascontiguousarray(frame_raw)
# #
# #             # 2) calibrate frame (undistort + homography via combined_map)
# #             frame_cal = cv2.remap(frame_raw, combined_map, None, interp)
# #
# #             # 3) algorithms expects float32 grayscale 2D
# #             frame_gray = frame_cal.astype(np.float32)
# #
# #             # 4) per rod: estimate + log
# #             for r in range(n_rods):
# #                 outputs = estimate_and_log(
# #                     recs[r],  # <-- pro Rod eigener Recorder
# #                     run_id=run_dir.name,
# #                     frame_idx=int(gi),
# #                     timestamp_ns=None,
# #                     img_gray=frame_gray,
# #                     x_line=int(x_lines[r]),
# #                     line_width=int(line_width_px),
# #                     ref_marker=ref_marker,
# #                     rod_index=int(r),
# #                     params=params,
# #                     y_trans_hint=0.0,
# #                     y_mm_calib=y_mm_calib,
# #                     angle_zero_calib=angle_zero_calib,
# #                 )
# #
# #                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
# #                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
# #
# #                 # y_trans_px ist *definiert* als pos_int_px + o_c (gleiches wie dbg["y_trans"])
# #                 y_trans_px = float(pos_int_px + params.o_c)
# #
# #                 #TODO
# #                 # DAS HIER WERDEN DIE PARAMETER, DIE ICH FÜRS PLOTTEN NUTZE!!
# #                 per_frame.append(
# #                     RodFrameQc(
# #                         rod_index=int(r),
# #                         frame_index_global=int(gi),
# #                         corr_pos_int=float(pos_int_px),
# #                         y_trans_px=float(y_trans_px),
# #                         y_trans_mm=float(y_trans_mm),
# #                         angle_combined_deg=float(angle_combined),
# #                         angle_gray_corr_deg=float(angle_gray_corr),
# #                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
# #                         phase_corrected_deg=float(phase_corrected),
# #                     )
# #                 )
# #     finally:
# #         _close_recorders(recs)
# #
# #     # ---------- Summaries / Outputs ----------
# #     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
# #
# #     notes: Dict[str, Any] = {
# #         "repo_root": str(REPO_ROOT),
# #         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
# #         "cv_logging_csv": str(cv_logging_csv),
# #         "run_dir": str(run_dir),
# #         "calib_id": str(calib_id),
# #         "arrays_dir": str(arrays_dir),
# #         "arrays_present": sorted(list(arrays.keys())),
# #         "n_frames_processed": int(len(per_frame) // max(1, n_rods)),
# #         "n_rods": int(n_rods),
# #         "x_lines": x_lines.astype(int).tolist(),
# #         "line_width_px": int(line_width_px),
# #         "interpolation": interpolation,
# #         "y_mm_calib_enabled": bool(y_mm_calib is not None),
# #         "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
# #         "angle_zero_calib_enabled": bool(angle_zero_calib is not None),
# #         "calibration_applied": True,
# #     }
# #
# #     result = LiveQcResult(
# #         calib_id=str(calib_id),
# #         run_dir=run_dir,
# #         arrays_dir=arrays_dir,
# #         per_frame=per_frame,
# #         per_rod_summary=per_rod_summary,
# #         notes=notes,
# #     )
# #
# #     metadata_dir = run_dir / config.metadata_relpath
# #     _ensure_dir(metadata_dir)
# #
# #     if config.write_json:
# #         (metadata_dir / f"{config.out_basename}.json").write_text(
# #             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
# #             encoding="utf-8",
# #         )
# #
# #     if config.write_csv:
# #         _write_qc_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)
# #
# #     return result
#
#
# """
#
#     LIEF AM 11.02. SUPER
#         NICHT LÖSCHEN!!!
#
# """
#
# # from __future__ import annotations
# #
# # import json
# # from pathlib import Path
# # from typing import Any, Dict, List, Tuple
# #
# # import numpy as np
# #
# # # NOTE: OpenCV wird für die Kalibrierung (remap) benötigt.
# # import cv2  # type: ignore
# #
# # from .io import get_arrays_dir, load_calibration_arrays, read_active_calibration_id
# # from .raw_chunks import iter_frames_from_raw_chunks
# # from .types import LiveQcConfig, LiveQcResult, RodFrameQc, RodSummaryQc
# # from foosball_skill_sequencing.common.registry import read_active_calibration_pointer
# # from foosball_skill_sequencing.calibration.rod_range_calibration.io import load_rod_calibration_arrays
# #
# # from .algorithms_transl_rot import (
# #     QcCvParams,
# #     estimate_and_log,
# #     PerRodPerFrame_Recorder,
# #     CV_LOG_HEADER,
# #     YMmCalibrationPerRod,
# #     RodYCalibration,
# #     AngleZeroPerRod,
# #     RodAngleZeroCalibration,
# # )
# #
# # REPO_ROOT = Path(__file__).resolve().parents[4]
# #
# #
# # # -----------------------
# # #   Helpers
# # # -----------------------
# #
# # def _ensure_dir(p: Path) -> None:
# #     p.mkdir(parents=True, exist_ok=True)
# #
# #
# # def _to_int_scalar(x: np.ndarray) -> int:
# #     if x.ndim == 0:
# #         return int(x.item())
# #     raise ValueError(f"Expected scalar array, got shape={x.shape}")
# #
# #
# # def _summarize_per_rod(per_frame: List[RodFrameQc], n_rods: int) -> List[RodSummaryQc]:
# #     out: List[RodSummaryQc] = []
# #     for r in range(n_rods):
# #         vals_r = [x for x in per_frame if x.rod_index == r]
# #         if not vals_r:
# #             out.append(RodSummaryQc(r, 0, float("nan"), float("nan"), float("nan"), float("nan")))
# #             continue
# #
# #         y_px = np.array([v.y_trans_px for v in vals_r], dtype=np.float32)
# #         a = np.array([v.angle_combined_deg for v in vals_r], dtype=np.float32)
# #
# #         out.append(
# #             RodSummaryQc(
# #                 rod_index=r,
# #                 n=int(len(vals_r)),
# #                 y_trans_median_px=float(np.median(y_px)),
# #                 y_trans_std_px=float(np.std(y_px)),
# #                 angle_median_deg=float(np.median(a)),
# #                 angle_std_deg=float(np.std(a)),
# #             )
# #         )
# #     return out
# #
# #
# # def _open_per_rod_recorders(log_dir: Path, n_rods: int) -> Dict[int, PerRodPerFrame_Recorder]:
# #     log_dir.mkdir(parents=True, exist_ok=True)
# #     recs: Dict[int, PerRodPerFrame_Recorder] = {}
# #     for r in range(n_rods):
# #         p = log_dir / f"rod{r:02d}_cv_log.csv"
# #         recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
# #     return recs
# #
# # def _close_recorders(recs: Dict[int, PerRodPerFrame_Recorder]) -> None:
# #     for rec in recs.values():
# #         rec.close()
# #
# #
# # def _write_qc_csv(path: Path, per_frame: List[RodFrameQc]) -> None:
# #     import csv
# #
# #     with path.open("w", newline="", encoding="utf-8") as f:
# #         w = csv.writer(f)
# #         w.writerow(
# #             [
# #                 "rod_index",
# #                 "frame_index_global",
# #                 "corr_pos_int_px",
# #                 "y_trans_px",
# #                 "y_trans_mm",
# #                 "angle_combined_deg",
# #                 "angle_gray_corr_deg",
# #                 "angle_gray_cut_corr_deg",
# #                 "phase_corrected_deg",
# #             ]
# #         )
# #         for r in per_frame:
# #             w.writerow(
# #                 [
# #                     r.rod_index,
# #                     r.frame_index_global,
# #                     f"{r.corr_pos_int:.6f}",
# #                     f"{r.y_trans_px:.6f}",
# #                     f"{r.y_trans_mm:.6f}" if np.isfinite(r.y_trans_mm) else "nan",
# #                     f"{r.angle_combined_deg:.6f}",
# #                     f"{r.angle_gray_corr_deg:.6f}",
# #                     f"{r.angle_gray_cut_corr_deg:.6f}",
# #                     f"{r.phase_corrected_deg:.6f}",
# #                 ]
# #             )
# #
# #
# # # -----------------------
# # #   CV config (YAML)
# # # -----------------------
# #
# # def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
# #     cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
# #     if not cfg_path.exists():
# #         raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
# #
# #     try:
# #         import yaml  # type: ignore
# #     except Exception as e:
# #         raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e
# #
# #     with cfg_path.open("r", encoding="utf-8") as f:
# #         cfg = yaml.safe_load(f)
# #
# #     if not isinstance(cfg, dict):
# #         raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
# #
# #     return cfg
# #
# #
# # def _build_cv_from_yaml(cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int]:
# #     """
# #     Baut:
# #       - params (QcCvParams) aus YAML
# #       - ref_marker (1D float32)
# #       - line_width_px default aus YAML
# #     ACHTUNG: n_rods NICHT aus YAML erzwingen, sondern später aus x_lines (Calibration Arrays).
# #     """
# #     for k in ("ref_marker", "o_m_list_mid"):
# #         if k not in cfg:
# #             raise KeyError(f"cv_config.yaml missing required key: {k}")
# #
# #     ref_marker = np.asarray(cfg["ref_marker"], dtype=np.float32).reshape(-1)
# #     o_m_list_mid = np.asarray(cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
# #     line_width_px = int(cfg.get("line_width", 10))
# #
# #     params = QcCvParams(
# #         o_c=float(cfg.get("o_c", 40.0)),
# #         n_b=int(cfg.get("n_b", 3)),
# #         n_ph=int(cfg.get("n_ph", 5)),
# #         s_m=float(cfg.get("s_m_all", 13.0)),
# #         o_m_list_mid=o_m_list_mid,
# #         d_y_phase=int(cfg.get("d_y_phasenmessung", 3)),
# #         d_x_phase=int(cfg.get("d_x_phasenmessung", 20)),
# #         T_s_1=float(cfg.get("T_s_1", 16.0)),
# #         phase_shift=float(cfg.get("phase_shift", QcCvParams().phase_shift)),
# #         dft_correction_amp=float(cfg.get("dft_correction_amp", QcCvParams().dft_correction_amp)),
# #         dft_correction_phase=float(cfg.get("dft_correction_phase", QcCvParams().dft_correction_phase)),
# #     )
# #
# #     return params, ref_marker, line_width_px
# #
# #
# # # -----------------------
# # #   Main (offline CV pass)
# # # -----------------------
# #
# # def run_posthoc_qc(
# #     *,
# #     run_dir: Path,
# #     config: LiveQcConfig = LiveQcConfig(),
# # ) -> LiveQcResult:
# #     """
# #     Offline CV-Auswertung (KEIN live):
# #       - Iteriert ALLE Frames aus <run_dir>/raw_chunks/chunk_*.npy (RAM-schonend via mmap)
# #       - Kalibriert jeden Frame mit combined_map (cv2.remap)
# #       - Ruft pro Frame und pro Rod estimate_and_log(...) auf (schreibt cv_logs.csv)
# #       - Erstellt zusätzlich qc_results.{json,csv} (kompakte Auswertung: Translation/Rotation pro Rod×Frame + Summary)
# #
# #     Erwartete Calibration Arrays in artifacts/calibrations/<calib_id>/arrays:
# #       - combined_map.npy
# #       - x_lines.npy
# #       - optional: line_width_px.npy (sonst YAML default)
# #       - optional: interpolation in metadata (hier: default linear; falls du es gespeichert hast, kannst du es nachziehen)
# #     """
# #     run_dir = Path(run_dir)
# #
# #     # ---------- Log-Pfad (wie gewünscht) ----------
# #     cv_logging_csv = REPO_ROOT / "data" / "raw" / run_dir.name / "cv_logs.csv"
# #     _ensure_dir(cv_logging_csv.parent)
# #
# #     # ---------- CV params aus YAML ----------
# #     cv_cfg = _load_cv_config_yaml(REPO_ROOT)
# #     params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)
# #
# #     # ---------- Calibration Arrays ----------
# #     artifacts_root = (REPO_ROOT / config.artifacts_root).resolve() if not Path(config.artifacts_root).is_absolute() else Path(config.artifacts_root)
# #     calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)
# #     arrays = load_calibration_arrays(artifacts_root, calib_id)
# #     arrays_dir = get_arrays_dir(artifacts_root, calib_id)
# #
# #
# #
# #     # Pflicht: combined_map + x_lines
# #     if "combined_map" not in arrays:
# #         raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
# #     if "x_lines" not in arrays:
# #         raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")
# #
# #     combined_map = np.asarray(arrays["combined_map"])
# #     x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
# #     n_rods = int(x_lines.shape[0])
# #     if x_lines.shape[0] != n_rods:
# #         raise ValueError("x_lines length mismatch")
# #
# #     # Sanity: params.o_m_list_mid muss zu n_rods passen
# #     if params.o_m_list_mid is None:
# #         raise ValueError("params.o_m_list_mid is None (required).")
# #     if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
# #         raise ValueError(
# #             f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
# #             f"but x_lines has {n_rods} rods."
# #         )
# #
# #     # line_width: YAML default, arrays override falls vorhanden
# #     line_width_px = int(line_width_yaml)
# #     if "line_width_px" in arrays:
# #         try:
# #             line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
# #         except Exception:
# #             lw = np.asarray(arrays["line_width_px"]).reshape(-1)
# #             line_width_px = int(np.median(lw))
# #
# #     # interpolation: default linear (du kannst es später aus calibration metadata ziehen)
# #     interpolation = "linear"
# #     interp = cv2.INTER_LINEAR if interpolation.lower() == "linear" else cv2.INTER_NEAREST
# #
# #     # y-mm + angle-zero calibration (optional; comes from rod_range_calibration)
# #     y_mm_calib: YMmCalibrationPerRod | None = None
# #     angle_zero_calib: AngleZeroPerRod | None = None
# #     rod_calib_id: str | None = None
# #
# #     # pointer = read_active_calibration_pointer(artifacts_root / config.registry_relpath)
# #     pointer = read_active_calibration_pointer()
# #     rod_calib_id = pointer.rod_calib_id
# #
# #     try:
# #         # rod_calib_id = read_active_rod_calibration_id(artifacts_root, config.registr#y_relpath)
# #         rod_arrays = load_rod_calibration_arrays(rod_calib_id=rod_calib_id, artifacts_root=artifacts_root)
# #
# #         y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
# #         y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
# #         y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
# #         y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
# #         angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)
# #
# #         if y_min_px.shape[0] == n_rods:
# #             y_mm_calib = YMmCalibrationPerRod(
# #                 rods={
# #                     int(r): RodYCalibration(
# #                         y_min_px=float(y_min_px[r]),
# #                         y_max_px=float(y_max_px[r]),
# #                         y_min_mm=float(y_min_mm[r]),
# #                         y_max_mm=float(y_max_mm[r]),
# #                     )
# #                     for r in range(n_rods)
# #                 }
# #             )
# #             angle_zero_calib = AngleZeroPerRod(
# #                 rods={int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r])) for r in range(n_rods)}
# #             )
# #         else:
# #             # silently disable if mismatch (keeps CV runnable)
# #             y_mm_calib = None
# #             angle_zero_calib = None
# #     except Exception:
# #         # Rod calibration is optional
# #         y_mm_calib = None
# #         angle_zero_calib = None
# #
# #     # ---------- Iterate ALL frames ----------
# #     raw_chunks_dir = run_dir / config.raw_chunks_relpath
# #     if not raw_chunks_dir.exists():
# #         raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")
# #
# #     per_frame: List[RodFrameQc] = []
# #
# #     log_dir = run_dir / config.metadata_relpath / "cv_logs"
# #     recs = _open_per_rod_recorders(log_dir, n_rods)
# #
# #     try:
# #         for gi, frame_raw in iter_frames_from_raw_chunks(raw_chunks_dir, mmap=True, show_progress=True):
# #             # 1) ensure contiguous for OpenCV remap
# #             frame_raw = np.ascontiguousarray(frame_raw)
# #
# #             # 2) calibrate frame (undistort + homography via combined_map)
# #             frame_cal = cv2.remap(frame_raw, combined_map, None, interp)
# #
# #             # 3) algorithms expects float32 grayscale 2D
# #             frame_gray = frame_cal.astype(np.float32)
# #
# #             # 4) per rod: estimate + log
# #             for r in range(n_rods):
# #                 outputs = estimate_and_log(
# #                     recs[r],  # <-- pro Rod eigener Recorder
# #                     run_id=run_dir.name,
# #                     frame_idx=int(gi),
# #                     timestamp_ns=None,
# #                     img_gray=frame_gray,
# #                     x_line=int(x_lines[r]),
# #                     line_width=int(line_width_px),
# #                     ref_marker=ref_marker,
# #                     rod_index=int(r),
# #                     params=params,
# #                     y_trans_hint=0.0,
# #                     y_mm_calib=y_mm_calib,
# #                     angle_zero_calib=angle_zero_calib,
# #                 )
# #
# #                 # outputs: (pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm)
# #                 pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
# #
# #                 # y_trans_px ist *definiert* als pos_int_px + o_c (gleiches wie dbg["y_trans"])
# #                 y_trans_px = float(pos_int_px + params.o_c)
# #
# #                 per_frame.append(
# #                     RodFrameQc(
# #                         rod_index=int(r),
# #                         frame_index_global=int(gi),
# #                         corr_pos_int=float(pos_int_px),
# #                         y_trans_px=float(y_trans_px),
# #                         y_trans_mm=float(y_trans_mm),
# #                         angle_combined_deg=float(angle_combined),
# #                         angle_gray_corr_deg=float(angle_gray_corr),
# #                         angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
# #                         phase_corrected_deg=float(phase_corrected),
# #                     )
# #                 )
# #     finally:
# #         _close_recorders(recs)
# #
# #     # ---------- Summaries / Outputs ----------
# #     per_rod_summary = _summarize_per_rod(per_frame, n_rods)
# #
# #     notes: Dict[str, Any] = {
# #         "repo_root": str(REPO_ROOT),
# #         "cv_config_path": str(REPO_ROOT / "configs" / "computer_vision" / "cv_config.yaml"),
# #         "cv_logging_csv": str(cv_logging_csv),
# #         "run_dir": str(run_dir),
# #         "calib_id": str(calib_id),
# #         "arrays_dir": str(arrays_dir),
# #         "arrays_present": sorted(list(arrays.keys())),
# #         "n_frames_processed": int(len(per_frame) // max(1, n_rods)),
# #         "n_rods": int(n_rods),
# #         "x_lines": x_lines.astype(int).tolist(),
# #         "line_width_px": int(line_width_px),
# #         "interpolation": interpolation,
# #         "y_mm_calib_enabled": bool(y_mm_calib is not None),
# #         "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
# #         "angle_zero_calib_enabled": bool(angle_zero_calib is not None),
# #         "calibration_applied": True,
# #     }
# #
# #     result = LiveQcResult(
# #         calib_id=str(calib_id),
# #         run_dir=run_dir,
# #         arrays_dir=arrays_dir,
# #         per_frame=per_frame,
# #         per_rod_summary=per_rod_summary,
# #         notes=notes,
# #     )
# #
# #     metadata_dir = run_dir / config.metadata_relpath
# #     _ensure_dir(metadata_dir)
# #
# #     if config.write_json:
# #         (metadata_dir / f"{config.out_basename}.json").write_text(
# #             json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
# #             encoding="utf-8",
# #         )
# #
# #     if config.write_csv:
# #         _write_qc_csv(metadata_dir / f"{config.out_basename}.csv", per_frame)
# #
# #     return result
# #
# #
# #
