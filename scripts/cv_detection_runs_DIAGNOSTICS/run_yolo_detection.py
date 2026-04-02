from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np

try:
    import yaml  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyYAML fehlt. Bitte `pip install pyyaml` installieren.") from e

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    AngleZeroPerRod,
    QcCvParams,
    RodAngleZeroCalibration,
    RodYCalibration,
    YMmCalibrationPerRod,
    estimate_translation_and_rotation,
    unwrap_deg,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.yolo_ball_detection.ball_detection import YoloBallDetector
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
    load_calibration_arrays,
    read_active_calibration_id,
    read_active_rod_calibration_id,
)

try:
    from foosball_skill_sequencing.calibration.rod_range_calibration.io import (
        load_rod_calibration_arrays,
    )
except Exception:  # pragma: no cover
    load_rod_calibration_arrays = None  # type: ignore


ROD_NAMES_DEFAULT = ["Keeper_W", "Offense_B", "Mid_B", "Defense_B", "Keeper_B"]


class AngleUnwrapper:
    def __init__(self) -> None:
        self._state: Dict[Tuple[str, int], Tuple[float, float]] = {}

    def unwrap(self, key: str, rod_index: int, wrapped_deg: float) -> float:
        state_key = (key, int(rod_index))
        wrapped_deg = float(wrapped_deg)

        if state_key not in self._state:
            self._state[state_key] = (wrapped_deg, wrapped_deg)
            return wrapped_deg

        prev_wrapped, prev_unwrapped = self._state[state_key]
        out = unwrap_deg(prev_wrapped, prev_unwrapped, wrapped_deg)
        self._state[state_key] = (wrapped_deg, float(out))
        return float(out)



def _repo_root_from_file() -> Path:
    # Erwartetes Layout:
    # <repo>/src/foosball_skill_sequencing/postrun_computer_vision/run_yolo_detection.py
    return Path(__file__).resolve().parents[1]



def _parse_object_classes(value: Any) -> List[int]:
    if isinstance(value, list):
        return [int(v) for v in value]
    if isinstance(value, tuple):
        return [int(v) for v in value]
    if isinstance(value, str):
        return [int(v) for v in json.loads(value.replace("'", '"'))]
    raise ValueError(f"Ungültiger object_classes-Wert: {value!r}")



def _load_cv_config(repo_root: Path) -> Dict[str, Any]:
    cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cv_config.yaml nicht gefunden: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError(f"Ungültige CV-Konfiguration in {cfg_path}")
    return cfg



def _build_cv_params(cv_cfg: Dict[str, Any]) -> Tuple[QcCvParams, np.ndarray, int, List[str]]:
    ref_marker = np.asarray(cv_cfg["ref_marker"], dtype=np.float32).reshape(-1)
    o_m_list_mid = np.asarray(cv_cfg["o_m_list_mid"], dtype=np.float32).reshape(-1)
    line_width_px = int(cv_cfg.get("line_width", 10))
    rod_names = list(cv_cfg.get("rod_names", ROD_NAMES_DEFAULT))

    params = QcCvParams(
        o_c=float(cv_cfg.get("o_c", 40.0)),
        n_b=int(cv_cfg.get("n_b", 3)),
        n_ph=int(cv_cfg.get("n_ph", 5)),
        s_m=float(cv_cfg.get("s_m_all", 13.0)),
        o_m_list_mid=o_m_list_mid,
        d_y_phase=int(cv_cfg.get("d_y_phasenmessung", 3)),
        d_x_phase=int(cv_cfg.get("d_x_phasenmessung", 20)),
        T_s_1=float(cv_cfg.get("T_s_1", 16.0)),
        phase_shift=float(cv_cfg.get("phase_shift", 3.7197203970856743)),
        dft_correction_amp=float(cv_cfg.get("dft_correction_amp", 0.3)),
        dft_correction_phase=float(cv_cfg.get("dft_correction_phase", 1.0)),
    )
    return params, ref_marker, line_width_px, rod_names



def _load_y_mm_and_angle_zero_calibration(
    *,
    artifacts_root: Path,
    registry_relpath: Path,
    n_rods: int,
) -> Tuple[Optional[YMmCalibrationPerRod], Optional[AngleZeroPerRod], Optional[str]]:
    if load_rod_calibration_arrays is None:
        return None, None, None

    try:
        rod_calib_id = read_active_rod_calibration_id(artifacts_root, registry_relpath)
        rod_arrays = load_rod_calibration_arrays(rod_calib_id=rod_calib_id, artifacts_root=artifacts_root)

        y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
        y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
        y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
        y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
        angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)

        if not (len(y_min_px) == len(y_max_px) == len(y_min_mm) == len(y_max_mm) == len(angle_zero) == n_rods):
            return None, None, rod_calib_id

        y_mm_calib = YMmCalibrationPerRod(
            rods={
                int(r): RodYCalibration(
                    y_min_px=float(y_min_px[r]),
                    y_max_px=float(y_max_px[r]),
                    y_min_mm=float(y_min_mm[r]),
                    y_max_mm=float(y_max_mm[r]),
                )
                for r in range(n_rods)
            }
        )
        angle_zero_calib = AngleZeroPerRod(
            rods={int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r])) for r in range(n_rods)}
        )
        return y_mm_calib, angle_zero_calib, rod_calib_id
    except Exception:
        return None, None, None



def iter_frames_from_frames_csv(
    run_dir: Path,
    *,
    frames_csv_name: str = "frames.csv",
    raw_chunks_dirname: str = "raw_chunks",
    mmap: bool = True,
) -> Iterator[Tuple[Dict[str, Any], np.ndarray]]:
    """
    Liest Frames streng nach `frames.csv`.
    Damit ist die Zuordnung globaler Index ↔ Chunk ↔ Timestamp explizit an den gespeicherten Metadaten gebunden.
    """
    run_dir = Path(run_dir)
    frames_csv = run_dir / frames_csv_name
    raw_chunks_dir = run_dir / raw_chunks_dirname

    if not frames_csv.exists():
        raise FileNotFoundError(f"frames.csv nicht gefunden: {frames_csv}")
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(f"raw_chunks-Ordner nicht gefunden: {raw_chunks_dir}")

    chunk_cache: Dict[int, np.ndarray] = {}

    with frames_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    rows.sort(key=lambda r: int(r["frame_idx"]))

    for row in rows:
        frame_idx = int(row["frame_idx"])
        chunk_id = int(row["chunk_id"])
        index_in_chunk = int(row["index_in_chunk"])

        if chunk_id not in chunk_cache:
            chunk_path = raw_chunks_dir / f"chunk_{chunk_id:04d}.npy"
            if not chunk_path.exists():
                raise FileNotFoundError(f"Chunk-Datei fehlt für frames.csv-Eintrag: {chunk_path}")
            chunk_cache[chunk_id] = np.load(chunk_path, mmap_mode="r" if mmap else None, allow_pickle=False)

        arr = chunk_cache[chunk_id]
        frame = arr[index_in_chunk]
        meta = {
            "frame_idx": frame_idx,
            "chunk_id": chunk_id,
            "index_in_chunk": index_in_chunk,
            "ts_cam_ns": row.get("ts_cam_ns", ""),
            "ts_host_receive_s": row.get("ts_host_receive_s", ""),
            "delta_cam_ns": row.get("delta_cam_ns", ""),
            "delta_host_s": row.get("delta_host_s", ""),
            "host_proc_s": row.get("host_proc_s", ""),
        }
        yield meta, frame



def _best_markers_per_rod(markers_sorted_x: List[Any], n_rods: int) -> List[Optional[Any]]:
    if not markers_sorted_x:
        return [None] * n_rods

    selected = markers_sorted_x[:n_rods]
    if len(selected) < n_rods:
        selected = selected + [None] * (n_rods - len(selected))
    return selected



def _calibrate_frame(frame_raw: np.ndarray, combined_map: np.ndarray, interpolation: int) -> np.ndarray:
    frame_raw = np.ascontiguousarray(frame_raw)
    return cv2.remap(frame_raw, combined_map, None, interpolation)



def _write_rows_to_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("Keine Ergebniszeilen zum Schreiben vorhanden.")

    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)



def run_yolo_detection(
    *,
    run_dir: Path,
    output_csv_name: str = "yolo_detection_results.csv",
    device: str = "cuda:0",
    artifacts_root: Path = Path("artifacts"),
    registry_relpath: Path = Path("registry/active_calibration_pointer.json"),
    use_yolo_translation: bool = True,
    write_debug_json: bool = True,
) -> Path:
    repo_root = _repo_root_from_file()
    run_dir = Path(run_dir).resolve()
    artifacts_root = (repo_root / artifacts_root).resolve() if not Path(artifacts_root).is_absolute() else Path(artifacts_root)

    # 1) CV-Parameter aus bestehender YAML
    cv_cfg = _load_cv_config(repo_root)
    params, ref_marker, line_width_px, rod_names = _build_cv_params(cv_cfg)

    # 2) Bestehende Kamera-/Geometriekalibrierung laden
    calib_id = read_active_calibration_id(artifacts_root, registry_relpath)
    calib_arrays = load_calibration_arrays(artifacts_root, calib_id)

    if "combined_map" not in calib_arrays:
        raise KeyError("Kalibrierungsarray 'combined_map' fehlt.")
    if "x_lines" not in calib_arrays:
        raise KeyError("Kalibrierungsarray 'x_lines' fehlt.")

    combined_map = np.asarray(calib_arrays["combined_map"])
    x_lines = np.asarray(calib_arrays["x_lines"], dtype=np.int32).reshape(-1)
    n_rods = int(x_lines.shape[0])

    if len(rod_names) != n_rods:
        rod_names = [f"rod{r}" for r in range(n_rods)]

    if params.o_m_list_mid is None or np.asarray(params.o_m_list_mid).reshape(-1).shape[0] != n_rods:
        raise ValueError(
            f"o_m_list_mid aus cv_config.yaml passt nicht zu x_lines. "
            f"o_m_list_mid={np.asarray(params.o_m_list_mid).reshape(-1).shape[0] if params.o_m_list_mid is not None else None}, "
            f"n_rods={n_rods}"
        )

    interp = cv2.INTER_LINEAR

    # 3) Optionale physikalische Rod-Kalibrierung
    y_mm_calib, angle_zero_calib, rod_calib_id = _load_y_mm_and_angle_zero_calibration(
        artifacts_root=artifacts_root,
        registry_relpath=registry_relpath,
        n_rods=n_rods,
    )

    # 4) YOLO-Detektor aus bestehender YAML initialisieren
    detector = YoloBallDetector(device=device, repo_root=repo_root)

    # 5) Über Frames iterieren, YOLO + bestehende CV-Algorithmen kombinieren
    rows: List[Dict[str, Any]] = []
    unwrapper = AngleUnwrapper()

    for meta, frame_raw in iter_frames_from_frames_csv(run_dir):
        frame_cal = _calibrate_frame(frame_raw, combined_map, interp)
        frame_u8 = np.clip(frame_cal, 0, 255).astype(np.uint8)
        frame_gray = frame_cal.astype(np.float32)

        det = detector.detect(frame_u8, expected_markers=n_rods)
        rod_markers = _best_markers_per_rod(det.markers_sorted_x, n_rods)

        row: Dict[str, Any] = {
            "frame_idx": int(meta["frame_idx"]),
            "chunk_id": int(meta["chunk_id"]),
            "index_in_chunk": int(meta["index_in_chunk"]),
            "ts_cam_ns": meta.get("ts_cam_ns", ""),
            "ts_host_receive_s": meta.get("ts_host_receive_s", ""),
            "delta_cam_ns": meta.get("delta_cam_ns", ""),
            "delta_host_s": meta.get("delta_host_s", ""),
            "host_proc_s": meta.get("host_proc_s", ""),
            "n_ball": int(len(det.balls)),
            "n_marker": int(len(det.markers)),
            "calib_id": str(calib_id),
            "rod_calib_id": str(rod_calib_id) if rod_calib_id is not None else "",
        }

        if det.best_ball is not None:
            row.update(
                {
                    "ball_detected": 1,
                    "ball_x_c": float(det.best_ball.x_c),
                    "ball_y_c": float(det.best_ball.y_c),
                    "ball_w": float(det.best_ball.w),
                    "ball_h": float(det.best_ball.h),
                    "ball_conf": float(det.best_ball.conf),
                }
            )
        else:
            row.update(
                {
                    "ball_detected": 0,
                    "ball_x_c": "",
                    "ball_y_c": "",
                    "ball_w": "",
                    "ball_h": "",
                    "ball_conf": "",
                }
            )

        for r in range(n_rods):
            rod_name = rod_names[r]
            marker = rod_markers[r]
            yolo_hint = float(marker.y_c) if marker is not None else 0.0

            if marker is not None:
                row[f"{rod_name}_marker_x_c"] = float(marker.x_c)
                row[f"{rod_name}_marker_y_c"] = float(marker.y_c)
                row[f"{rod_name}_marker_w"] = float(marker.w)
                row[f"{rod_name}_marker_h"] = float(marker.h)
                row[f"{rod_name}_marker_conf"] = float(marker.conf)
            else:
                row[f"{rod_name}_marker_x_c"] = ""
                row[f"{rod_name}_marker_y_c"] = ""
                row[f"{rod_name}_marker_w"] = ""
                row[f"{rod_name}_marker_h"] = ""
                row[f"{rod_name}_marker_conf"] = ""

            # A) reine bestehende CV-Schätzung via Korrelation
            (pos_int_corr, angle_comb_corr, angle_gray_corr, angle_gray_cut_corr, phase_corr, y_mm_corr), dbg_corr = (
                estimate_translation_and_rotation(
                    frame_gray,
                    x_line=int(x_lines[r]),
                    line_width=int(line_width_px),
                    ref_marker=ref_marker,
                    rod_index=int(r),
                    params=params,
                    y_trans_hint=0.0,
                    y_mm_calib=y_mm_calib,
                    angle_zero_calib=angle_zero_calib,
                    clamp_mm=True,
                    return_cv_logging=True,
                )
            )
            y_trans_corr_px = float(dbg_corr["y_trans"])

            row[f"{rod_name}_y_trans_corr_px"] = y_trans_corr_px
            row[f"{rod_name}_y_trans_corr_mm"] = float(y_mm_corr) if np.isfinite(y_mm_corr) else ""
            row[f"{rod_name}_angle_combined_corr_deg"] = float(angle_comb_corr)
            row[f"{rod_name}_angle_combined_corr_unwrapped_deg"] = unwrapper.unwrap("corr_combined", r, angle_comb_corr)
            row[f"{rod_name}_angle_gray_corr_deg"] = float(angle_gray_corr)
            row[f"{rod_name}_angle_gray_corr_unwrapped_deg"] = unwrapper.unwrap("corr_gray", r, angle_gray_corr)
            row[f"{rod_name}_angle_gray_cut_corr_deg"] = float(angle_gray_cut_corr)
            row[f"{rod_name}_angle_gray_cut_corr_unwrapped_deg"] = unwrapper.unwrap("corr_gray_cut", r, angle_gray_cut_corr)
            row[f"{rod_name}_phase_corr_deg"] = float(phase_corr)
            row[f"{rod_name}_corr_peak"] = dbg_corr.get("corr_peak", "")
            row[f"{rod_name}_corr_peak_ratio"] = dbg_corr.get("corr_peak_ratio", "")

            # B) YOLO-Translation als Hint; Rotation weiterhin mit bestehender Graycode/DFT-Logik
            if use_yolo_translation and marker is not None:
                (pos_int_yolo, angle_comb_yolo, angle_gray_yolo, angle_gray_cut_yolo, phase_yolo, y_mm_yolo), dbg_yolo = (
                    estimate_translation_and_rotation(
                        frame_gray,
                        x_line=int(x_lines[r]),
                        line_width=int(line_width_px),
                        ref_marker=ref_marker,
                        rod_index=int(r),
                        params=params,
                        y_trans_hint=yolo_hint,
                        y_mm_calib=y_mm_calib,
                        angle_zero_calib=angle_zero_calib,
                        clamp_mm=True,
                        return_cv_logging=True,
                    )
                )
                y_trans_yolo_px = float(dbg_yolo["y_trans"])

                row[f"{rod_name}_y_trans_yolo_px"] = y_trans_yolo_px
                row[f"{rod_name}_y_trans_yolo_mm"] = float(y_mm_yolo) if np.isfinite(y_mm_yolo) else ""
                row[f"{rod_name}_angle_combined_yolo_deg"] = float(angle_comb_yolo)
                row[f"{rod_name}_angle_combined_yolo_unwrapped_deg"] = unwrapper.unwrap("yolo_combined", r, angle_comb_yolo)
                row[f"{rod_name}_angle_gray_yolo_deg"] = float(angle_gray_yolo)
                row[f"{rod_name}_angle_gray_yolo_unwrapped_deg"] = unwrapper.unwrap("yolo_gray", r, angle_gray_yolo)
                row[f"{rod_name}_angle_gray_cut_yolo_deg"] = float(angle_gray_cut_yolo)
                row[f"{rod_name}_angle_gray_cut_yolo_unwrapped_deg"] = unwrapper.unwrap("yolo_gray_cut", r, angle_gray_cut_yolo)
                row[f"{rod_name}_phase_yolo_deg"] = float(phase_yolo)
                row[f"{rod_name}_used_yolo_hint"] = 1
                row[f"{rod_name}_corr_pos_int_px_from_yolo_run"] = float(pos_int_yolo)
            else:
                row[f"{rod_name}_y_trans_yolo_px"] = ""
                row[f"{rod_name}_y_trans_yolo_mm"] = ""
                row[f"{rod_name}_angle_combined_yolo_deg"] = ""
                row[f"{rod_name}_angle_combined_yolo_unwrapped_deg"] = ""
                row[f"{rod_name}_angle_gray_yolo_deg"] = ""
                row[f"{rod_name}_angle_gray_yolo_unwrapped_deg"] = ""
                row[f"{rod_name}_angle_gray_cut_yolo_deg"] = ""
                row[f"{rod_name}_angle_gray_cut_yolo_unwrapped_deg"] = ""
                row[f"{rod_name}_phase_yolo_deg"] = ""
                row[f"{rod_name}_used_yolo_hint"] = 0
                row[f"{rod_name}_corr_pos_int_px_from_yolo_run"] = ""

        rows.append(row)

    out_path = run_dir / output_csv_name
    _write_rows_to_csv(out_path, rows)

    if write_debug_json:
        debug_info = {
            "run_dir": str(run_dir),
            "output_csv": str(out_path),
            "repo_root": str(repo_root),
            "artifacts_root": str(artifacts_root),
            "calib_id": str(calib_id),
            "rod_calib_id": str(rod_calib_id) if rod_calib_id is not None else None,
            "n_rows": len(rows),
            "n_rods": n_rods,
            "x_lines": [int(x) for x in x_lines.tolist()],
            "rod_names": rod_names,
            "line_width_px": int(line_width_px),
            "use_yolo_translation": bool(use_yolo_translation),
            "notes": [
                "YOLO erkennt hier nur 'marker' und 'ball'.",
                "Die Rotationsschätzung bleibt daher Graycode/DFT-basiert und wird optional mit YOLO-Translation initialisiert.",
                "Die Ergebnisdatei liegt absichtlich direkt neben frames.csv.",
            ],
        }
        (run_dir / "yolo_detection_results.meta.json").write_text(
            json.dumps(debug_info, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return out_path



def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="YOLO-Ball-/Marker-Erkennung auf raw_chunks + frames.csv anwenden.")
    p.add_argument("--run-dir", type=Path, required=True, help="Run-Ordner mit frames.csv und raw_chunks/")
    p.add_argument("--output-csv-name", type=str, default="yolo_detection_results.csv")
    p.add_argument("--device", type=str, default="cuda:0", help="z.B. cuda:0 oder cpu")
    p.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    p.add_argument("--registry-relpath", type=Path, default=Path("registry/active_calibration_pointer.json"))
    p.add_argument("--disable-yolo-translation", action="store_true")
    p.add_argument("--disable-debug-json", action="store_true")
    return p



def main() -> None:
    args = _build_argparser().parse_args()
    out_path = run_yolo_detection(
        run_dir=args.run_dir,
        output_csv_name=args.output_csv_name,
        device=args.device,
        artifacts_root=args.artifacts_root,
        registry_relpath=args.registry_relpath,
        use_yolo_translation=not args.disable_yolo_translation,
        write_debug_json=not args.disable_debug_json,
    )
    print(f"Fertig. Ergebnis geschrieben nach: {out_path}")


if __name__ == "__main__":
    main()
