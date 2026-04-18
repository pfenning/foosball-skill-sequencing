from __future__ import annotations


import sys
from pathlib import Path

_THIS_DIR = Path(__file__).resolve().parent
_SRC_ROOT = Path(__file__).resolve().parents[3]

# Verhindert, dass lokales "types.py" das stdlib-Modul "types" überschattet
try:
    sys.path.remove(str(_THIS_DIR))
except ValueError:
    pass

# Projekt-"src" sicher auf den Importpfad setzen
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))



import argparse
import json
from typing import Dict, Optional

import cv2  # type: ignore
import numpy as np





REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (  # noqa: E402
    get_arrays_dir,
    load_calibration_arrays,
    read_active_calibration_id,
)
from foosball_skill_sequencing.common.registry import read_active_calibration_pointer
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.run_cv_legacy import (  # noqa: E402
    _build_cv_from_yaml,
    _load_cv_config_yaml,
    _summarize_per_rod,
    _write_qc_csv_NEW,
    _build_angle_zero_calibration_from_active_rod_calibration,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (  # noqa: E402
    CV_LOG_HEADER,
    PerRodPerFrame_Recorder,
    estimate_and_log,
    AngleZeroPerRod,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.qc_types import (  # noqa: E402
    LiveQcConfig,
    LiveQcResult,
    RodFrameQc,
    NEWRodFrameQc,
)



def _parse_args(image_path, output_path) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Führt die Legacy-CV-Pipeline auf GENAU EINEM Bild aus."
    )
    parser.add_argument("--image", type=Path, default= image_path , help="Pfad zum Einzelbild")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=output_path,
        help="Ausgabeordner für JSON/CSV/logs. Default: <bildordner>/single_image_cv/<bildname>",
    )
    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
        help="Frame-Index, der in die Ausgabe geschrieben wird (nur Metadatum).",
    )
    return parser.parse_args()


def _ensure_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"Unerwartete Bildform: {image.shape}")


def _open_per_rod_recorders(log_dir: Path, n_rods: int, run_id: str) -> Dict[int, PerRodPerFrame_Recorder]:
    log_dir.mkdir(parents=True, exist_ok=True)
    recs: Dict[int, PerRodPerFrame_Recorder] = {}
    for r in range(n_rods):
        p = log_dir / f"{run_id}_rod{r:02d}_cv_log.csv"
        recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
    return recs


def run_posthoc_cv_single_image(
    *,
    image_path: Path,
    frame_index: int = 0,
    output_dir: Path | None = None,
    config: LiveQcConfig = LiveQcConfig(),
) -> LiveQcResult:
    image_path = Path(image_path).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Bild nicht gefunden: {image_path}")

    if output_dir is None:
        output_dir = image_path.parent / "single_image_cv" / image_path.stem
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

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
            line_width_px = int(np.asarray(arrays["line_width_px"]).item())
        except Exception:
            lw = np.asarray(arrays["line_width_px"]).reshape(-1)
            line_width_px = int(np.median(lw))

    interp = cv2.INTER_LINEAR


#############################################################################
    # ---------- Optional: y-mm + angle-zero calibration ----------
    # y_mm_calib: Optional[YMmCalibrationPerRod] = None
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

        angle_zero_calib = _build_angle_zero_calibration_from_active_rod_calibration(
            artifacts_root=artifacts_root,
            rod_calib_id=str(rod_calib_id),
        )
    except Exception as e:
        print(f"[RUN_CV] calibration fallback: disabling y_mm/zero-angle because: {e}")
        y_mm_calib = None
        angle_zero_calib = None




#############################################################################
    # ---------- Einzelbild laden ----------
    img_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img_raw is None:
        raise RuntimeError(f"Bild konnte nicht gelesen werden: {image_path}")

    img_gray = _ensure_gray(img_raw)
    img_gray = np.ascontiguousarray(img_gray)

    # ---------- Einmalig wie im normalen posthoc-CV ----------
    frame_cal = cv2.remap(img_gray, combined_map, None, interp)
    frame_gray = frame_cal.astype(np.float32)

    per_frame: list[NEWRodFrameQc] = []
    recs = _open_per_rod_recorders(output_dir / "rod_cv_logs", n_rods, image_path.stem)


###########################################
    try:
        for r in range(n_rods):
            outputs, row = estimate_and_log(
                recs[r],
                run_id=image_path.stem,
                frame_idx=int(frame_index),
                timestamp_ns=None,
                img_gray=frame_gray,
                x_line=int(x_lines[r]),
                line_width=int(line_width_px),
                ref_marker=ref_marker,
                rod_index=int(r),
                params=params,
                y_trans_hint=0.0,
                y_mm_calib=None,
                angle_zero_calib=angle_zero_calib,
            )

            pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_mm = outputs
            y_trans_px = float(pos_int_px + params.o_c)

            per_frame.append(
                NEWRodFrameQc(
                    rod_index=int(r),
                    frame_index_global=int(frame_index),
                    corr_pos_int=float(pos_int_px),
                    y_trans_px=float(y_trans_px),
                    y_trans_mm=float(y_trans_mm),
                    angle_combined_deg=float(angle_combined),
                    angle_comb_unwrapped= float(row["angle_comb_unwrapped"]),
                    angle_comb_calib= float(row["angle_comb_calib"]),
                    angle_comb_calib_unwrapped= float(row["angle_comb_calib_unwrapped"]),
                    # "angle_comb_unwrapped": float(outputs[angle_comb_unwrapped]),
                    # "angle_comb_calib": float(angle_comb_calib),
                    # "angle_comb_calib_unwrapped": float(angle_comb_calib_unwrapped),
                        # angle_gray_corr_deg=float(angle_gray_corr),
                        # angle_gray_cut_corr_deg=float(angle_gray_cut_corr),
                        # phase_corrected_deg=float(phase_corrected),
                )
            )
    finally:
        for rec in recs.values():
            rec.close()

    per_rod_summary = _summarize_per_rod(per_frame, n_rods)

    notes = {
        "repo_root": str(REPO_ROOT),
        "image_path": str(image_path),
        "calib_id": str(calib_id),
        "arrays_dir": str(arrays_dir),
        "arrays_present": sorted(list(arrays.keys())),
        "n_frames_processed": 1,
        "n_rods": int(n_rods),
        "x_lines": x_lines.astype(int).tolist(),
        "line_width_px": int(line_width_px),
        "interpolation": "linear",
        "calibration_applied": True,
        "y_mm_calib_enabled": False,
        "angle_zero_calib_enabled": True,
    }

    result = LiveQcResult(
        calib_id=str(calib_id),
        run_dir=image_path.parent,
        arrays_dir=arrays_dir,
        per_frame=per_frame,
        per_rod_summary=per_rod_summary,
        notes=notes,
    )

    if config.write_json:
        (output_dir / f"{config.out_basename}.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if config.write_csv:
        _write_qc_csv_NEW(output_dir / f"{config.out_basename}.csv", per_frame)

    return result


if __name__ == "__main__":
    INPUT_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-18_calib_rods\rod_max\rod_max.png")
    OUTPUT_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-18_calib_rods\rod_max")
    args = _parse_args(INPUT_PATH, OUTPUT_PATH)
    result = run_posthoc_cv_single_image(
        image_path=args.image,
        frame_index=args.frame_index,
        output_dir=args.output_dir,
    )

    print("\n=== Single-image CV fertig ===")
    print(f"Bild       : {args.image}")
    print(f"Output path: {args.output_dir}")
    print(f"Calib ID   : {result.calib_id}")
    print(f"Rods       : {len(result.per_rod_summary)}")
    for row in result.per_frame:
        print(
            f"rod={row.rod_index} | y_px={row.y_trans_px:.3f} | "
            f"angle={row.angle_combined_deg:.3f} deg | "
            f"calib_angle={row.angle_comb_calib:.3f}"
        )


