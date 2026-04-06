"""
    Erstellt ein image mit den punkten und Boxen für die CV!
    Kann also als Kontrolle dienen, ob die Punkte alle richtig gesetzt wurden.
"""


from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import cv2  # type: ignore
import numpy as np
import yaml  # type: ignore

from foosball_skill_sequencing.common.registry import read_active_calibration_pointer
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
    load_calibration_arrays,
    read_active_calibration_id,
)
from foosball_skill_sequencing.calibration.rod_range_calibration.io import (
    load_rod_calibration_arrays,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    QcCvParams,
    YMmCalibrationPerRod,
    RodYCalibration,
    AngleZeroPerRod,
    RodAngleZeroCalibration,
    estimate_translation_and_rotation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_cv_config_yaml(repo_root: Path) -> Dict[str, Any]:
    cfg_path = repo_root / "configs" / "computer_vision" / "cv_config.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"cv_config.yaml not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"cv_config.yaml did not parse to dict: {cfg_path}")
    return cfg


def _build_cv_from_yaml(cfg: Dict[str, Any]) -> tuple[QcCvParams, np.ndarray, int]:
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


def _to_int_scalar(x: np.ndarray) -> int:
    if x.ndim == 0:
        return int(x.item())
    raise ValueError(f"Expected scalar array, got shape={x.shape}")


def _load_optional_rod_calibration(
    *,
    artifacts_root: Path,
    n_rods: int,
) -> tuple[YMmCalibrationPerRod | None, AngleZeroPerRod | None, str | None]:
    pointer = read_active_calibration_pointer()
    rod_calib_id = pointer.rod_calib_id

    if not rod_calib_id:
        return None, None, None

    try:
        rod_arrays = load_rod_calibration_arrays(
            rod_calib_id=rod_calib_id,
            artifacts_root=artifacts_root,
        )

        y_min_px = np.asarray(rod_arrays["rod_y_min_px"], dtype=np.float32).reshape(-1)
        y_max_px = np.asarray(rod_arrays["rod_y_max_px"], dtype=np.float32).reshape(-1)
        y_min_mm = np.asarray(rod_arrays["rod_y_min_mm"], dtype=np.float32).reshape(-1)
        y_max_mm = np.asarray(rod_arrays["rod_y_max_mm"], dtype=np.float32).reshape(-1)
        angle_zero = np.asarray(rod_arrays["rod_angle_zero_deg"], dtype=np.float32).reshape(-1)

        if y_min_px.shape[0] != n_rods:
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
            rods={
                int(r): RodAngleZeroCalibration(angle_zero_deg=float(angle_zero[r]))
                for r in range(n_rods)
            }
        )
        return y_mm_calib, angle_zero_calib, rod_calib_id
    except Exception:
        return None, None, rod_calib_id


def _draw_cross(img: np.ndarray, x: int, y: int, color: tuple[int, int, int], size: int = 4, thickness: int = 1) -> None:
    cv2.line(img, (x - size, y), (x + size, y), color, thickness)
    cv2.line(img, (x, y - size), (x, y + size), color, thickness)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True, help="Pfad zu einem einzelnen Raw-PNG")
    ap.add_argument("--out", type=str, required=True, help="Pfad zum annotierten kalibrierten Bild")
    ap.add_argument("--json-out", type=str, default=None, help="Optionaler Pfad für Debug-JSON")
    ap.add_argument("--artifacts-root", type=str, default="artifacts")
    args = ap.parse_args()

    image_path = Path(args.image).expanduser().resolve()
    out_path = Path(args.out).expanduser().resolve()
    json_out_path = Path(args.json_out).expanduser().resolve() if args.json_out else None

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    artifacts_root = (REPO_ROOT / args.artifacts_root).resolve() if not Path(args.artifacts_root).is_absolute() else Path(args.artifacts_root)

    cfg = _load_cv_config_yaml(REPO_ROOT)
    params, ref_marker, line_width_yaml = _build_cv_from_yaml(cfg)

    calib_id = read_active_calibration_id(artifacts_root, Path("registry/active_calibration_pointer.json"))
    arrays = load_calibration_arrays(artifacts_root, calib_id)

    if "combined_map" not in arrays:
        raise KeyError("Calibration arrays missing 'combined_map'")
    if "x_lines" not in arrays:
        raise KeyError("Calibration arrays missing 'x_lines'")

    combined_map = np.asarray(arrays["combined_map"])
    x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
    n_rods = int(x_lines.shape[0])

    line_width_px = int(line_width_yaml)
    if "line_width_px" in arrays:
        try:
            line_width_px = _to_int_scalar(np.asarray(arrays["line_width_px"]))
        except Exception:
            line_width_px = int(np.median(np.asarray(arrays["line_width_px"]).reshape(-1)))

    y_mm_calib, angle_zero_calib, rod_calib_id = _load_optional_rod_calibration(
        artifacts_root=artifacts_root,
        n_rods=n_rods,
    )

    img_raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img_raw is None:
        raise RuntimeError(f"Could not read image as grayscale: {image_path}")

    img_raw = np.ascontiguousarray(img_raw)
    img_cal = cv2.remap(img_raw, combined_map, None, cv2.INTER_LINEAR)
    img_gray = img_cal.astype(np.float32)

    vis = cv2.cvtColor(img_cal, cv2.COLOR_GRAY2BGR)
    debug_out: Dict[str, Any] = {
        "image": str(image_path),
        "out": str(out_path),
        "calib_id": str(calib_id),
        "rod_calib_id": str(rod_calib_id) if rod_calib_id else None,
        "line_width_px": int(line_width_px),
        "rods": [],
    }

    for r in range(n_rods):
        outputs, dbg = estimate_translation_and_rotation(
            img_gray,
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

        x_line = int(x_lines[r])
        y_trans = int(round(float(dbg["y_trans"])))
        idx_min = int(dbg["idx_min"])
        idx_max = int(dbg["idx_max"])
        idx_bits = [int(v) for v in dbg.get("idx_bits", [])]
        x0 = int(dbg["x0"])
        x1 = int(dbg["x1"])
        y_a = int(dbg["y_a"])
        y_b = int(dbg["y_b"])
        x_a = int(dbg["x_a"])
        x_b = int(dbg["x_b"])
        bits = list(dbg.get("bits", []))

        cv2.rectangle(vis, (x0, 0), (x1 - 1, vis.shape[0] - 1), (80, 80, 80), 1)
        cv2.line(vis, (x_line, 0), (x_line, vis.shape[0] - 1), (0, 0, 255), 1)

        _draw_cross(vis, x_line, y_trans, (255, 255, 255), size=5, thickness=2)
        _draw_cross(vis, x_line, idx_min, (0, 255, 255), size=4, thickness=2)
        _draw_cross(vis, x_line, idx_max, (0, 0, 0), size=4, thickness=2)

        for i, yb in enumerate(idx_bits):
            if i < len(bits) and int(bits[i]) == 1:
                color = (0, 0, 0)
            else:
                color = (255, 255, 255)
            _draw_cross(vis, x_line, int(yb), color, size=3, thickness=2)

        cv2.rectangle(vis, (x_a, y_a), (x_b - 1, y_b - 1), (255, 0, 255), 1)

        cv2.putText(
            vis,
            f"rod {r}",
            (x_line + 6, max(20, y_trans - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        rod_debug = {
            "rod_index": int(r),
            "x_line": x_line,
            "outputs": {
                "pos_int_px": float(outputs[0]),
                "angle_combined_deg": float(outputs[1]),
                "angle_gray_corr_deg": float(outputs[2]),
                "angle_gray_cut_corr_deg": float(outputs[3]),
                "phase_corrected_deg": float(outputs[4]),
                "y_trans_mm": float(outputs[5]),
            },
            "debug": dbg,
        }
        debug_out["rods"].append(rod_debug)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)

    if json_out_path is not None:
        json_out_path.parent.mkdir(parents=True, exist_ok=True)
        json_out_path.write_text(json.dumps(debug_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[OK] annotated image written: {out_path}")
    if json_out_path is not None:
        print(f"[OK] debug json written: {json_out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())