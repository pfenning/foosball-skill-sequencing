from __future__ import annotations


import sys
from builtins import float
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
    # _summarize_per_rod,
    _write_qc_csv,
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






def _open_per_rod_recorders(log_dir: Path, n_rods: int, run_id: str):  # -> Dict[int, PerRodPerFrame_Recorder]:
    log_dir.mkdir(parents=True, exist_ok=True)
    recs: Dict[int, PerRodPerFrame_Recorder] = {}

    for r in range(n_rods):
        p = log_dir / f"{run_id}_rod{r:02d}_cv_log.csv"
        recs[r] = PerRodPerFrame_Recorder(p, header=CV_LOG_HEADER)
    return recs









def save_rotation_marker_visualization_manual(
    *,
    img_gray: np.ndarray,
    output_dir: Path,
    image_stem: str,
    rod_index: int,
    x_line: int,
    y_trans: float,
    o_m_list_mid: np.ndarray,
    n_ph: int,
    s_m: float,
    d_y_phase: int,
    d_x_phase: int,
    deltas: Optional[list[float]] = None,
) -> None:
    """
    Visualisiert die Geometrie der Rotationsauslese für eine Stange
    und speichert die Bilder unter <output_dir>/rotation_marker_debug/.

    Es werden gezeichnet:
      - x_line
      - y_trans
      - y_rot_mid = y_trans + o_m
      - die n_ph Gray-Code-Samplepunkte
      - der Phasenpatch

    Die Funktion verändert keine bestehende Berechnung.
    """
    if img_gray.ndim != 2:
        raise ValueError("img_gray must be 2D grayscale")

    debug_dir = output_dir / "rotation_marker_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    if deltas is None:
        deltas = [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0]

    h, w = img_gray.shape
    base_o_m = float(o_m_list_mid[rod_index])

    for delta in deltas:
        o_m = base_o_m + float(delta)
        y_rot_mid = float(y_trans + o_m)

        vis = cv2.cvtColor(np.clip(img_gray, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

        # x_line
        cv2.line(vis, (int(x_line), 0), (int(x_line), h - 1), (0, 0, 255), 1)

        # y_trans
        pt_trans = (int(round(x_line)), int(round(y_trans)))
        cv2.drawMarker(
            vis,
            pt_trans,
            (0, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=14,
            thickness=1,
        )
        cv2.putText(
            vis,
            f"y_trans={y_trans:.2f}",
            (pt_trans[0] + 8, max(15, pt_trans[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

        # Rotationsmittelpunkt
        pt_mid = (int(round(x_line)), int(round(y_rot_mid)))
        cv2.drawMarker(
            vis,
            pt_mid,
            (255, 255, 0),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=14,
            thickness=1,
        )
        cv2.putText(
            vis,
            f"rot_mid={y_rot_mid:.2f} | o_m={o_m:.2f}",
            (pt_mid[0] + 8, max(15, pt_mid[1] - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )

        # Gray-Code-Bitbereich
        idx_min = int(round(y_trans + o_m - 3.0 * s_m))
        idx_max = int(round(y_trans + o_m + 3.0 * s_m))
        idx_min = int(np.clip(idx_min, 0, h - 1))
        idx_max = int(np.clip(idx_max, 0, h - 1))

        cv2.line(vis, (int(x_line) - 12, idx_min), (int(x_line) + 12, idx_min), (255, 255, 255), 1)
        cv2.line(vis, (int(x_line) - 12, idx_max), (int(x_line) + 12, idx_max), (255, 255, 255), 1)

        # Gray-Code-Samplepunkte
        for i in range(1, n_ph + 1):
            y_bit = float(y_trans + o_m + (i - 3) * s_m)
            y_bit_i = int(np.clip(round(y_bit), 0, h - 1))
            pt = (int(round(x_line)), y_bit_i)

            cv2.circle(vis, pt, 4, (255, 0, 255), -1)
            cv2.putText(
                vis,
                f"b{i} @ {y_bit:.2f}",
                (pt[0] + 8, max(15, pt[1] - 2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )

        # Phasenpatch
        y0 = float(y_trans + o_m + n_ph * s_m - 3.0 * s_m)
        y_a = int(np.clip(round(y0 - d_y_phase), 0, h - 1))
        y_b = int(np.clip(round(y0 + d_y_phase), 0, h))
        x_a = int(np.clip(round(x_line - d_x_phase), 0, w - 1))
        x_b = int(np.clip(round(x_line + d_x_phase), 0, w))

        cv2.rectangle(vis, (x_a, y_a), (x_b, y_b), (0, 165, 255), 1)
        cv2.putText(
            vis,
            f"phase patch | y0={y0:.2f}",
            (x_a, max(15, y_a - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 165, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.putText(
            vis,
            f"rod_index={rod_index} | x_line={x_line} | delta_o_m={delta:+.2f}",
            (10, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        out_path = debug_dir / f"{image_stem}_rod{rod_index:02d}_om_{delta:+.0f}.png"
        cv2.imwrite(str(out_path), vis)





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

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------- CV params aus YAML ----------
    cv_cfg = _load_cv_config_yaml(REPO_ROOT)  # fixer Pfad zu "cv_config.yaml" ab REPO_ROOT
    params, ref_marker, line_width_yaml = _build_cv_from_yaml(cv_cfg)  # wird alles aus der config geladen

    # ---------- Calibration Arrays ----------
    artifacts_root = (
        (REPO_ROOT / config.artifacts_root).resolve()  # holt nur Pfad zu /artifacts/
        if not Path(config.artifacts_root).is_absolute()
        else Path(config.artifacts_root)
    )

    # lädt ALLE werte aus den artifacts
    calib_id = read_active_calibration_id(artifacts_root, config.registry_relpath)  # holt sich die werte für die aktiven calib-ids
    arrays = load_calibration_arrays(artifacts_root, calib_id)  # hier sind ALLE arrays drin, die calib hat (homo, rod, ball, ...)
    arrays_dir = get_arrays_dir(artifacts_root, calib_id)  # Pfad zu dein einzelnen Arrays

    if "combined_map" not in arrays:
        raise KeyError("Calibration arrays missing 'combined_map' (combined_map.npy).")
    if "x_lines" not in arrays:
        raise KeyError("Calibration arrays missing 'x_lines' (x_lines.npy).")

    # aus den Kalibrierungen
    combined_map = np.asarray(arrays["combined_map"])
    x_lines = np.asarray(arrays["x_lines"], dtype=np.int32).reshape(-1)
    n_rods = int(x_lines.shape[0])  # Anzahl der x_lines = Anzahl der rods

    # aus der config
    int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0])  # if params.o_m_list_mid is None: raise ValueError("params.o_m_list_mid is None (required).")

    # if int(np.asarray(params.o_m_list_mid).reshape(-1).shape[0]) != n_rods:
    #     raise ValueError(
    #         f"Mismatch: o_m_list_mid has {np.asarray(params.o_m_list_mid).reshape(-1).shape[0]} "
    #         f"but x_lines has {n_rods} rods."
    #     )

    line_width_px = int(line_width_yaml)
    # if "line_width_px" in arrays:
    #     try:
    #         line_width_px = int(np.asarray(arrays["line_width_px"]).item())
    #     except Exception:
    #         lw = np.asarray(arrays["line_width_px"]).reshape(-1)
    #         line_width_px = int(np.median(lw))

    interp = cv2.INTER_LINEAR


#############################################################################
    # ---------- Optional: y-mm + angle-zero calibration ----------
    # y_mm_calib: Optional[YMmCalibrationPerRod] = None
    angle_zero_calib: Optional[AngleZeroPerRod] = None

    rod_calib_id: Optional[str] = None
    world_scaling_id: Optional[str] = None

    try:
        pointer = read_active_calibration_pointer()
        # if pointer is None:
        #     raise RuntimeError("No active calibration pointer found")

        world_scaling_id = getattr(pointer, "world_scaling_id", None)
        rod_calib_id = getattr(pointer, "rod_calib_id", None)

        # if not world_scaling_id:
        #     raise KeyError("Active calibration pointer has no world_scaling_id")
        # if not rod_calib_id:
        #     raise KeyError("Active calibration pointer has no rod_calib_id")

        # war schon in run_cv_legacy() vorhanden...
        angle_zero_calib = _build_angle_zero_calibration_from_active_rod_calibration(
            artifacts_root=artifacts_root,
            rod_calib_id=str(rod_calib_id),
        )
        print(f"angle_zero_calib: {angle_zero_calib}")
    except Exception as e:
        print(f"[RUN_CV] calibration fallback: disabling y_mm/zero-angle because: {e}")
        y_mm_calib = None
        angle_zero_calib = None




#############################################################################
    # ---------- Einzelbild laden ----------
    img_raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)

    img_gray = np.ascontiguousarray(img_raw)

    # ---------- Einmalig wie im normalen posthoc-CV ----------
    frame_cal = cv2.remap(img_gray, combined_map, None, interp)
    frame_gray = frame_cal.astype(np.float32)

    per_frame: list[RodFrameQc] = []  # hat nur fix die types vorgegeben

    # log_dir wird erstellt pro rod
    # erstellt dict mit PerRodPerFrame_Recorder (pro rod)
    recs = _open_per_rod_recorders(output_dir / "rod_cv_logs", n_rods, image_path.stem)  # recordings


###########################################
    try:
        for r in range(n_rods):  # alle rods durchiterieren
            angle_zero_deg = float(
                angle_zero_calib.get(int(r)).angle_zero_deg) if angle_zero_calib is not None else float("nan")

            print(f"angle_zero_deg: {angle_zero_deg}")

            outputs, row = estimate_and_log(  # Funktionsaufruf: hier wird die gesamte cv durchgeführt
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
                # y_trans_hint=0.0,  # WICHTIG
                # y_mm_calib=None,  # WICHTIG
                angle_zero_calib=angle_zero_calib,
            )

            pos_int_px, angle_combined, phase_corrected, y_trans_px = outputs
            # pos_int_px, angle_combined, angle_gray_corr, angle_gray_cut_corr, phase_corrected, y_trans_px = outputs
            # y_trans_px = float(outputs["pos_int_px"] + params.o_c)

#------------------ DIE CSV ist am Ende "post_cv_results.csv"  !!            # Hier wird dann die CSV gefüllt
            # mein CSV-builder
            per_frame.append(
                RodFrameQc(
                    rod_index=int(r),
                    frame_index=int(frame_index),
                    y_trans_px=float(y_trans_px),
                    gray_code=float(row["gray_code"]),
                    angle_gray=float(row["angle_gray"]),
                    gray_code_cut=float(row["gray_code_cut"]),
                    angle_gray_cut=float(row["angle_gray_cut"]),
                    phase_scaled=float(row["phase_scaled"]),
                    phase_corrected=float(phase_corrected),
                    angle_combined=float(angle_combined),
                    angle_comb_unwrapped= float(row["angle_comb_unwrapped"]),
                    angle_zero_calib=float(angle_zero_deg),  # weiß ich noch nicht so richtig wie ich das aufrufe
                    angle_comb_calib= float(row["angle_comb_calib"]),
                    angle_comb_calib_unwrapped= float(row["angle_comb_calib_unwrapped"]),
                )
            )
    finally:
        for rec in recs.values():
            rec.close()

    # das brauch ich doch gar nicht?!?
    # per_rod_summary = _summarize_per_rod(per_frame, n_rods)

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
        # per_rod_summary=per_rod_summary,
        notes=notes,
    )

    if config.write_json:
        (output_dir / f"{config.out_basename}.json").write_text(
            json.dumps(result.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    if config.write_csv:
        _write_qc_csv(output_dir / f"{config.out_basename}.csv", per_frame)
    #
    # save_rotation_marker_visualization_manual(
    #     img_gray=frame_gray,
    #     output_dir=output_dir,
    #     image_stem=image_path.stem,
    #     rod_index=1,
    #     x_line=int(x_lines[1]),
    #     y_trans=364.7517322329718,  # hier deinen gewünschten Wert händisch einsetzen
    #     o_m_list_mid=np.asarray(params.o_m_list_mid, dtype=np.float32),
    #     n_ph=int(params.n_ph),
    #     s_m=float(params.s_m),
    #     d_y_phase=int(params.d_y_phase),
    #     d_x_phase=int(params.d_x_phase),
    #     deltas=[0],
    # )

    return result


if __name__ == "__main__":
    INPUT_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-18_calib_rods\rod_calib\rod_max.png")
    OUTPUT_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-18_calib_rods\rod_calib\rod_max")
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
    # print(f"Rods       : {len(result.per_rod_summary)}")
    print(f"Rods       : {len({row.rod_index for row in result.per_frame})}")
    for row in result.per_frame:
        print(
            f"rod={row.rod_index} | y_px={row.y_trans_px:.3f} | "
            f"angle={row.angle_combined:.3f} deg | "
            f"calib_angle={row.angle_comb_calib:.3f}"
        )


