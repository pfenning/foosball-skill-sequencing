




# def main():

"""

    !!!!
        So schreiben, dass das PRO RUN durchgeführt wird --> das kann dann in batch-process für alle Ordner aufgerufen werden
    !!!!

    Alles schon in richtige Ordnerstruktur!!

    0. raw-chunks pre-processen -> aufsplitten und in buffer füllen?
    1. images als raw-numpy-arrays EINZELN übergeben in die folgenden Funktionen --> Iteration über frames
    2. video erstellen? (Menschen-lesbar)
        kann man flexible fps annehmen? kann aus frames.csv ausgelesen werden
    4. skills untrimmed:
        4.1. legacy-cv durchführen für transl + rot
        4.2. ball-detection mit YOLO
        4.3. FILTER anwenden
        4.4. metadaten FÜR ALLES korrekt ablegen
        4.5. state-space-vector daraus ableiten!
            # ACHTUNG: ball+rod-Detection noch OHNE Filter, aber state-space dann GEFILTERT! (sonst überbestimmt)
    5. calibration-basis korrekt ablegen (richtige Ordnerstruktur)

    :return:
    """


    # return 0

"""
#---------------------------------------------------------------------------------------------------------------------------------
run_acquisition.py nutzen mit --process-existing, aber Balldetektion hinzufügen! Und OHNE PLOTS
- run_cv_legacy -> run_cv_legacy
- ball_detection (einbauen)
ABER halt nur spezifische Werte davon auch in csv speichern!!
Final muss dann auch noch der Speicherort der erstellten CSV angepasst werden.!

- run_id  --> in Titel von state_space_vector

# task-space, joint-space?
<run-id>_state_space_EXTENDED_UNFILTERED #------------------
    ball_detection.csv:
        - frame_idx
        - chunk_id
        - index_in_chunk,
        - delta_cam_ns
        - ball_x_c
        - ball_y_c	
        - ball_x_mm	 <-- mit world-scaling extra bestimmen (nutze das "scaling_script_px_mm.py")
        - ball_y_mm <-- mit world-scaling extra bestimmen (nutze das "scaling_script_px_mm.py")
    /rod_cv_logs/:
        - "bar_3_b_cv_log.csv" :
            - y_trans_px	
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - "bar_5_b_cv_log.csv" : 
            - y_trans_px	
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - "bar_2_b_cv_log.csv" :
            - y_trans_px	
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - "bar_1_b_cv_log.csv" :
            - y_trans_px	
            - y_trans_mm
            - angle_combined_unwrapped_deg
    
Aus YOLO und auch aus legacy-cv entstehen sooo viele Nebenprodukte, die ich gar nicht brauche für mein Problem. 

#---------------------------------------------------------------------------------------------------------------------------------
Was man nur für den Filter braucht: (UNFILTERED) --> keine eigene Datei erstellen.
    - frames.csv:
        - frame_idx
        - delta_cam_ns * 10^(-9)        (dT in sec)
    Run-CV-legacy:
        - bar_3
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_5
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_2
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
        - bar_1	
            - x_line_mm
            - y_trans_mm
            - angle_combined_unwrapped_deg
    Run-YOLO-detection:
        - ball (lediglich best-ball aus yolo-detection)	
            - ball_x_mm
            - ball_y_mm

#---------------------------------------------------------------------------------------------------------------------------------
Hier dann beide Filter drauf anwende, Metadaten müssen dazugelegt werden!!


#---------------------------------------------------------------------------------------------------------------------------------
    (muss schon gefiltert sein)
    (Ableitungen mit dem delta_cam_ns Vektor)
Finaler State-space vector:     (erstmal ohne Relativität zum Ball)
<run-id>_<filter-id>state_space_FILTERED
    s_t = [Q  X]
        Q = [q_i  q_i_dot]  (x_i = const)
            ..mit q_i = [y_i  theta__i]
        X = [x_ball  x_ball_dot  y_ball  y_ball_dot]

    Also final:
        
"""





import csv
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import sys
import numpy as np


def _prepare_imports(repo_root: Path) -> None:
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


def _default_repo_root_from_file() -> Path:
    # Erwartetes Layout:
    # <repo>/scripts/posthoc_processing/create_extended_unfiltered_state_space.py
    return Path(__file__).resolve().parents[2]


_REQUIRED_ROD_NAMES: tuple[str, ...] = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)


def _read_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    last_err: Exception | None = None
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            with csv_path.open("r", newline="", encoding=enc) as f:
                reader = csv.DictReader(f)
                rows = []
                for row in reader:
                    cleaned = {}
                    for k, v in row.items():
                        key = k.strip().lstrip("\ufeff") if k is not None else ""
                        cleaned[key] = v.strip() if isinstance(v, str) else v
                    rows.append(cleaned)
            return rows
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not parse CSV: {csv_path}\nLast error: {last_err}")


def _to_float_or_nan(v: Any) -> float:
    if v is None:
        return float("nan")
    if isinstance(v, (float, int)):
        return float(v)
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return float("nan")
    return float(s)


def _to_int(v: Any) -> int:
    if isinstance(v, int):
        return v
    return int(float(str(v).strip()))


# def _infer_layout(repo_root: Path, run_dir: Path):
#     _prepare_imports(repo_root)
#     from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir
#     return infer_layout_from_run_dir(run_dir)

def _resolve_run_output_dir(run_dir: Path, output_dir: Path | None = None) -> Path:
    if output_dir is not None:
        return Path(output_dir).resolve()
    return Path(run_dir).resolve()

def _load_ball_detection(ball_csv: Path) -> list[dict[str, Any]]:
    rows = _read_csv_rows(ball_csv)
    out: list[dict[str, Any]] = []
    for row in rows:
        frame_idx = _to_int(row["frame_idx"])
        ball_x_c = _to_float_or_nan(row.get("ball_x_c"))
        ball_y_c = _to_float_or_nan(row.get("ball_y_c"))
        out.append(
            {
                "frame_idx": frame_idx,
                "chunk_id": _to_int(row["chunk_id"]),
                "index_in_chunk": _to_int(row["index_in_chunk"]),
                "delta_cam_ns": row.get("delta_cam_ns", ""),
                "ball_x_c": ball_x_c,
                "ball_y_c": ball_y_c,
            }
        )
    out.sort(key=lambda x: x["frame_idx"])
    return out

#
# def _load_rod_log(rod_csv: Path) -> dict[int, dict[str, Any]]:
#     rows = _read_csv_rows(rod_csv)
#     by_frame: dict[int, dict[str, Any]] = {}
#
#     for row in rows:
#         # Unterstütze beide möglichen Header-Varianten.
#         frame_key = "frame_idx" if "frame_idx" in row else "frame_index_global"
#         if frame_key not in row:
#             raise KeyError(f"No frame index column found in {rod_csv}. Columns: {list(row.keys())}")
#
#         y_px_key = "y_trans_px"
#         y_mm_key = "y_trans_mm"
#
#         # Wrapped angle
#         angle_deg_key = None
#         for cand in ("angle_comb_calib",):
#         # for cand in ("angle_combined_deg",):
#             if cand in row:
#                 angle_deg_key = cand
#                 break
#
#         # Unwrapped angle
#         angle_unwrapped_key = None
#         for cand in ("angle_comb_calib_unwrapped"):
#         # for cand in ("angle_combined_unwrapped_deg", "angle_combined_deg_unwrapped"):
#             if cand in row:
#                 angle_unwrapped_key = cand
#                 break
#
#         # Es muss mindestens eine Winkelspalte vorhanden sein
#         if angle_deg_key is None and angle_unwrapped_key is None:
#             raise KeyError(
#                 f"No combined angle column found in {rod_csv}. "
#                 f"Expected one of "
#                 f"('angle_combined_deg', 'angle_combined_unwrapped_deg', 'angle_combined_deg_unwrapped'), "
#                 f"got columns: {list(row.keys())}"
#             )
#
#         frame_idx = _to_int(row[frame_key])
#
#         angle_deg = _to_float_or_nan(row.get(angle_deg_key)) if angle_deg_key is not None else float("nan")
#         angle_unwrapped = (
#             _to_float_or_nan(row.get(angle_unwrapped_key)) if angle_unwrapped_key is not None else float("nan")
#         )
#
#         by_frame[frame_idx] = {
#             "y_trans_px": _to_float_or_nan(row.get(y_px_key)),
#             "y_trans_mm": _to_float_or_nan(row.get(y_mm_key)),
#             "angle_combined_deg": angle_deg,
#             "angle_combined_unwrapped_deg": angle_unwrapped,
#         }
#
#     return by_frame

def _load_rod_log(
    rod_csv: Path,
    *,
    repo_root: Path,
    rod_identifier: str | int,
    scaling: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    _prepare_imports(repo_root)

    from foosball_skill_sequencing.calibration.scaling_script_px_mm import (
        calc_rod_y_world_pos,
        get_world_cs_scaling_factors,
    )

    rows = _read_csv_rows(rod_csv)
    by_frame: dict[int, dict[str, Any]] = {}

    if scaling is None:
        scaling = get_world_cs_scaling_factors()

    for row in rows:
        # Frame-Index: unterstütze alte und neue Varianten
        frame_key = None
        for cand in ("frame_idx", "frame_index_global"):
            if cand in row:
                frame_key = cand
                break
        if frame_key is None:
            raise KeyError(
                f"No frame index column found in {rod_csv}. Columns: {list(row.keys())}"
            )

        # Translation in px
        y_px_key = None
        for cand in ("y_trans_px", "y_px", "rod_y_px"):
            if cand in row:
                y_px_key = cand
                break

        # Translation in mm: falls nicht vorhanden, später aus px berechnen
        y_mm_key = None
        for cand in ("y_trans_mm", "y_mm", "rod_y_mm"):
            if cand in row:
                y_mm_key = cand
                break

        # Wrapped angle: neue und alte Varianten
        angle_deg_key = None
        for cand in (
            "angle_comb_calib",
            "angle_combined_deg",
            "angle_combined",
            "angle_gray_cut",
            "angle_gray",
        ):
            if cand in row:
                angle_deg_key = cand
                break

        # Unwrapped angle: neue und alte Varianten
        angle_unwrapped_key = None
        for cand in (
            "angle_comb_calib_unwrapped",
            "angle_comb_unwrapped",
            "angle_combined_unwrapped_deg",
            "angle_combined_deg_unwrapped",
        ):
            if cand in row:
                angle_unwrapped_key = cand
                break

        if angle_deg_key is None and angle_unwrapped_key is None:
            raise KeyError(
                f"No combined angle column found in {rod_csv}. "
                f"Expected one of "
                f"('angle_comb_calib', 'angle_comb_calib_unwrapped', "
                f"'angle_comb_unwrapped', 'angle_combined_deg', "
                f"'angle_combined_unwrapped_deg', 'angle_combined_deg_unwrapped'), "
                f"got columns: {list(row.keys())}"
            )

        frame_idx = _to_int(row[frame_key])

        y_trans_px = (
            _to_float_or_nan(row.get(y_px_key))
            if y_px_key is not None
            else float("nan")
        )

        # MM direkt aus CSV, sonst aus World-Scaling berechnen
        if y_mm_key is not None:
            y_trans_mm = _to_float_or_nan(row.get(y_mm_key))
        else:
            if np.isnan(y_trans_px):
                y_trans_mm = float("nan")
            else:
                y_trans_mm = float(
                    np.asarray(
                        calc_rod_y_world_pos(
                            y_trans_px,
                            rod_identifier=rod_identifier,
                            scaling=scaling,
                        )
                    )
                )

        angle_deg = (
            _to_float_or_nan(row.get(angle_deg_key))
            if angle_deg_key is not None
            else float("nan")
        )
        angle_unwrapped = (
            _to_float_or_nan(row.get(angle_unwrapped_key))
            if angle_unwrapped_key is not None
            else float("nan")
        )

        by_frame[frame_idx] = {
            "y_trans_px": y_trans_px,
            "y_trans_mm": y_trans_mm,
            "angle_combined_deg": angle_deg,
            "angle_combined_unwrapped_deg": angle_unwrapped,
        }

    return by_frame



def _convert_ball_px_to_mm(
    *,
    repo_root: Path,
    ball_rows: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    _prepare_imports(repo_root)
    from foosball_skill_sequencing.calibration.scaling_script_px_mm import calc_x_y_world_pos

    out: list[dict[str, Any]] = []
    for row in ball_rows:
        x_px = row["ball_x_c"]
        y_px = row["ball_y_c"]

        if np.isfinite(x_px) and np.isfinite(y_px):
            x_mm, y_mm = calc_x_y_world_pos(x_px, y_px)
            x_mm_f = float(np.asarray(x_mm))
            y_mm_f = float(np.asarray(y_mm))
        else:
            x_mm_f = float("nan")
            y_mm_f = float("nan")

        merged = dict(row)
        merged["ball_x_mm"] = x_mm_f
        merged["ball_y_mm"] = y_mm_f
        out.append(merged)
    return out


def create_extended_unfiltered_state_space_for_run(
    *,
    repo_root: Path,
    run_dir: Path,
    ball_csv_name: str = "ball_detection.csv",
    output_dir: Optional[Path] = None,
) -> Path:
    """
    Erzeugt pro Run eine CSV:
        <run-id>_state_space_EXTENDED_UNFILTERED.csv

    Ausgabeort standardmäßig:
        direkt im übergebenen run_dir bzw. im expliziten output_dir
    """
    repo_root = Path(repo_root).expanduser().resolve()
    run_dir = Path(run_dir).expanduser().resolve()

    base_dir = _resolve_run_output_dir(run_dir=run_dir, output_dir=output_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    run_id = run_dir.name
    required_rod_files = [f"{run_id}_{rod_name}_cv_log.csv" for rod_name in _REQUIRED_ROD_NAMES]

    ball_csv = base_dir / f"{run_dir.name}_{ball_csv_name}"
    rod_logs_dir = base_dir / "rod_cv_logs"
    out_csv = base_dir / f"{run_dir.name}_state_space_EXTENDED_UNFILTERED.csv"

    if not ball_csv.exists():
        alt_ball_csv = run_dir / ball_csv_name
        if alt_ball_csv.exists():
            ball_csv = alt_ball_csv
        else:
            raise FileNotFoundError(
                f"ball detection CSV not found.\n"
                f"Checked: {base_dir / ball_csv_name}\n"
                f"and:     {run_dir / ball_csv_name}"
            )

    if not rod_logs_dir.exists():
        raise FileNotFoundError(f"rod_cv_logs directory not found: {rod_logs_dir}")

    ball_rows = _load_ball_detection(ball_csv)
    ball_rows = _convert_ball_px_to_mm(repo_root=repo_root, ball_rows=ball_rows)

    rod_logs: dict[str, dict[int, dict[str, Any]]] = {}
    # for filename in required_rod_files:
    #     rod_logs[filename] = _load_rod_log(rod_logs_dir / filename)
    _prepare_imports(repo_root)
    from foosball_skill_sequencing.calibration.scaling_script_px_mm import (
        get_world_cs_scaling_factors,
    )

    scaling = get_world_cs_scaling_factors()

    rod_logs: dict[str, dict[int, dict[str, Any]]] = {}
    for filename in required_rod_files:
        rod_name = filename.replace(f"{run_id}_", "").replace("_cv_log.csv", "")
        rod_logs[filename] = _load_rod_log(
            rod_logs_dir / filename,
            repo_root=repo_root,
            rod_identifier=rod_name,
            scaling=scaling,
        )


    out_rows: list[dict[str, Any]] = []
    for brow in ball_rows:
        frame_idx = brow["frame_idx"]
        row: dict[str, Any] = {
            "frame_idx": frame_idx,
            "chunk_id": brow["chunk_id"],
            "index_in_chunk": brow["index_in_chunk"],
            "delta_cam_ns": brow["delta_cam_ns"],
            "ball_x_c": brow["ball_x_c"],
            "ball_y_c": brow["ball_y_c"],
            "ball_x_mm": brow["ball_x_mm"],
            "ball_y_mm": brow["ball_y_mm"],
        }

        for filename in required_rod_files:
            rod_name = filename.replace(f"{run_id}_", "").replace("_cv_log.csv", "")
            rod_frame = rod_logs[filename].get(frame_idx)

            if rod_frame is None:
                row[f"{rod_name}_y_trans_px"] = float("nan")
                row[f"{rod_name}_y_trans_mm"] = float("nan")
                row[f"{rod_name}_angle_combined_deg"] = float("nan")
                row[f"{rod_name}_angle_combined_unwrapped_deg"] = float("nan")
            else:
                row[f"{rod_name}_y_trans_px"] = rod_frame["y_trans_px"]
                row[f"{rod_name}_y_trans_mm"] = rod_frame["y_trans_mm"]
                row[f"{rod_name}_angle_combined_deg"] = rod_frame["angle_combined_deg"]
                row[f"{rod_name}_angle_combined_unwrapped_deg"] = rod_frame["angle_combined_unwrapped_deg"]

        out_rows.append(row)

    fieldnames = list(out_rows[0].keys()) if out_rows else [
        "frame_idx",
        "chunk_id",
        "index_in_chunk",
        "delta_cam_ns",
        "ball_x_c",
        "ball_y_c",
        "ball_x_mm",
        "ball_y_mm",
        "bar_3_b_y_trans_px",
        "bar_3_b_y_trans_mm",
        "bar_3_b_angle_combined_deg",
        "bar_3_b_angle_combined_unwrapped_deg",
        "bar_5_b_y_trans_px",
        "bar_5_b_y_trans_mm",
        "bar_5_b_angle_combined_deg",
        "bar_5_b_angle_combined_unwrapped_deg",
        "bar_2_b_y_trans_px",
        "bar_2_b_y_trans_mm",
        "bar_2_b_angle_combined_deg",
        "bar_2_b_angle_combined_unwrapped_deg",
        "bar_1_b_y_trans_px",
        "bar_1_b_y_trans_mm",
        "bar_1_b_angle_combined_deg",
        "bar_1_b_angle_combined_unwrapped_deg",
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)

    return out_csv


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Erzeugt pro Run die CSV <run-id>_state_space_EXTENDED_UNFILTERED.csv"
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_default_repo_root_from_file(),
    )
    parser.add_argument(
        "--ball-csv-name",
        type=str,
        default="ball_detection.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional expliziter Zielordner. Standard: derived/<...>/<run-id>/",
    )
    args = parser.parse_args()

    out_csv = create_extended_unfiltered_state_space_for_run(
        repo_root=args.repo_root,
        run_dir=args.run_dir,
        ball_csv_name=args.ball_csv_name,
        output_dir=args.output_dir,
    )
    print(out_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
