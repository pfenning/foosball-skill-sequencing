from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2  # type: ignore
import numpy as np

from pathlib import Path


# -----------------------------------------------------------------------------
# Path bootstrap
# -----------------------------------------------------------------------------
# Erwartung: Dieses Skript liegt typischerweise unter <repo>/scripts/batch_processes/.
# Für die ausgelieferte Artifact-Version wird REPO_ROOT zusätzlich per CLI gesetzt,
# damit das Skript auch außerhalb des Repos ausgeführt werden kann.


def _default_repo_root_from_file() -> Path:
    return Path(__file__).resolve().parents[3]

def _prepare_batch_imports(repo_root: Path) -> None:
    repo_root = repo_root.resolve()
    src_root = repo_root / "src"

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))

# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def find_run_dirs(root: Path) -> list[Path]:
    """
    Erwartete Eingabestruktur:

        <root>/
            skill_001/
                <run_id>/
            skill_002/
                <run_id>/
            ...

    Alle direkten Unterordner der skill_* Ordner werden als Runs interpretiert.
    """
    run_dirs: list[Path] = []

    if not root.exists():
        raise FileNotFoundError(f"Root path does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root}")

    for skill_dir in sorted(root.glob("skill_*")):
        if not skill_dir.is_dir():
            continue
        skill_run_dirs = sorted(p for p in skill_dir.iterdir() if p.is_dir())
        run_dirs.extend(skill_run_dirs)

    return run_dirs


def _copytree_contents(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        dst = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)


def _load_frames_rows(frames_csv: Path) -> list[dict[str, str]]:
    if not frames_csv.exists():
        raise FileNotFoundError(f"frames.csv not found: {frames_csv}")

    last_err = None

    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            with frames_csv.open("r", newline="", encoding=enc) as f:
                sample = f.read(4096)
                f.seek(0)

                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;")
                except csv.Error:
                    dialect = csv.excel

                reader = csv.DictReader(f, dialect=dialect)
                rows = []
                for row in reader:
                    cleaned = {}
                    for k, v in row.items():
                        key = k.strip().lstrip("\ufeff") if k is not None else ""
                        cleaned[key] = v
                    rows.append(cleaned)

            if not rows:
                raise ValueError(f"frames.csv is empty: {frames_csv}")

            if "frame_idx" not in rows[0]:
                raise KeyError(
                    f"'frame_idx' not found in frames.csv header. "
                    f"Detected columns: {list(rows[0].keys())}"
                )

            rows.sort(key=lambda r: int(r["frame_idx"]))
            return rows

        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Could not parse frames.csv: {frames_csv}\nLast error: {last_err}")


def iter_frames_from_frames_csv(
    run_dir: Path,
    *,
    frames_csv_name: str = "frames.csv",
    raw_chunks_dirname: str = "raw_chunks",
    mmap: bool = True,
) -> Iterator[Tuple[Dict[str, Any], np.ndarray]]:
    """
    Iteriert Frames streng nach frames.csv.
    Dadurch bleiben frame_idx/chunk_id/index_in_chunk/timestamps exakt synchron.
    """
    run_dir = Path(run_dir)
    frames_csv = run_dir / frames_csv_name
    raw_chunks_dir = run_dir / raw_chunks_dirname

    if not raw_chunks_dir.exists():
        raise FileNotFoundError(f"raw_chunks not found: {raw_chunks_dir}")

    rows = _load_frames_rows(frames_csv)
    chunk_cache: Dict[int, np.ndarray] = {}

    for row in rows:
        frame_idx = int(row["frame_idx"])
        chunk_id = int(row["chunk_id"])
        index_in_chunk = int(row["index_in_chunk"])

        if chunk_id not in chunk_cache:
            chunk_path = raw_chunks_dir / f"chunk_{chunk_id:04d}.npy"
            if not chunk_path.exists():
                raise FileNotFoundError(f"Chunk file missing: {chunk_path}")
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


# -----------------------------------------------------------------------------
# YOLO ball detection helpers
# -----------------------------------------------------------------------------


def _prepare_imports(repo_root: Path) -> None:
    src_root = repo_root / "src"
    if str(src_root) not in sys.path:
        sys.path.insert(0, str(src_root))
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))


class _BallDetector:
    """
    Schlanker Offline-Wrapper um das bestehende YOLO-Modell.

    Wichtige Anpassung gegenüber dem vorhandenen YoloBallDetector:
    save_results wird erzwungen deaktiviert, damit im Batch keine Bilder/Resultate
    im RAM akkumuliert werden.
    """

    def __init__(self, *, repo_root: Path, device: str) -> None:
        _prepare_imports(repo_root)

        from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector_maker import (
            ObjectDetector,
        )
        from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.yolo_ball_detection.ball_detection import (
            load_yolo_config,
        )

        cfg_path = repo_root / "configs" / "computer_vision" / "yolo_cfg.yaml"
        cfg = load_yolo_config(cfg_path)
        cfg["save_results"] = False
        self._detector = ObjectDetector(None, cfg, device)

    def detect(self, frame_gray_u8: np.ndarray) -> dict[str, Any]:
        frame_gray_u8 = np.ascontiguousarray(frame_gray_u8)
        observation = self._detector.get_observation(frame_gray_u8)
        results = observation["detection_result"]
        if not results:
            return {
                "n_ball": 0,
                "n_marker": 0,
                "ball_detected": 0,
                "ball_x_c": "",
                "ball_y_c": "",
                "ball_w": "",
                "ball_h": "",
                "ball_conf": "",
            }

        r0 = results[0]
        boxes = r0.boxes.xywh.cpu().numpy() if hasattr(r0.boxes, "xywh") else np.zeros((0, 4), dtype=np.float32)
        cls = r0.boxes.cls.cpu().numpy().astype(int) if hasattr(r0.boxes, "cls") else np.zeros((0,), dtype=np.int32)
        conf = r0.boxes.conf.cpu().numpy() if hasattr(r0.boxes, "conf") else np.zeros((0,), dtype=np.float32)

        ball_idx = np.where(cls == 1)[0]
        marker_idx = np.where(cls == 0)[0]

        out = {
            "n_ball": int(len(ball_idx)),
            "n_marker": int(len(marker_idx)),
            "ball_detected": 0,
            "ball_x_c": "",
            "ball_y_c": "",
            "ball_w": "",
            "ball_h": "",
            "ball_conf": "",
        }

        if len(ball_idx) > 0:
            best_ball_idx = int(ball_idx[np.argmax(conf[ball_idx])])
            x_c, y_c, w, h = [float(v) for v in boxes[best_ball_idx].tolist()]
            out.update(
                {
                    "ball_detected": 1,
                    "ball_x_c": x_c,
                    "ball_y_c": y_c,
                    "ball_w": w,
                    "ball_h": h,
                    "ball_conf": float(conf[best_ball_idx]),
                }
            )

        return out


def run_ball_detection_for_run(
    *,
    repo_root: Path,
    run_dir: Path,
    output_csv: Path,
    device: str,
    artifacts_root: Optional[Path] = None,
) -> Path:
    """
    Führt die Balldetektion auf allen Frames eines Runs aus und schreibt eine separate CSV.
    """
    _prepare_imports(repo_root)

    from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
        load_calibration_arrays,
        read_active_calibration_id,
    )

    artifacts_root = (repo_root / "artifacts") if artifacts_root is None else Path(artifacts_root)
    artifacts_root = artifacts_root.resolve()

    calib_id = read_active_calibration_id(artifacts_root, Path("registry/active_calibration_pointer.json"))
    arrays = load_calibration_arrays(artifacts_root, calib_id)
    if "combined_map" not in arrays:
        raise KeyError("Calibration arrays missing 'combined_map'.")

    combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
    detector = _BallDetector(repo_root=repo_root, device=device)

    rows: list[dict[str, Any]] = []

    print(f"  -> starte Ball-Detektion für: {run_dir}", flush=True)

    for meta, frame_raw in iter_frames_from_frames_csv(run_dir):
        frame_raw = np.ascontiguousarray(frame_raw)
        frame_cal = cv2.remap(frame_raw, combined_map, None, cv2.INTER_LINEAR)
        frame_u8 = np.clip(frame_cal, 0, 255).astype(np.uint8)

        det = detector.detect(frame_u8)

        row: dict[str, Any] = {
            "frame_idx": int(meta["frame_idx"]),
            "chunk_id": int(meta["chunk_id"]),
            "index_in_chunk": int(meta["index_in_chunk"]),
            "ts_cam_ns": meta.get("ts_cam_ns", ""),
            "ts_host_receive_s": meta.get("ts_host_receive_s", ""),
            "delta_cam_ns": meta.get("delta_cam_ns", ""),
            "delta_host_s": meta.get("delta_host_s", ""),
            "host_proc_s": meta.get("host_proc_s", ""),
            "calib_id": str(calib_id),
        }
        row.update(det)
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "frame_idx", "chunk_id", "index_in_chunk", "ts_cam_ns", "ts_host_receive_s",
        "delta_cam_ns", "delta_host_s", "host_proc_s", "calib_id",
        "n_ball", "n_marker", "ball_detected", "ball_x_c", "ball_y_c", "ball_w", "ball_h", "ball_conf",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  -> Ball-Detektion abgeschlossen: {output_csv}", flush=True)
    return output_csv


# -----------------------------------------------------------------------------
# Legacy results location / copy
# -----------------------------------------------------------------------------


def _infer_default_legacy_output_dir(repo_root: Path, run_dir: Path) -> Optional[Path]:
    """
    Versucht, den bereits existierenden derived-Output des Legacy-CV-Laufs zu finden.
    """
    try:
        _prepare_imports(repo_root)
        from foosball_skill_sequencing.common.data_layout import infer_layout_from_run_dir

        layout = infer_layout_from_run_dir(run_dir)
        return layout.derived.run_dir
    except Exception:
        return None


def _resolve_legacy_output_dir(
    *,
    repo_root: Path,
    run_dir: Path,
    input_root: Path,
    legacy_source_root: Optional[Path],
) -> Optional[Path]:
    rel = run_dir.relative_to(input_root)

    if legacy_source_root is not None:
        return legacy_source_root / rel

    return _infer_default_legacy_output_dir(repo_root, run_dir)


# -----------------------------------------------------------------------------
# Main batch processing
# -----------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Batch: bestehendes Legacy-CV weiterverwenden, zusätzlich separate YOLO-Ball-CSV pro Run schreiben "
            "und Ergebnisse in frei wählbaren Zielordner spiegeln."
        )
    )
    parser.add_argument(
        "root",
        type=Path,
        # required=True,
        help=r'Pfad zur Session, z.B. "D:\data-backup\raw\session_2026-02-12"',
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help=r'Zielordner für die exportierten Ergebnisse, z.B. "D:\tests\cv_results"',
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_default_repo_root_from_file(),
        help="Root des Repositories foosball-skill-sequencing.",
    )
    parser.add_argument(
        "--run-script",
        type=Path,
        default=Path("scripts/acquisition_run/run_acquisition.py"),
        help="Pfad zu run_acquisition.py relativ zum Repo oder absolut.",
    )
    parser.add_argument(
        "--legacy-source-root",
        type=Path,
        default=None,
        help=(
            "Optional: expliziter Ordner, in dem der bestehende Legacy-CV seine derived-Ergebnisse ablegt. "
            "Wenn gesetzt, wird pro Run <legacy-source-root>/<skill>/<run> nach output-root kopiert."
        ),
    )
    parser.add_argument(
        "--ball-csv-name",
        type=str,
        default="ball_detection.csv",
        help="Dateiname der separaten Ball-CSV im Zielordner.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="YOLO-Device, z.B. cuda:0 oder cpu.",
    )
    parser.add_argument(
        "--skip-legacy",
        action="store_true",
        help="Legacy-CV nicht erneut ausführen; nur Ball-CSV ergänzen und ggf. vorhandene Legacy-Ergebnisse kopieren.",
    )
    parser.add_argument(
        "--no-legacy-plots",
        action="store_true",
        help="Beim Legacy-Aufruf zusätzlich --no-plot setzen.",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Bei erstem Fehler abbrechen.",
    )
    args = parser.parse_args()

    input_root = args.root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    repo_root = args.repo_root.expanduser().resolve()

    _prepare_batch_imports(repo_root)

    from scripts.posthoc_processing.subcat_batch_processes.state_space_creation import (
        create_extended_unfiltered_state_space_for_run,
    )

    run_script = args.run_script
    if not run_script.is_absolute():
        run_script = (repo_root / run_script).resolve()

    legacy_source_root = args.legacy_source_root.expanduser().resolve() if args.legacy_source_root is not None else None

    if not repo_root.exists():
        print(f"ERROR: repo_root not found: {repo_root}", file=sys.stderr, flush=True)
        return 1
    if not run_script.exists():
        print(f"ERROR: run script not found: {run_script}", file=sys.stderr, flush=True)
        return 1

    try:
        run_dirs = find_run_dirs(input_root)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        return 1

    if not run_dirs:
        print(f"No run directories found under: {input_root}", flush=True)
        return 0

    print(f"Found {len(run_dirs)} run directories under: {input_root}\n", flush=True)

    failed_runs: list[Path] = []

    for idx, run_dir in enumerate(run_dirs, start=1):
        rel = run_dir.relative_to(input_root)
        target_run_dir = output_root / rel

        print("\n" + "=" * 100, flush=True)
        print(f"[RUN {idx}/{len(run_dirs)}] {rel}", flush=True)
        print(f"Input : {run_dir}", flush=True)
        print(f"Output: {target_run_dir}", flush=True)
        print("=" * 100, flush=True)

        try:
            # 1) Legacy-CV direkt in target_run_dir schreiben
            if not args.skip_legacy:
                print("  -> starte Legacy-CV", flush=True)
                cmd = [
                    sys.executable,
                    str(run_script),
                    "--process-existing",
                    str(run_dir),
                    "--output-dir",
                    str(target_run_dir),
                ]
                if args.no_legacy_plots:
                    cmd.append("--no-plot")

                result = subprocess.run(cmd, cwd=str(repo_root))
                if result.returncode != 0:
                    raise RuntimeError(f"Legacy processing failed with return code {result.returncode}")
                print("  -> Legacy-CV abgeschlossen", flush=True)
            else:
                print("  -> Legacy-CV übersprungen (--skip-legacy)", flush=True)

            # 2) Separate Ball-CSV zusätzlich in denselben Zielordner schreiben
            ball_csv_path = target_run_dir / f"{run_dir.name}_{args.ball_csv_name}"
            run_ball_detection_for_run(
                repo_root=repo_root,
                run_dir=run_dir,
                output_csv=ball_csv_path,
                device=str(args.device),
            )

            # 3) EXTENDED state-space erzeugen
            extended_csv = create_extended_unfiltered_state_space_for_run(
                repo_root=repo_root,
                run_dir=run_dir,
                ball_csv_name=args.ball_csv_name,
                output_dir=target_run_dir,
            )
            print(f"  -> EXTENDED state-space CSV erstellt: {extended_csv}", flush=True)

            print(f"[DONE {idx}/{len(run_dirs)}] {rel}", flush=True)

        except Exception as e:
            failed_runs.append(run_dir)
            print(f"\n[FAIL {idx}/{len(run_dirs)}] {rel}", file=sys.stderr, flush=True)
            print(f"ERROR while processing {run_dir}: {e}\n", file=sys.stderr, flush=True)
            if args.stop_on_error:
                break

    print("\n" + "=" * 100, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 100, flush=True)
    print(f"Total runs found:   {len(run_dirs)}", flush=True)
    print(f"Failed runs:        {len(failed_runs)}", flush=True)
    print(f"Succeeded runs:     {len(run_dirs) - len(failed_runs)}", flush=True)

    if failed_runs:
        print("\nFailed:", flush=True)
        for p in failed_runs:
            print(f"  - {p}", flush=True)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
 VERSION NUR MIT CV_legacy
"""
# import argparse
# import subprocess
# import sys
# from pathlib import Path
#
#
# def find_run_dirs(root: Path) -> list[Path]:
#     """
#     Erwartete Struktur, aber mit variabler Anzahl an Runs pro Skill:
#
#         <root>/
#             skill_001/
#                 2026-02-12_16-56-59/
#                 2026-02-12_17-10-11/
#             skill_002/
#                 2026-02-12_18-00-00/
#             ...
#
#     Es werden alle direkten Unterordner jedes skill_* Ordners als Run-Ordner behandelt.
#     """
#     run_dirs: list[Path] = []
#
#     if not root.exists():
#         raise FileNotFoundError(f"Root path does not exist: {root}")
#
#     if not root.is_dir():
#         raise NotADirectoryError(f"Root path is not a directory: {root}")
#
#     for skill_dir in sorted(root.glob("skill_*")):
#         if not skill_dir.is_dir():
#             continue
#
#         skill_run_dirs = sorted(p for p in skill_dir.iterdir() if p.is_dir())
#         run_dirs.extend(skill_run_dirs)
#
#     return run_dirs
#
#
# def main() -> int:
#     parser = argparse.ArgumentParser(
#         description="Batch process all run directories below a given session root."
#     )
#     parser.add_argument(
#         "root",
#         type=Path,
#         help=r'Path to the session directory, e.g. "D:\data-backup_Kopie\raw\session_2026-02-12"',
#     )
#     parser.add_argument(
#         "--run-script",
#         type=Path,
#         default=Path(r".\scripts\acquisition_run\run_acquisition.py"),
#         help=r'Path to run_acquisition.py (default: .\scripts\acquisition_run\run_acquisition.py)',
#     )
#     parser.add_argument(
#         "--stop-on-error",
#         action="store_true",
#         help="Stop immediately if one run fails.",
#     )
#     args = parser.parse_args()
#
#     root = args.root.resolve()
#     run_script = args.run_script.resolve()
#
#     if not run_script.exists():
#         print(f"ERROR: run script not found: {run_script}", file=sys.stderr)
#         return 1
#
#     try:
#         run_dirs = find_run_dirs(root)
#     except Exception as e:
#         print(f"ERROR: {e}", file=sys.stderr)
#         return 1
#
#     if not run_dirs:
#         print(f"No run directories found under: {root}")
#         return 0
#
#     print(f"Found {len(run_dirs)} run directories under: {root}\n")
#
#     failed_runs: list[Path] = []
#
#     for idx, run_dir in enumerate(run_dirs, start=1):
#         rel = run_dir.relative_to(root)
#
#         print("=" * 90)
#         print(f"[{idx}/{len(run_dirs)}] Processing: {rel}")
#         print("=" * 90)
#
#         cmd = [
#             sys.executable,
#             str(run_script),
#             "--process-existing",
#             str(run_dir),
#         ]
#
#         result = subprocess.run(cmd)
#
#         if result.returncode != 0:
#             failed_runs.append(run_dir)
#             print(f"\nERROR: processing failed for {run_dir}\n")
#             if args.stop_on_error:
#                 break
#
#     print("\n" + "=" * 90)
#     print("SUMMARY")
#     print("=" * 90)
#     print(f"Total runs found:   {len(run_dirs)}")
#     print(f"Failed runs:        {len(failed_runs)}")
#     print(f"Succeeded runs:     {len(run_dirs) - len(failed_runs)}")
#
#     if failed_runs:
#         print("\nFailed:")
#         for p in failed_runs:
#             print(f"  - {p}")
#         return 1
#
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())