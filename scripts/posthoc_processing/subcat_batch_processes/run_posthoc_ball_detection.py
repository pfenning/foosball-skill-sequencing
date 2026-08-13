from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple

import cv2  # type: ignore
import numpy as np

from src.foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
    load_calibration_arrays,
    read_active_calibration_id,
)

# IMPORTPFAD GGF. ANPASSEN
from src.foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.yolo_ball_detection.ball_detection import (
    YoloBallDetector,
)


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
                rows: list[dict[str, str]] = []

                for row in reader:
                    cleaned: dict[str, str] = {}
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
            chunk_cache[chunk_id] = np.load(
                chunk_path,
                mmap_mode="r" if mmap else None,
                allow_pickle=False,
            )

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


class _BallDetector:
    """
    Dünner Batch-Wrapper um den bestehenden YoloBallDetector.

    Aufgabe dieses Wrappers:
    - stabile Batch-Schnittstelle bereitstellen
    - CSV-kompatibles Dict-Format zurückgeben
    - keine Detektionslogik doppelt implementieren
    """

    def __init__(self, *, repo_root: Path, device: str) -> None:
        self._detector = YoloBallDetector(
            device=device,
            repo_root=repo_root,
        )

    def detect(self, frame_gray_u8: np.ndarray) -> dict[str, Any]:
        detections = self._detector.detect(frame_gray_u8)

        out = {
            "n_ball": int(len(detections.balls)),
            "n_marker": int(len(detections.markers)),
            "ball_detected": 0,
            "ball_x_c": "",
            "ball_y_c": "",
            "ball_w": "",
            "ball_h": "",
            "ball_conf": "",
        }

        best_ball = detections.best_ball
        if best_ball is not None:
            out.update(
                {
                    "ball_detected": 1,
                    "ball_x_c": float(best_ball.x_c),
                    "ball_y_c": float(best_ball.y_c),
                    "ball_w": float(best_ball.w),
                    "ball_h": float(best_ball.h),
                    "ball_conf": float(best_ball.conf),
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
    artifacts_root = (repo_root / "artifacts") if artifacts_root is None else Path(artifacts_root)
    artifacts_root = artifacts_root.resolve()

    calib_id = read_active_calibration_id(
        artifacts_root,
        Path("registry/active_calibration_pointer.json"),
    )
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
            "delta_cam_ns": meta.get("delta_cam_ns", ""),
        }
        row.update(det)
        rows.append(row)

    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys()) if rows else [
        "frame_idx",
        "chunk_id",
        "index_in_chunk",
        "delta_cam_ns",
        "n_ball",
        "n_marker",
        "ball_detected",
        "ball_x_c",
        "ball_y_c",
        "ball_w",
        "ball_h",
        "ball_conf",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"  -> Ball-Detektion abgeschlossen: {output_csv}", flush=True)
    return output_csv

