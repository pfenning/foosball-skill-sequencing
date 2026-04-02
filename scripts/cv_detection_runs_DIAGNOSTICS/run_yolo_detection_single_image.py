from __future__ import annotations

"""
Einzelbild-Diagnostik für die Balldetektion per YOLO.

Annahmen / Designentscheidungen
-------------------------------
- Standardmäßig wird ein *rohes* Kamerabild erwartet.
- Für das Diagnostik-Szenario wird intern die gleiche Geometrietransformation wie bei
  der CV-Diagnostik angewendet: `combined_map.npy` aus den Kalibrierartefakten.
- Optional kann die Remap-Phase mit `--already-calibrated` übersprungen werden.
- Die eigentliche Detektion läuft über den bestehenden Wrapper `YoloBallDetector`.

Output
------
- Rückgabe eines Dictionaries mit `best_ball` und allen Detektionen.
- CLI: JSON auf stdout, optional annotiertes Bild und JSON-Datei.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import cv2  # type: ignore
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (  # noqa: E402
    load_calibration_arrays,
    read_active_calibration_id,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.yolo_ball_detection.ball_detection import (  # noqa: E402
    Detection,
    FrameDetections,
    YoloBallDetector,
)


@dataclass(frozen=True)
class BallDetectionResult:
    image: str
    calib_id: str
    image_was_calibrated_before_input: bool
    best_ball: Optional[Dict[str, Any]]
    num_balls: int
    num_markers: int
    balls: list[Dict[str, Any]]
    markers: list[Dict[str, Any]]


REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")


def _resolve_artifacts_root(artifacts_root: str | Path) -> Path:
    p = Path(artifacts_root)
    if p.is_absolute():
        return p.resolve()
    return (REPO_ROOT / p).resolve()


def _load_gray_image(image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read image as grayscale: {image_path}")
    return np.ascontiguousarray(img)


def _load_combined_map(*, artifacts_root: Path, calib_id: str) -> np.ndarray:
    arrays = load_calibration_arrays(artifacts_root, calib_id)
    if "combined_map" not in arrays:
        raise KeyError(
            f"Calibration '{calib_id}' does not contain 'combined_map.npy' in arrays/."
        )
    combined_map = np.asarray(arrays["combined_map"])
    if combined_map.ndim != 3 or combined_map.shape[-1] != 2:
        raise ValueError(
            f"combined_map has invalid shape {combined_map.shape}; expected (H, W, 2)."
        )
    return np.ascontiguousarray(combined_map.astype(np.float32))


def _calibrate_image_if_needed(
    img_raw_gray: np.ndarray,
    *,
    artifacts_root: Path,
    calib_id: str,
    already_calibrated: bool,
) -> np.ndarray:
    if already_calibrated:
        return np.ascontiguousarray(img_raw_gray)
    combined_map = _load_combined_map(artifacts_root=artifacts_root, calib_id=calib_id)
    return cv2.remap(img_raw_gray, combined_map, None, cv2.INTER_LINEAR)


def _draw_detections(img_gray: np.ndarray, detections: FrameDetections) -> np.ndarray:
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    for det in detections.markers:
        cv2.rectangle(vis, (det.x_min, det.y_min), (det.x_max, det.y_max), (0, 255, 255), 1)
        cv2.putText(
            vis,
            f"marker {det.conf:.2f}",
            (det.x_min, max(12, det.y_min - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    for det in detections.balls:
        is_best = detections.best_ball is not None and det == detections.best_ball
        color = (0, 255, 0) if is_best else (255, 0, 0)
        thickness = 2 if is_best else 1
        cv2.rectangle(vis, (det.x_min, det.y_min), (det.x_max, det.y_max), color, thickness)
        cv2.drawMarker(
            vis,
            (int(round(det.x_c)), int(round(det.y_c))),
            color,
            markerType=cv2.MARKER_CROSS,
            markerSize=8,
            thickness=1,
        )
        label = f"ball {det.conf:.2f}" + (" BEST" if is_best else "")
        cv2.putText(
            vis,
            label,
            (det.x_min, max(12, det.y_min - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )

    return vis


def run_yolo_detection_single_image(
    image: str | Path,
    *,
    artifacts_root: str | Path = "artifacts",
    calib_id: Optional[str] = None,
    already_calibrated: bool = False,
    device: str = "cuda:0",
    expected_markers: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> BallDetectionResult:
    image_path = Path(image).expanduser().resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    resolved_repo_root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    resolved_artifacts_root = _resolve_artifacts_root(artifacts_root)

    if calib_id is None:
        calib_id = read_active_calibration_id(resolved_artifacts_root, REGISTRY_RELPATH)

    img_raw_gray = _load_gray_image(image_path)
    img_input_gray = _calibrate_image_if_needed(
        img_raw_gray,
        artifacts_root=resolved_artifacts_root,
        calib_id=calib_id,
        already_calibrated=already_calibrated,
    )

    detector = YoloBallDetector(device=device, repo_root=resolved_repo_root)
    detections = detector.detect(img_input_gray, expected_markers=expected_markers)

    return BallDetectionResult(
        image=str(image_path),
        calib_id=str(calib_id),
        image_was_calibrated_before_input=bool(already_calibrated),
        best_ball=detections.best_ball.to_dict() if detections.best_ball is not None else None,
        num_balls=len(detections.balls),
        num_markers=len(detections.markers),
        balls=[d.to_dict() for d in detections.balls],
        markers=[d.to_dict() for d in detections.markers],
    )

def get_best_ball_single_image(
    image,
    artifacts_root="artifacts",
    calib_id=None,
    already_calibrated=False,
    device="cuda:0",
):
    """
    Convenience wrapper that returns only the best-ball detection dict
    for a single image, or None if no ball was detected.
    """
    result = run_yolo_detection_single_image(
        image=image,
        artifacts_root=artifacts_root,
        calib_id=calib_id,
        already_calibrated=already_calibrated,
        device=device,
    )
    return result.best_ball


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, required=True, help="Pfad zum Einzelbild")
    ap.add_argument(
        "--artifacts-root",
        type=str,
        default="artifacts",
        help="Root der Artefakte; relativ zum Repo oder absolut.",
    )
    ap.add_argument(
        "--calib-id",
        type=str,
        default=None,
        help="Explizite Kamera-/Homographie-Kalibrierung. Wenn leer, wird der aktive Pointer gelesen.",
    )
    ap.add_argument(
        "--already-calibrated",
        action="store_true",
        help="Setzen, wenn das Eingabebild bereits undistorted + homography-remapped ist.",
    )
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--expected-markers", type=int, default=None)
    ap.add_argument(
        "--annotated-out",
        type=str,
        default=None,
        help="Optionaler Pfad für ein annotiertes Diagnosebild.",
    )
    ap.add_argument(
        "--json-out",
        type=str,
        default=None,
        help="Optionaler Pfad für JSON-Output.",
    )
    args = ap.parse_args()

    result = run_yolo_detection_single_image(
        args.image,
        artifacts_root=args.artifacts_root,
        calib_id=args.calib_id,
        already_calibrated=args.already_calibrated,
        device=args.device,
        expected_markers=args.expected_markers,
    )

    if args.annotated_out is not None:
        image_path = Path(args.image).expanduser().resolve()
        img_raw_gray = _load_gray_image(image_path)
        img_input_gray = _calibrate_image_if_needed(
            img_raw_gray,
            artifacts_root=_resolve_artifacts_root(args.artifacts_root),
            calib_id=result.calib_id,
            already_calibrated=args.already_calibrated,
        )
        detector = YoloBallDetector(device=args.device, repo_root=REPO_ROOT)
        detections = detector.detect(img_input_gray, expected_markers=args.expected_markers)
        vis = _draw_detections(img_input_gray, detections)
        out_path = Path(args.annotated_out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), vis)

    payload = asdict(result)

    if args.json_out is not None:
        json_out = Path(args.json_out).expanduser().resolve()
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
