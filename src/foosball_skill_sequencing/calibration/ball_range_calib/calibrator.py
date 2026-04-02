from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2  # type: ignore
import numpy as np
import yaml

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
    load_calibration_arrays,
    read_active_calibration_id,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.yolo_ball_detection.ball_detection import (
    YoloBallDetector,
)

from .io import save_ball_range_calibration, update_active_calibration_pointer
from .types import BallRangeCalibrationData


REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")
CASE_ORDER = ["top_left", "top_right", "bottom_right", "bottom_left"]


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level.")
    return data


def _load_gray_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read image: {path}")
    return np.ascontiguousarray(img)


def _draw_ball_box(img_gray: np.ndarray, ball: dict[str, Any]) -> np.ndarray:
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    x_min = int(ball["x_min"])
    y_min = int(ball["y_min"])
    x_max = int(ball["x_max"])
    y_max = int(ball["y_max"])
    x_c = int(round(ball["x_c"]))
    y_c = int(round(ball["y_c"]))
    conf = float(ball["conf"])

    cv2.rectangle(vis, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
    cv2.drawMarker(
        vis,
        (x_c, y_c),
        (0, 255, 0),
        markerType=cv2.MARKER_CROSS,
        markerSize=10,
        thickness=1,
    )
    cv2.putText(
        vis,
        f"ball {conf:.2f}",
        (x_min, max(12, y_min - 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return vis


def _resolve_case_image(case: str, source_dir: Path) -> Path:
    matches = list(source_dir.glob(f"*{case}*.png"))
    if len(matches) == 0:
        raise FileNotFoundError(f"No PNG found for case '{case}' in {source_dir}")
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous images for case '{case}' in {source_dir}: {matches}")
    return matches[0]


def _extract_ball_mm(cfg: dict[str, Any]) -> np.ndarray:
    mm_map = cfg.get("ball_mm_positions")
    if not isinstance(mm_map, dict):
        raise KeyError("Config must contain mapping 'ball_mm_positions'.")

    rows: list[list[float]] = []
    for case in CASE_ORDER:
        xy = mm_map.get(case)
        if not (isinstance(xy, (list, tuple)) and len(xy) == 2):
            raise ValueError(f"ball_mm_positions['{case}'] must be a 2-vector.")
        rows.append([float(xy[0]), float(xy[1])])

    arr = np.asarray(rows, dtype=np.float32)
    if arr.shape != (4, 2):
        raise ValueError(f"ball_mm array must have shape (4, 2), got {arr.shape}")
    return arr


def _get_next_ball_calib_id(artifacts_root: Path) -> str:
    import datetime as _dt
    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"calib_ball_{stamp}"


def run_ball_range_calibration(
    *,
    repo_root: Path,
    artifacts_root: Path,
    config_path: Path,
    source_dir: Path,
    camera_calib_id: str | None = None,
    output_calib_id: str | None = None,
    device: str = "cuda:0",
    make_active: bool = True,
) -> dict[str, Any]:
    cfg = _load_yaml(config_path)

    if camera_calib_id is None:
        camera_calib_id = read_active_calibration_id(artifacts_root, REGISTRY_RELPATH)

    arrays = load_calibration_arrays(artifacts_root, camera_calib_id)
    if "combined_map" not in arrays:
        raise KeyError(
            f"Camera calibration '{camera_calib_id}' does not contain combined_map.npy"
        )

    combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
    if combined_map.ndim != 3 or combined_map.shape[-1] != 2:
        raise ValueError(f"combined_map has invalid shape {combined_map.shape}")

    ball_mm = _extract_ball_mm(cfg)

    detector = YoloBallDetector(device=device, repo_root=repo_root)
    ball_px_rows: list[list[float]] = []
    box_xyxy_rows: list[list[float]] = []
    box_xywh_rows: list[list[float]] = []
    conf_rows: list[float] = []
    image_names: list[str] = []
    annotated_images: dict[str, np.ndarray] = {}

    for case in CASE_ORDER:
        img_path = _resolve_case_image(case, source_dir)
        raw = _load_gray_image(img_path)
        img_cal = cv2.remap(raw, combined_map, None, cv2.INTER_LINEAR)

        detections = detector.detect(img_cal, expected_markers=None)
        if detections.best_ball is None:
            raise RuntimeError(f"No ball detected in image '{img_path.name}'")

        ball = detections.best_ball.to_dict()
        ball_px_rows.append([float(ball["x_c"]), float(ball["y_c"])])
        box_xyxy_rows.append([
            float(ball["x_min"]), float(ball["y_min"]),
            float(ball["x_max"]), float(ball["y_max"]),
        ])
        box_xywh_rows.append([
            float(ball["x_c"]), float(ball["y_c"]),
            float(ball["w"]), float(ball["h"]),
        ])
        conf_rows.append(float(ball["conf"]))
        image_names.append(img_path.name)
        annotated_images[img_path.name] = _draw_ball_box(img_cal, ball)

    ball_px = np.asarray(ball_px_rows, dtype=np.float32)
    ball_boxes_xyxy = np.asarray(box_xyxy_rows, dtype=np.float32)
    ball_boxes_xywh = np.asarray(box_xywh_rows, dtype=np.float32)
    ball_conf = np.asarray(conf_rows, dtype=np.float32)

    if ball_px.shape != (4, 2):
        raise ValueError(f"ball_px must have shape (4, 2), got {ball_px.shape}")
    if ball_mm.shape != (4, 2):
        raise ValueError(f"ball_mm must have shape (4, 2), got {ball_mm.shape}")
    if ball_boxes_xyxy.shape != (4, 4):
        raise ValueError(f"ball_boxes_xyxy must have shape (4, 4), got {ball_boxes_xyxy.shape}")
    if ball_boxes_xywh.shape != (4, 4):
        raise ValueError(f"ball_boxes_xywh must have shape (4, 4), got {ball_boxes_xywh.shape}")
    if ball_conf.shape != (4,):
        raise ValueError(f"ball_conf must have shape (4,), got {ball_conf.shape}")

    calib_id = output_calib_id or _get_next_ball_calib_id(artifacts_root)

    data = BallRangeCalibrationData(
        calib_id=calib_id,
        source_dir=str(source_dir),
        image_names=image_names,
        ball_px=ball_px,
        ball_mm=ball_mm,
        ball_boxes_xyxy=ball_boxes_xyxy,
        ball_boxes_xywh=ball_boxes_xywh,
        ball_conf=ball_conf,
        case_order=CASE_ORDER.copy(),
        camera_calib_id=camera_calib_id,
    )

    calib_dir = save_ball_range_calibration(artifacts_root, data, annotated_images)

    if make_active:
        update_active_calibration_pointer(artifacts_root, ball_calib_id=calib_id)

    return {
        "calib_id": calib_id,
        "camera_calib_id": camera_calib_id,
        "calib_dir": str(calib_dir),
        "arrays_dir": str(calib_dir / "arrays"),
        "images_calibrated_dir": str(calib_dir / "images_calibrated"),
        "ball_px": ball_px.tolist(),
        "ball_mm": ball_mm.tolist(),
        "image_names": image_names,
        "case_order": CASE_ORDER.copy(),
    }