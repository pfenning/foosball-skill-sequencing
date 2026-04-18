from __future__ import annotations

from inspect import signature
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
    load_calibration_arrays,
    read_active_calibration_id,
)
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    QcCvParams,
    estimate_translation_and_rotation,
)

from .io import save_rod_range_calibration, update_active_calibration_pointer
from .types import RodRangeCalibrationData


REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")

ALL_ROD_NAMES = ["bar_1_w", "bar_3_b", "bar_5_b", "bar_2_b", "bar_1_b"]
ALL_BAR_CFG_KEYS = ["bar_1", "bar_3", "bar_5", "bar_2", "bar_1"]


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


def _resolve_min_max_images(source_dir: Path) -> tuple[Path, Path]:
    min_img = source_dir / "rod_min.png"
    max_img = source_dir / "rod_max.png"

    if not min_img.exists():
        raise FileNotFoundError(f"Missing image: {min_img}")
    if not max_img.exists():
        raise FileNotFoundError(f"Missing image: {max_img}")

    return min_img, max_img


def _select_rods(
    cfg_rods: dict[str, Any],
    x_lines: np.ndarray,
    black_only: bool,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, list[int], str]:
    if x_lines.shape[0] != 5:
        raise ValueError(f"Expected 5 x_lines entries, got {x_lines.shape[0]}")

    if black_only:
        selected_indices = [1, 2, 3, 4]
        calibration_scope = "black_only"
    else:
        selected_indices = [0, 1, 2, 3, 4]
        calibration_scope = "all_visible"

    rod_names = [ALL_ROD_NAMES[i] for i in selected_indices]
    cfg_keys = [ALL_BAR_CFG_KEYS[i] for i in selected_indices]
    x_lines_selected = x_lines[selected_indices].astype(np.float32)

    y_min_mm: list[float] = []
    y_max_mm: list[float] = []

    for key in cfg_keys:
        if key not in cfg_rods:
            raise KeyError(f"Missing key '{key}' in rod calibration config")
        entry = cfg_rods[key]
        if not isinstance(entry, dict):
            raise ValueError(f"Config entry '{key}' must be a mapping")
        y_min_mm.append(float(entry["y_min_mm"]))
        y_max_mm.append(float(entry["y_max_mm"]))

    return (
        rod_names,
        cfg_keys,
        x_lines_selected,
        np.asarray(y_min_mm, dtype=np.float32),
        np.asarray(y_max_mm, dtype=np.float32),
        selected_indices,
        calibration_scope,
    )


def _normalize_qc_cv_value(name: str, value: Any) -> Any:
    if name in {"o_m_list_mid"}:
        return [float(v) for v in value]
    if name in {"o_c", "s_m_all", "T_s_1"}:
        return float(value)
    if name in {"n_detected_rods", "n_b", "n_ph", "d_y_phasenmessung", "d_x_phasenmessung"}:
        return int(value)
    return value


def _build_qc_cv_params(cfg_cv: dict[str, Any]) -> QcCvParams:
    sig = signature(QcCvParams)
    kwargs: dict[str, Any] = {}

    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if name not in cfg_cv:
            if param.default is param.empty:
                raise KeyError(f"Missing required QcCvParams field '{name}' in cv_config.yaml")
            continue
        kwargs[name] = _normalize_qc_cv_value(name, cfg_cv[name])

    return QcCvParams(**kwargs)


def _draw_rod_markers(
    img_gray: np.ndarray,
    x_lines: np.ndarray,
    y_positions: np.ndarray,
    rod_names: list[str],
    title: str,
) -> np.ndarray:
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    for x_line, y_pos, rod_name in zip(x_lines, y_positions, rod_names):
        x = int(round(float(x_line)))
        y = int(round(float(y_pos)))
        cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (0, 0, 255), 1)
        cv2.drawMarker(
            vis,
            (x, y),
            (0, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=10,
            thickness=1,
        )
        cv2.putText(
            vis,
            rod_name,
            (max(0, x + 4), max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        vis,
        title,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return vis


def _draw_rod_min_max_markers(
    img_gray: np.ndarray,
    x_lines: np.ndarray,
    y_min_positions: np.ndarray,
    y_max_positions: np.ndarray,
    rod_names: list[str],
    title: str,
) -> np.ndarray:
    """
    Draws both rod_y_min_px and rod_y_max_px on the calibrated image used for the rod calibration.
    Green   = rod_y_min_px
    Orange  = rod_y_max_px
    Cyan    = connecting segment between both extrema
    """
    vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    for x_line, y_min, y_max, rod_name in zip(x_lines, y_min_positions, y_max_positions, rod_names):
        x = int(round(float(x_line)))
        y0 = int(round(float(y_min)))
        y1 = int(round(float(y_max)))

        cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (0, 0, 255), 1)
        cv2.line(vis, (x, y0), (x, y1), (255, 255, 0), 1)

        cv2.drawMarker(
            vis,
            (x, y0),
            (0, 255, 0),
            markerType=cv2.MARKER_CROSS,
            markerSize=12,
            thickness=1,
        )
        cv2.drawMarker(
            vis,
            (x, y1),
            (0, 165, 255),
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=12,
            thickness=1,
        )

        cv2.putText(
            vis,
            f"{rod_name} | min={y0:.0f}px | max={y1:.0f}px",
            (max(0, x + 4), max(20, min(y0, y1) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    legend_y = 20
    cv2.putText(vis, title, (10, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, 'green = rod_y_min_px', (10, legend_y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(vis, 'orange = rod_y_max_px', (10, legend_y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
    return vis


def _circular_midpoint_deg(a_deg: float, b_deg: float) -> float:
    a = np.deg2rad(a_deg)
    b = np.deg2rad(b_deg)
    x = np.cos(a) + np.cos(b)
    y = np.sin(a) + np.sin(b)
    ang = np.rad2deg(np.arctan2(y, x))
    return float(np.mod(ang, 360.0))




def _get_next_rod_calib_id() -> str:
    import datetime as _dt
    stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    return f"calib_rods_{stamp}"


def _extract_translation_px_from_dbg_or_outputs(
    dbg: dict[str, Any],
    outputs: tuple[float, float, float, float, float, float],
    img_height: int,
    rod_name: str,
    mode: str,
    o_c: float,
) -> float:
    """
    Returns the absolute translation position y_trans in calibrated image coordinates.

    Important distinction:
      - pos / pos_int: correlation peak position of the barcode pattern
      - y_trans: absolute translation reference used by the runtime CV pipeline,
                 defined as pos_int + o_c

    The rod calibration arrays must store y_trans, not pos_int, otherwise the later
    px->mm mapping is biased by exactly o_c.
    """
    candidates = [
        "y_trans",
        "y_trans_corr_px",
        "translation_corr_interpolated_px",
        "translation_corr_px",
        "y_trans_used_px",
    ]

    for key in candidates:
        if key in dbg:
            val = float(dbg[key])
            if 0.0 <= val < float(img_height):
                return val

    # outputs[0] is pos_int_px in estimate_translation_and_rotation(...)
    try:
        pos_int_px = float(outputs[0])
        y_trans = pos_int_px + float(o_c)
        if 0.0 <= y_trans < float(img_height):
            return y_trans
    except Exception:
        pass

    raise RuntimeError(
        f"Could not extract a valid absolute y-pixel translation for rod '{rod_name}' in mode '{mode}'. "
        f"Available dbg keys: {sorted(dbg.keys())}"
    )


def _extract_angle_deg_from_dbg_or_outputs(
    dbg: dict[str, Any],
    outputs: tuple[float, float, float, float, float, float],
) -> float:
    for key in (
        "angle_combined_deg_raw",
        "angle_combined_deg",
        "angle_gray_deg_raw",
        "angle_gray_deg",
    ):
        if key in dbg:
            return float(dbg[key])

    return float(outputs[1])


def _estimate_rod_state_from_image(
    *,
    img_gray: np.ndarray,
    x_line: float,
    rod_index: int,
    rod_name: str,
    mode: str,
    ref_marker: np.ndarray,
    line_width: int,
    params: QcCvParams,
) -> tuple[float, float]:
    result = estimate_translation_and_rotation(
        img_gray,
        x_line=int(round(float(x_line))),
        line_width=int(line_width),
        ref_marker=ref_marker,
        rod_index=int(rod_index),
        params=params,
        y_mm_calib=None,
        angle_zero_calib=None,
        clamp_mm=True,
        return_cv_logging=True,
    )

    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        outputs, dbg = result
    else:
        outputs = result
        dbg = {}

    y_px = _extract_translation_px_from_dbg_or_outputs(
        dbg=dbg,
        outputs=outputs,
        img_height=img_gray.shape[0],
        rod_name=rod_name,
        mode=mode,
        o_c=float(params.o_c),
    )
    angle_deg = _extract_angle_deg_from_dbg_or_outputs(dbg=dbg, outputs=outputs)  #"angle_combined_deg_raw","angle_combined_deg","angle_gray_deg_raw","angle_gray_deg",
    return float(y_px), float(angle_deg)


def run_rod_range_calibration(
    *,
    artifacts_root: Path,
    rod_config_path: Path,
    cv_config_path: Path,
    source_dir: Path,
    camera_calib_id: str | None = None,
    output_calib_id: str | None = None,
    make_active: bool = True,
    black_only: bool = False,
) -> dict[str, Any]:
    cfg_rods = _load_yaml(rod_config_path)
    cfg_cv = _load_yaml(cv_config_path)

    if camera_calib_id is None:
        camera_calib_id = read_active_calibration_id(artifacts_root, REGISTRY_RELPATH)

    arrays = load_calibration_arrays(artifacts_root, camera_calib_id)
    if "combined_map" not in arrays:
        raise KeyError(
            f"Camera calibration '{camera_calib_id}' does not contain combined_map.npy"
        )
    if "x_lines" not in arrays:
        raise KeyError(
            f"Camera calibration '{camera_calib_id}' does not contain x_lines.npy"
        )

    combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
    x_lines_all = np.asarray(arrays["x_lines"], dtype=np.float32).reshape(-1)

    rod_names, cfg_keys, x_lines, rod_y_min_mm, rod_y_max_mm, selected_indices, calibration_scope = _select_rods(
        cfg_rods,
        x_lines_all,
        black_only=black_only,
    )

    ref_marker = np.asarray(cfg_cv["ref_marker"], dtype=np.float32)
    line_width = int(cfg_cv["line_width"])
    params = _build_qc_cv_params(cfg_cv)

    rod_min_path, rod_max_path = _resolve_min_max_images(source_dir)

    raw_min = _load_gray_image(rod_min_path)
    raw_max = _load_gray_image(rod_max_path)

    img_min = cv2.remap(raw_min, combined_map, None, cv2.INTER_LINEAR)
    img_max = cv2.remap(raw_max, combined_map, None, cv2.INTER_LINEAR)

    n_rods = len(rod_names)
    rod_y_min_px = np.zeros((n_rods,), dtype=np.float32)
    rod_y_max_px = np.zeros((n_rods,), dtype=np.float32)
    angle_min_deg = np.zeros((n_rods,), dtype=np.float32)
    angle_max_deg = np.zeros((n_rods,), dtype=np.float32)
    rod_angle_zero_deg = np.zeros((n_rods,), dtype=np.float32)

    for local_idx, global_idx in enumerate(selected_indices):
        y_min_px, a_min_deg = _estimate_rod_state_from_image(
            img_gray=img_min,
            x_line=float(x_lines[local_idx]),
            rod_index=int(global_idx),
            rod_name=rod_names[local_idx],
            mode="min",
            ref_marker=ref_marker,
            line_width=line_width,
            params=params,
        )

        y_max_px, a_max_deg = _estimate_rod_state_from_image(
            img_gray=img_max,
            x_line=float(x_lines[local_idx]),
            rod_index=int(global_idx),
            rod_name=rod_names[local_idx],
            mode="max",
            ref_marker=ref_marker,
            line_width=line_width,
            params=params,
        )

        rod_y_min_px[local_idx] = float(y_min_px)
        rod_y_max_px[local_idx] = float(y_max_px)
        angle_min_deg[local_idx] = float(a_min_deg)
        angle_max_deg[local_idx] = float(a_max_deg)
        rod_angle_zero_deg[local_idx] = _circular_midpoint_deg(
            float(a_min_deg),
            float(a_max_deg),
        )

    if np.any(~np.isfinite(rod_y_min_px)) or np.any(~np.isfinite(rod_y_max_px)):
        raise ValueError("Non-finite rod translation pixel values detected.")
    if np.any(rod_y_min_px < 0.0) or np.any(rod_y_max_px < 0.0):
        raise ValueError("Negative rod translation pixel values detected.")
    if np.any(np.abs(rod_y_max_px - rod_y_min_px) < 1e-6):
        raise ValueError("At least one rod has a degenerate y-px range after calibration.")

    annotated_images = {
        "rod_min.png": _draw_rod_markers(
            img_min,
            x_lines,
            rod_y_min_px,
            rod_names,
            f"rod_min | scope={calibration_scope}",
        ),
        "rod_max.png": _draw_rod_markers(
            img_max,
            x_lines,
            rod_y_max_px,
            rod_names,
            f"rod_max | scope={calibration_scope}",
        ),
        "rod_min_with_min_max.png": _draw_rod_min_max_markers(
            img_min,
            x_lines,
            rod_y_min_px,
            rod_y_max_px,
            rod_names,
            f"rod_min with rod_y_min_px + rod_y_max_px | scope={calibration_scope}",
        ),
        "rod_max_with_min_max.png": _draw_rod_min_max_markers(
            img_max,
            x_lines,
            rod_y_min_px,
            rod_y_max_px,
            rod_names,
            f"rod_max with rod_y_min_px + rod_y_max_px | scope={calibration_scope}",
        ),
    }

    calib_id = output_calib_id or _get_next_rod_calib_id()

    data = RodRangeCalibrationData(
        calib_id=calib_id,
        source_dir=str(source_dir),
        rod_names=rod_names,
        x_lines=x_lines.astype(np.float32),
        rod_y_min_px=rod_y_min_px.astype(np.float32),
        rod_y_max_px=rod_y_max_px.astype(np.float32),
        rod_y_min_mm=rod_y_min_mm.astype(np.float32),
        rod_y_max_mm=rod_y_max_mm.astype(np.float32),
        rod_angle_zero_deg=rod_angle_zero_deg.astype(np.float32),
        image_names=[
            "rod_min.png",
            "rod_max.png",
            "rod_min_with_min_max.png",
            "rod_max_with_min_max.png",
        ],
        camera_calib_id=camera_calib_id,
        calibration_scope=calibration_scope,
    )

    calib_dir = save_rod_range_calibration(artifacts_root, data, annotated_images)

    if make_active:
        update_active_calibration_pointer(artifacts_root, rod_calib_id=calib_id)

    return {
        "calib_id": calib_id,
        "camera_calib_id": camera_calib_id,
        "calib_dir": str(calib_dir),
        "arrays_dir": str(calib_dir / "arrays"),
        "images_calibrated_dir": str(calib_dir / "images_calibrated"),
        "calibration_scope": calibration_scope,
        "rod_names": rod_names,
        "cfg_keys": cfg_keys,
        "selected_indices": selected_indices,
        "x_lines": x_lines.tolist(),
        "rod_y_min_px": rod_y_min_px.tolist(),
        "rod_y_max_px": rod_y_max_px.tolist(),
        "rod_y_min_mm": rod_y_min_mm.tolist(),
        "rod_y_max_mm": rod_y_max_mm.tolist(),
        "rod_angle_zero_deg": rod_angle_zero_deg.tolist(),
        "image_names": [
            "rod_min.png",
            "rod_max.png",
            "rod_min_with_min_max.png",
            "rod_max_with_min_max.png",
        ],
    }



#
#
# from __future__ import annotations
#
# from inspect import signature
# from pathlib import Path
# from typing import Any
#
# import cv2
# import numpy as np
# import yaml
#
# from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
#     load_calibration_arrays,
#     read_active_calibration_id,
# )
# from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
#     QcCvParams,
#     estimate_translation_and_rotation,
# )
#
# from .io import save_rod_range_calibration, update_active_calibration_pointer
# from .types import RodRangeCalibrationData
#
#
# REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")
#
# ALL_ROD_NAMES = ["bar_1_w", "bar_3_b", "bar_5_b", "bar_2_b", "bar_1_b"]
# ALL_BAR_CFG_KEYS = ["bar_1", "bar_3", "bar_5", "bar_2", "bar_1"]
#
#
# def _load_yaml(path: Path) -> dict[str, Any]:
#     with path.open("r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)
#     if not isinstance(data, dict):
#         raise ValueError(f"Config {path} must contain a mapping at top level.")
#     return data
#
#
# def _load_gray_image(path: Path) -> np.ndarray:
#     img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
#     if img is None:
#         raise RuntimeError(f"Could not read image: {path}")
#     return np.ascontiguousarray(img)
#
#
# def _resolve_min_max_images(source_dir: Path) -> tuple[Path, Path]:
#     min_img = source_dir / "rod_min.png"
#     max_img = source_dir / "rod_max.png"
#
#     if not min_img.exists():
#         raise FileNotFoundError(f"Missing image: {min_img}")
#     if not max_img.exists():
#         raise FileNotFoundError(f"Missing image: {max_img}")
#
#     return min_img, max_img
#
#
# def _select_rods(
#     cfg_rods: dict[str, Any],
#     x_lines: np.ndarray,
#     black_only: bool,
# ) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, list[int], str]:
#     if x_lines.shape[0] != 5:
#         raise ValueError(f"Expected 5 x_lines entries, got {x_lines.shape[0]}")
#
#     if black_only:
#         selected_indices = [1, 2, 3, 4]
#         calibration_scope = "black_only"
#     else:
#         selected_indices = [0, 1, 2, 3, 4]
#         calibration_scope = "all_visible"
#
#     rod_names = [ALL_ROD_NAMES[i] for i in selected_indices]
#     cfg_keys = [ALL_BAR_CFG_KEYS[i] for i in selected_indices]
#     x_lines_selected = x_lines[selected_indices].astype(np.float32)
#
#     y_min_mm: list[float] = []
#     y_max_mm: list[float] = []
#
#     for key in cfg_keys:
#         if key not in cfg_rods:
#             raise KeyError(f"Missing key '{key}' in rod calibration config")
#         entry = cfg_rods[key]
#         if not isinstance(entry, dict):
#             raise ValueError(f"Config entry '{key}' must be a mapping")
#         y_min_mm.append(float(entry["y_min_mm"]))
#         y_max_mm.append(float(entry["y_max_mm"]))
#
#     return (
#         rod_names,
#         cfg_keys,
#         x_lines_selected,
#         np.asarray(y_min_mm, dtype=np.float32),
#         np.asarray(y_max_mm, dtype=np.float32),
#         selected_indices,
#         calibration_scope,
#     )
#
#
# def _normalize_qc_cv_value(name: str, value: Any) -> Any:
#     if name in {"o_m_list_mid"}:
#         return [float(v) for v in value]
#     if name in {"o_c", "s_m_all", "T_s_1"}:
#         return float(value)
#     if name in {"n_detected_rods", "n_b", "n_ph", "d_y_phasenmessung", "d_x_phasenmessung"}:
#         return int(value)
#     return value
#
#
# def _build_qc_cv_params(cfg_cv: dict[str, Any]) -> QcCvParams:
#     sig = signature(QcCvParams)
#     kwargs: dict[str, Any] = {}
#
#     for name, param in sig.parameters.items():
#         if name == "self":
#             continue
#         if name not in cfg_cv:
#             if param.default is param.empty:
#                 raise KeyError(
#                     f"Missing required QcCvParams field '{name}' in cv_config.yaml"
#                 )
#             continue
#         kwargs[name] = _normalize_qc_cv_value(name, cfg_cv[name])
#
#     return QcCvParams(**kwargs)
#
#
# def _draw_rod_markers(
#     img_gray: np.ndarray,
#     x_lines: np.ndarray,
#     y_positions: np.ndarray,
#     rod_names: list[str],
#     title: str,
# ) -> np.ndarray:
#     vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
#
#     for x_line, y_pos, rod_name in zip(x_lines, y_positions, rod_names):
#         x = int(round(float(x_line)))
#         y = int(round(float(y_pos)))
#         cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (0, 0, 255), 1)
#         cv2.drawMarker(
#             vis,
#             (x, y),
#             (0, 255, 0),
#             markerType=cv2.MARKER_CROSS,
#             markerSize=10,
#             thickness=1,
#         )
#         cv2.putText(
#             vis,
#             rod_name,
#             (max(0, x + 4), max(12, y - 4)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.4,
#             (0, 255, 0),
#             1,
#             cv2.LINE_AA,
#         )
#
#     cv2.putText(
#         vis,
#         title,
#         (10, 20),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         0.55,
#         (255, 255, 0),
#         1,
#         cv2.LINE_AA,
#     )
#     return vis
#
#
# def _circular_midpoint_deg(a_deg: float, b_deg: float) -> float:
#     a = np.deg2rad(a_deg)
#     b = np.deg2rad(b_deg)
#     x = np.cos(a) + np.cos(b)
#     y = np.sin(a) + np.sin(b)
#     ang = np.rad2deg(np.arctan2(y, x))
#     return float(np.mod(ang, 360.0))
#
#
# def _get_next_rod_calib_id() -> str:
#     import datetime as _dt
#
#     stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#     return f"calib_rods_{stamp}"
#
#
# def run_rod_range_calibration(
#     *,
#     artifacts_root: Path,
#     rod_config_path: Path,
#     cv_config_path: Path,
#     source_dir: Path,
#     camera_calib_id: str | None = None,
#     output_calib_id: str | None = None,
#     make_active: bool = True,
#     black_only: bool = False,
# ) -> dict[str, Any]:
#     cfg_rods = _load_yaml(rod_config_path)
#     cfg_cv = _load_yaml(cv_config_path)
#
#     if camera_calib_id is None:
#         camera_calib_id = read_active_calibration_id(artifacts_root, REGISTRY_RELPATH)
#
#     arrays = load_calibration_arrays(artifacts_root, camera_calib_id)
#     if "combined_map" not in arrays:
#         raise KeyError(
#             f"Camera calibration '{camera_calib_id}' does not contain combined_map.npy"
#         )
#     if "x_lines" not in arrays:
#         raise KeyError(
#             f"Camera calibration '{camera_calib_id}' does not contain x_lines.npy"
#         )
#
#     combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
#     x_lines_all = np.asarray(arrays["x_lines"], dtype=np.float32).reshape(-1)
#
#     rod_names, cfg_keys, x_lines, rod_y_min_mm, rod_y_max_mm, selected_indices, calibration_scope = _select_rods(
#         cfg_rods,
#         x_lines_all,
#         black_only=black_only,
#     )
#
#     ref_marker = np.asarray(cfg_cv["ref_marker"], dtype=np.float32)
#     line_width = int(cfg_cv["line_width"])
#     params = _build_qc_cv_params(cfg_cv)
#
#     rod_min_path, rod_max_path = _resolve_min_max_images(source_dir)
#
#     raw_min = _load_gray_image(rod_min_path)
#     raw_max = _load_gray_image(rod_max_path)
#
#     img_min = cv2.remap(raw_min, combined_map, None, cv2.INTER_LINEAR)
#     img_max = cv2.remap(raw_max, combined_map, None, cv2.INTER_LINEAR)
#
#     n_rods = len(rod_names)
#     rod_y_min_px = np.zeros((n_rods,), dtype=np.float32)
#     rod_y_max_px = np.zeros((n_rods,), dtype=np.float32)
#     angle_min_deg = np.zeros((n_rods,), dtype=np.float32)
#     angle_max_deg = np.zeros((n_rods,), dtype=np.float32)
#     rod_angle_zero_deg = np.zeros((n_rods,), dtype=np.float32)
#
#     for local_idx, global_idx in enumerate(selected_indices):
#         outputs_min, dbg_min = estimate_translation_and_rotation(
#             img_min,
#             x_line=int(round(float(x_lines[local_idx]))),
#             line_width=line_width,
#             ref_marker=ref_marker,
#             rod_index=int(global_idx),
#             params=params,
#             y_trans_hint=0.0,
#             y_mm_calib=None,
#             angle_zero_calib=None,
#             clamp_mm=True,
#             return_cv_logging=True,
#         )
#
#         outputs_max, dbg_max = estimate_translation_and_rotation(
#             img_max,
#             x_line=int(round(float(x_lines[local_idx]))),
#             line_width=line_width,
#             ref_marker=ref_marker,
#             rod_index=int(global_idx),
#             params=params,
#             y_trans_hint=0.0,
#             y_mm_calib=None,
#             angle_zero_calib=None,
#             clamp_mm=True,
#             return_cv_logging=True,
#         )
#
#         rod_y_min_px[local_idx] = float(dbg_min.get("y_trans_used_px", outputs_min[4]))
#         rod_y_max_px[local_idx] = float(dbg_max.get("y_trans_used_px", outputs_max[4]))
#         angle_min_deg[local_idx] = float(dbg_min.get("angle_combined_deg_raw", outputs_min[1]))
#         angle_max_deg[local_idx] = float(dbg_max.get("angle_combined_deg_raw", outputs_max[1]))
#         rod_angle_zero_deg[local_idx] = _circular_midpoint_deg(
#             float(angle_min_deg[local_idx]),
#             float(angle_max_deg[local_idx]),
#         )
#
#     annotated_images = {
#         "rod_min.png": _draw_rod_markers(
#             img_min,
#             x_lines,
#             rod_y_min_px,
#             rod_names,
#             f"rod_min | scope={calibration_scope}",
#         ),
#         "rod_max.png": _draw_rod_markers(
#             img_max,
#             x_lines,
#             rod_y_max_px,
#             rod_names,
#             f"rod_max | scope={calibration_scope}",
#         ),
#     }
#
#     calib_id = output_calib_id or _get_next_rod_calib_id()
#
#     data = RodRangeCalibrationData(
#         calib_id=calib_id,
#         source_dir=str(source_dir),
#         rod_names=rod_names,
#         x_lines=x_lines.astype(np.float32),
#         rod_y_min_px=rod_y_min_px.astype(np.float32),
#         rod_y_max_px=rod_y_max_px.astype(np.float32),
#         rod_y_min_mm=rod_y_min_mm.astype(np.float32),
#         rod_y_max_mm=rod_y_max_mm.astype(np.float32),
#         rod_angle_zero_deg=rod_angle_zero_deg.astype(np.float32),
#         image_names=[
#             "rod_min.png",
#             "rod_max.png",
#             "rod_min_with_min_max.png",
#             "rod_max_with_min_max.png",
#         ],
#         camera_calib_id=camera_calib_id,
#         calibration_scope=calibration_scope,
#     )
#
#     calib_dir = save_rod_range_calibration(artifacts_root, data, annotated_images)
#
#     if make_active:
#         update_active_calibration_pointer(artifacts_root, rod_calib_id=calib_id)
#
#     return {
#         "calib_id": calib_id,
#         "camera_calib_id": camera_calib_id,
#         "calib_dir": str(calib_dir),
#         "arrays_dir": str(calib_dir / "arrays"),
#         "images_calibrated_dir": str(calib_dir / "images_calibrated"),
#         "calibration_scope": calibration_scope,
#         "rod_names": rod_names,
#         "cfg_keys": cfg_keys,
#         "selected_indices": selected_indices,
#         "x_lines": x_lines.tolist(),
#         "rod_y_min_px": rod_y_min_px.tolist(),
#         "rod_y_max_px": rod_y_max_px.tolist(),
#         "rod_y_min_mm": rod_y_min_mm.tolist(),
#         "rod_y_max_mm": rod_y_max_mm.tolist(),
#         "rod_angle_zero_deg": rod_angle_zero_deg.tolist(),
#         "image_names": [
#             "rod_min.png",
#             "rod_max.png",
#             "rod_min_with_min_max.png",
#             "rod_max_with_min_max.png",
#         ],
#     }


# from __future__ import annotations
#
# from inspect import signature
# from pathlib import Path
# from typing import Any
#
# import cv2
# import numpy as np
# import yaml
#
# from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
#     load_calibration_arrays,
#     read_active_calibration_id,
# )
# from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
#     QcCvParams,
#     estimate_translation_and_rotation,
# )
#
# from .io import save_rod_range_calibration, update_active_calibration_pointer
# from .types import RodRangeCalibrationData
#
#
# REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")
#
# ALL_ROD_NAMES = ["bar_1_w", "bar_3_b", "bar_5_b", "bar_2_b", "bar_1_b"]
# ALL_BAR_CFG_KEYS = ["bar_1", "bar_3", "bar_5", "bar_2", "bar_1"]
#
#
# def _load_yaml(path: Path) -> dict[str, Any]:
#     with path.open("r", encoding="utf-8") as f:
#         data = yaml.safe_load(f)
#     if not isinstance(data, dict):
#         raise ValueError(f"Config {path} must contain a mapping at top level.")
#     return data
#
#
# def _load_gray_image(path: Path) -> np.ndarray:
#     img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
#     if img is None:
#         raise RuntimeError(f"Could not read image: {path}")
#     return np.ascontiguousarray(img)
#
#
# def _resolve_min_max_images(source_dir: Path) -> tuple[Path, Path]:
#     min_img = source_dir / "rod_min.png"
#     max_img = source_dir / "rod_max.png"
#
#     if not min_img.exists():
#         raise FileNotFoundError(f"Missing image: {min_img}")
#     if not max_img.exists():
#         raise FileNotFoundError(f"Missing image: {max_img}")
#
#     return min_img, max_img
#
#
# def _select_rods(
#     cfg_rods: dict[str, Any],
#     x_lines: np.ndarray,
#     black_only: bool,
# ) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, list[int], str]:
#     if x_lines.shape[0] != 5:
#         raise ValueError(f"Expected 5 x_lines entries, got {x_lines.shape[0]}")
#
#     if black_only:
#         selected_indices = [1, 2, 3, 4]
#         calibration_scope = "black_only"
#     else:
#         selected_indices = [0, 1, 2, 3, 4]
#         calibration_scope = "all_visible"
#
#     rod_names = [ALL_ROD_NAMES[i] for i in selected_indices]
#     cfg_keys = [ALL_BAR_CFG_KEYS[i] for i in selected_indices]
#     x_lines_selected = x_lines[selected_indices].astype(np.float32)
#
#     y_min_mm: list[float] = []
#     y_max_mm: list[float] = []
#
#     for key in cfg_keys:
#         if key not in cfg_rods:
#             raise KeyError(f"Missing key '{key}' in rod calibration config")
#         entry = cfg_rods[key]
#         if not isinstance(entry, dict):
#             raise ValueError(f"Config entry '{key}' must be a mapping")
#         y_min_mm.append(float(entry["y_min_mm"]))
#         y_max_mm.append(float(entry["y_max_mm"]))
#
#     return (
#         rod_names,
#         cfg_keys,
#         x_lines_selected,
#         np.asarray(y_min_mm, dtype=np.float32),
#         np.asarray(y_max_mm, dtype=np.float32),
#         selected_indices,
#         calibration_scope,
#     )
#
#
# def _normalize_qc_cv_value(name: str, value: Any) -> Any:
#     if name in {"o_m_list_mid"}:
#         return [float(v) for v in value]
#     if name in {"o_c", "s_m_all", "T_s_1"}:
#         return float(value)
#     if name in {"n_detected_rods", "n_b", "n_ph", "d_y_phasenmessung", "d_x_phasenmessung"}:
#         return int(value)
#     return value
#
#
# def _build_qc_cv_params(cfg_cv: dict[str, Any]) -> QcCvParams:
#     sig = signature(QcCvParams)
#     kwargs: dict[str, Any] = {}
#
#     for name, param in sig.parameters.items():
#         if name == "self":
#             continue
#         if name not in cfg_cv:
#             if param.default is param.empty:
#                 raise KeyError(f"Missing required QcCvParams field '{name}' in cv_config.yaml")
#             continue
#         kwargs[name] = _normalize_qc_cv_value(name, cfg_cv[name])
#
#     return QcCvParams(**kwargs)
#
#
# def _draw_rod_markers(
#     img_gray: np.ndarray,
#     x_lines: np.ndarray,
#     y_positions: np.ndarray,
#     rod_names: list[str],
#     title: str,
# ) -> np.ndarray:
#     vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
#
#     for x_line, y_pos, rod_name in zip(x_lines, y_positions, rod_names):
#         x = int(round(float(x_line)))
#         y = int(round(float(y_pos)))
#         cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (0, 0, 255), 1)
#         cv2.drawMarker(
#             vis,
#             (x, y),
#             (0, 255, 0),
#             markerType=cv2.MARKER_CROSS,
#             markerSize=10,
#             thickness=1,
#         )
#         cv2.putText(
#             vis,
#             rod_name,
#             (max(0, x + 4), max(12, y - 4)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.4,
#             (0, 255, 0),
#             1,
#             cv2.LINE_AA,
#         )
#
#     cv2.putText(
#         vis,
#         title,
#         (10, 20),
#         cv2.FONT_HERSHEY_SIMPLEX,
#         0.55,
#         (255, 255, 0),
#         1,
#         cv2.LINE_AA,
#     )
#     return vis
#
#
# def _circular_midpoint_deg(a_deg: float, b_deg: float) -> float:
#     a = np.deg2rad(a_deg)
#     b = np.deg2rad(b_deg)
#     x = np.cos(a) + np.cos(b)
#     y = np.sin(a) + np.sin(b)
#     ang = np.rad2deg(np.arctan2(y, x))
#     return float(np.mod(ang, 360.0))
#
#
# def _get_next_rod_calib_id() -> str:
#     import datetime as _dt
#     stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#     return f"calib_rods_{stamp}"
#
#
# def _extract_translation_px_from_dbg_or_outputs(
#     dbg: dict[str, Any],
#     outputs: tuple[float, float, float, float, float, float],
#     img_height: int,
#     rod_name: str,
#     mode: str,
# ) -> float:
#     candidates = [
#         "y_trans_corr_px",
#         "translation_corr_interpolated_px",
#         "translation_corr_px",
#         "y_trans_used_px",
#     ]
#
#     for key in candidates:
#         if key in dbg:
#             val = float(dbg[key])
#             if 0.0 <= val < float(img_height):
#                 return val
#
#     for val in outputs:
#         try:
#             fv = float(val)
#         except Exception:
#             continue
#         if 0.0 <= fv < float(img_height):
#             return fv
#
#     raise RuntimeError(
#         f"Could not extract a valid absolute y-pixel translation for rod '{rod_name}' in mode '{mode}'. "
#         f"Available dbg keys: {sorted(dbg.keys())}"
#     )
#
#
# def _extract_angle_deg_from_dbg_or_outputs(
#     dbg: dict[str, Any],
#     outputs: tuple[float, float, float, float, float, float],
# ) -> float:
#     for key in (
#         "angle_combined_deg_raw",
#         "angle_combined_deg",
#         "angle_gray_deg_raw",
#         "angle_gray_deg",
#     ):
#         if key in dbg:
#             return float(dbg[key])
#
#     return float(outputs[1])
#
#
# def _estimate_rod_state_from_image(
#     *,
#     img_gray: np.ndarray,
#     x_line: float,
#     rod_index: int,
#     rod_name: str,
#     mode: str,
#     ref_marker: np.ndarray,
#     line_width: int,
#     params: QcCvParams,
# ) -> tuple[float, float]:
#     result = estimate_translation_and_rotation(
#         img_gray,
#         x_line=int(round(float(x_line))),
#         line_width=int(line_width),
#         ref_marker=ref_marker,
#         rod_index=int(rod_index),
#         params=params,
#         y_mm_calib=None,
#         angle_zero_calib=None,
#         clamp_mm=True,
#         return_cv_logging=True,
#     )
#
#     if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
#         outputs, dbg = result
#     else:
#         outputs = result
#         dbg = {}
#
#     y_px = _extract_translation_px_from_dbg_or_outputs(
#         dbg=dbg,
#         outputs=outputs,
#         img_height=img_gray.shape[0],
#         rod_name=rod_name,
#         mode=mode,
#     )
#     angle_deg = _extract_angle_deg_from_dbg_or_outputs(dbg=dbg, outputs=outputs)
#     return float(y_px), float(angle_deg)
#
#
# def run_rod_range_calibration(
#     *,
#     artifacts_root: Path,
#     rod_config_path: Path,
#     cv_config_path: Path,
#     source_dir: Path,
#     camera_calib_id: str | None = None,
#     output_calib_id: str | None = None,
#     make_active: bool = True,
#     black_only: bool = False,
# ) -> dict[str, Any]:
#     cfg_rods = _load_yaml(rod_config_path)
#     cfg_cv = _load_yaml(cv_config_path)
#
#     if camera_calib_id is None:
#         camera_calib_id = read_active_calibration_id(artifacts_root, REGISTRY_RELPATH)
#
#     arrays = load_calibration_arrays(artifacts_root, camera_calib_id)
#     if "combined_map" not in arrays:
#         raise KeyError(
#             f"Camera calibration '{camera_calib_id}' does not contain combined_map.npy"
#         )
#     if "x_lines" not in arrays:
#         raise KeyError(
#             f"Camera calibration '{camera_calib_id}' does not contain x_lines.npy"
#         )
#
#     combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
#     x_lines_all = np.asarray(arrays["x_lines"], dtype=np.float32).reshape(-1)
#
#     rod_names, cfg_keys, x_lines, rod_y_min_mm, rod_y_max_mm, selected_indices, calibration_scope = _select_rods(
#         cfg_rods,
#         x_lines_all,
#         black_only=black_only,
#     )
#
#     ref_marker = np.asarray(cfg_cv["ref_marker"], dtype=np.float32)
#     line_width = int(cfg_cv["line_width"])
#     params = _build_qc_cv_params(cfg_cv)
#
#     rod_min_path, rod_max_path = _resolve_min_max_images(source_dir)
#
#     raw_min = _load_gray_image(rod_min_path)
#     raw_max = _load_gray_image(rod_max_path)
#
#     img_min = cv2.remap(raw_min, combined_map, None, cv2.INTER_LINEAR)
#     img_max = cv2.remap(raw_max, combined_map, None, cv2.INTER_LINEAR)
#
#     n_rods = len(rod_names)
#     rod_y_min_px = np.zeros((n_rods,), dtype=np.float32)
#     rod_y_max_px = np.zeros((n_rods,), dtype=np.float32)
#     angle_min_deg = np.zeros((n_rods,), dtype=np.float32)
#     angle_max_deg = np.zeros((n_rods,), dtype=np.float32)
#     rod_angle_zero_deg = np.zeros((n_rods,), dtype=np.float32)
#
#     for local_idx, global_idx in enumerate(selected_indices):
#         y_min_px, a_min_deg = _estimate_rod_state_from_image(
#             img_gray=img_min,
#             x_line=float(x_lines[local_idx]),
#             rod_index=int(global_idx),
#             rod_name=rod_names[local_idx],
#             mode="min",
#             ref_marker=ref_marker,
#             line_width=line_width,
#             params=params,
#         )
#
#         y_max_px, a_max_deg = _estimate_rod_state_from_image(
#             img_gray=img_max,
#             x_line=float(x_lines[local_idx]),
#             rod_index=int(global_idx),
#             rod_name=rod_names[local_idx],
#             mode="max",
#             ref_marker=ref_marker,
#             line_width=line_width,
#             params=params,
#         )
#
#         rod_y_min_px[local_idx] = float(y_min_px)
#         rod_y_max_px[local_idx] = float(y_max_px)
#         angle_min_deg[local_idx] = float(a_min_deg)
#         angle_max_deg[local_idx] = float(a_max_deg)
#         rod_angle_zero_deg[local_idx] = _circular_midpoint_deg(
#             float(a_min_deg),
#             float(a_max_deg),
#         )
#
#     if np.any(~np.isfinite(rod_y_min_px)) or np.any(~np.isfinite(rod_y_max_px)):
#         raise ValueError("Non-finite rod translation pixel values detected.")
#     if np.any(rod_y_min_px < 0.0) or np.any(rod_y_max_px < 0.0):
#         raise ValueError("Negative rod translation pixel values detected.")
#     if np.any(np.abs(rod_y_max_px - rod_y_min_px) < 1e-6):
#         raise ValueError("At least one rod has a degenerate y-px range after calibration.")
#
#     annotated_images = {
#         "rod_min.png": _draw_rod_markers(
#             img_min,
#             x_lines,
#             rod_y_min_px,
#             rod_names,
#             f"rod_min | scope={calibration_scope}",
#         ),
#         "rod_max.png": _draw_rod_markers(
#             img_max,
#             x_lines,
#             rod_y_max_px,
#             rod_names,
#             f"rod_max | scope={calibration_scope}",
#         ),
#     }
#
#     calib_id = output_calib_id or _get_next_rod_calib_id()
#
#     data = RodRangeCalibrationData(
#         calib_id=calib_id,
#         source_dir=str(source_dir),
#         rod_names=rod_names,
#         x_lines=x_lines.astype(np.float32),
#         rod_y_min_px=rod_y_min_px.astype(np.float32),
#         rod_y_max_px=rod_y_max_px.astype(np.float32),
#         rod_y_min_mm=rod_y_min_mm.astype(np.float32),
#         rod_y_max_mm=rod_y_max_mm.astype(np.float32),
#         rod_angle_zero_deg=rod_angle_zero_deg.astype(np.float32),
#         image_names=["rod_min.png", "rod_max.png"],
#         camera_calib_id=camera_calib_id,
#         calibration_scope=calibration_scope,
#     )
#
#     calib_dir = save_rod_range_calibration(artifacts_root, data, annotated_images)
#
#     if make_active:
#         update_active_calibration_pointer(artifacts_root, rod_calib_id=calib_id)
#
#     return {
#         "calib_id": calib_id,
#         "camera_calib_id": camera_calib_id,
#         "calib_dir": str(calib_dir),
#         "arrays_dir": str(calib_dir / "arrays"),
#         "images_calibrated_dir": str(calib_dir / "images_calibrated"),
#         "calibration_scope": calibration_scope,
#         "rod_names": rod_names,
#         "cfg_keys": cfg_keys,
#         "selected_indices": selected_indices,
#         "x_lines": x_lines.tolist(),
#         "rod_y_min_px": rod_y_min_px.tolist(),
#         "rod_y_max_px": rod_y_max_px.tolist(),
#         "rod_y_min_mm": rod_y_min_mm.tolist(),
#         "rod_y_max_mm": rod_y_max_mm.tolist(),
#         "rod_angle_zero_deg": rod_angle_zero_deg.tolist(),
#         "image_names": ["rod_min.png", "rod_max.png"],
#     }
# #
# #
# # from __future__ import annotations
# #
# # from inspect import signature
# # from pathlib import Path
# # from typing import Any
# #
# # import cv2
# # import numpy as np
# # import yaml
# #
# # from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.io import (
# #     load_calibration_arrays,
# #     read_active_calibration_id,
# # )
# # from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
# #     QcCvParams,
# #     estimate_translation_and_rotation,
# # )
# #
# # from .io import save_rod_range_calibration, update_active_calibration_pointer
# # from .types import RodRangeCalibrationData
# #
# #
# # REGISTRY_RELPATH = Path("registry/active_calibration_pointer.json")
# #
# # ALL_ROD_NAMES = ["bar_1_w", "bar_3_b", "bar_5_b", "bar_2_b", "bar_1_b"]
# # ALL_BAR_CFG_KEYS = ["bar_1", "bar_3", "bar_5", "bar_2", "bar_1"]
# #
# #
# # def _load_yaml(path: Path) -> dict[str, Any]:
# #     with path.open("r", encoding="utf-8") as f:
# #         data = yaml.safe_load(f)
# #     if not isinstance(data, dict):
# #         raise ValueError(f"Config {path} must contain a mapping at top level.")
# #     return data
# #
# #
# # def _load_gray_image(path: Path) -> np.ndarray:
# #     img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
# #     if img is None:
# #         raise RuntimeError(f"Could not read image: {path}")
# #     return np.ascontiguousarray(img)
# #
# #
# # def _resolve_min_max_images(source_dir: Path) -> tuple[Path, Path]:
# #     min_img = source_dir / "rod_min.png"
# #     max_img = source_dir / "rod_max.png"
# #
# #     if not min_img.exists():
# #         raise FileNotFoundError(f"Missing image: {min_img}")
# #     if not max_img.exists():
# #         raise FileNotFoundError(f"Missing image: {max_img}")
# #
# #     return min_img, max_img
# #
# #
# # def _select_rods(
# #     cfg_rods: dict[str, Any],
# #     x_lines: np.ndarray,
# #     black_only: bool,
# # ) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray, list[int], str]:
# #     if x_lines.shape[0] != 5:
# #         raise ValueError(f"Expected 5 x_lines entries, got {x_lines.shape[0]}")
# #
# #     if black_only:
# #         selected_indices = [1, 2, 3, 4]
# #         calibration_scope = "black_only"
# #     else:
# #         selected_indices = [0, 1, 2, 3, 4]
# #         calibration_scope = "all_visible"
# #
# #     rod_names = [ALL_ROD_NAMES[i] for i in selected_indices]
# #     cfg_keys = [ALL_BAR_CFG_KEYS[i] for i in selected_indices]
# #     x_lines_selected = x_lines[selected_indices].astype(np.float32)
# #
# #     y_min_mm: list[float] = []
# #     y_max_mm: list[float] = []
# #
# #     for key in cfg_keys:
# #         if key not in cfg_rods:
# #             raise KeyError(f"Missing key '{key}' in rod calibration config")
# #         entry = cfg_rods[key]
# #         if not isinstance(entry, dict):
# #             raise ValueError(f"Config entry '{key}' must be a mapping")
# #         y_min_mm.append(float(entry["y_min_mm"]))
# #         y_max_mm.append(float(entry["y_max_mm"]))
# #
# #     return (
# #         rod_names,
# #         cfg_keys,
# #         x_lines_selected,
# #         np.asarray(y_min_mm, dtype=np.float32),
# #         np.asarray(y_max_mm, dtype=np.float32),
# #         selected_indices,
# #         calibration_scope,
# #     )
# #
# #
# # def _normalize_qc_cv_value(name: str, value: Any) -> Any:
# #     if name in {"o_m_list_mid"}:
# #         return [float(v) for v in value]
# #     if name in {"o_c", "s_m_all", "T_s_1"}:
# #         return float(value)
# #     if name in {"n_detected_rods", "n_b", "n_ph", "d_y_phasenmessung", "d_x_phasenmessung"}:
# #         return int(value)
# #     return value
# #
# #
# # def _build_qc_cv_params(cfg_cv: dict[str, Any]) -> QcCvParams:
# #     sig = signature(QcCvParams)
# #     kwargs: dict[str, Any] = {}
# #
# #     for name, param in sig.parameters.items():
# #         if name == "self":
# #             continue
# #         if name not in cfg_cv:
# #             if param.default is param.empty:
# #                 raise KeyError(
# #                     f"Missing required QcCvParams field '{name}' in cv_config.yaml"
# #                 )
# #             continue
# #         kwargs[name] = _normalize_qc_cv_value(name, cfg_cv[name])
# #
# #     return QcCvParams(**kwargs)
# #
# #
# # def _draw_rod_markers(
# #     img_gray: np.ndarray,
# #     x_lines: np.ndarray,
# #     y_positions: np.ndarray,
# #     rod_names: list[str],
# #     title: str,
# # ) -> np.ndarray:
# #     vis = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
# #
# #     for x_line, y_pos, rod_name in zip(x_lines, y_positions, rod_names):
# #         x = int(round(float(x_line)))
# #         y = int(round(float(y_pos)))
# #         cv2.line(vis, (x, 0), (x, vis.shape[0] - 1), (0, 0, 255), 1)
# #         cv2.drawMarker(
# #             vis,
# #             (x, y),
# #             (0, 255, 0),
# #             markerType=cv2.MARKER_CROSS,
# #             markerSize=10,
# #             thickness=1,
# #         )
# #         cv2.putText(
# #             vis,
# #             rod_name,
# #             (max(0, x + 4), max(12, y - 4)),
# #             cv2.FONT_HERSHEY_SIMPLEX,
# #             0.4,
# #             (0, 255, 0),
# #             1,
# #             cv2.LINE_AA,
# #         )
# #
# #     cv2.putText(
# #         vis,
# #         title,
# #         (10, 20),
# #         cv2.FONT_HERSHEY_SIMPLEX,
# #         0.55,
# #         (255, 255, 0),
# #         1,
# #         cv2.LINE_AA,
# #     )
# #     return vis
# #
# #
# # def _circular_midpoint_deg(a_deg: float, b_deg: float) -> float:
# #     a = np.deg2rad(a_deg)
# #     b = np.deg2rad(b_deg)
# #     x = np.cos(a) + np.cos(b)
# #     y = np.sin(a) + np.sin(b)
# #     ang = np.rad2deg(np.arctan2(y, x))
# #     return float(np.mod(ang, 360.0))
# #
# #
# # def _get_next_rod_calib_id() -> str:
# #     import datetime as _dt
# #
# #     stamp = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
# #     return f"calib_rods_{stamp}"
# #
# #
# # def run_rod_range_calibration(
# #     *,
# #     artifacts_root: Path,
# #     rod_config_path: Path,
# #     cv_config_path: Path,
# #     source_dir: Path,
# #     camera_calib_id: str | None = None,
# #     output_calib_id: str | None = None,
# #     make_active: bool = True,
# #     black_only: bool = False,
# # ) -> dict[str, Any]:
# #     cfg_rods = _load_yaml(rod_config_path)
# #     cfg_cv = _load_yaml(cv_config_path)
# #
# #     if camera_calib_id is None:
# #         camera_calib_id = read_active_calibration_id(artifacts_root, REGISTRY_RELPATH)
# #
# #     arrays = load_calibration_arrays(artifacts_root, camera_calib_id)
# #     if "combined_map" not in arrays:
# #         raise KeyError(
# #             f"Camera calibration '{camera_calib_id}' does not contain combined_map.npy"
# #         )
# #     if "x_lines" not in arrays:
# #         raise KeyError(
# #             f"Camera calibration '{camera_calib_id}' does not contain x_lines.npy"
# #         )
# #
# #     combined_map = np.asarray(arrays["combined_map"], dtype=np.float32)
# #     x_lines_all = np.asarray(arrays["x_lines"], dtype=np.float32).reshape(-1)
# #
# #     rod_names, cfg_keys, x_lines, rod_y_min_mm, rod_y_max_mm, selected_indices, calibration_scope = _select_rods(
# #         cfg_rods,
# #         x_lines_all,
# #         black_only=black_only,
# #     )
# #
# #     ref_marker = np.asarray(cfg_cv["ref_marker"], dtype=np.float32)
# #     line_width = int(cfg_cv["line_width"])
# #     params = _build_qc_cv_params(cfg_cv)
# #
# #     rod_min_path, rod_max_path = _resolve_min_max_images(source_dir)
# #
# #     raw_min = _load_gray_image(rod_min_path)
# #     raw_max = _load_gray_image(rod_max_path)
# #
# #     img_min = cv2.remap(raw_min, combined_map, None, cv2.INTER_LINEAR)
# #     img_max = cv2.remap(raw_max, combined_map, None, cv2.INTER_LINEAR)
# #
# #     n_rods = len(rod_names)
# #     rod_y_min_px = np.zeros((n_rods,), dtype=np.float32)
# #     rod_y_max_px = np.zeros((n_rods,), dtype=np.float32)
# #     angle_min_deg = np.zeros((n_rods,), dtype=np.float32)
# #     angle_max_deg = np.zeros((n_rods,), dtype=np.float32)
# #     rod_angle_zero_deg = np.zeros((n_rods,), dtype=np.float32)
# #
# #     for local_idx, global_idx in enumerate(selected_indices):
# #         outputs_min, dbg_min = estimate_translation_and_rotation(
# #             img_min,
# #             x_line=int(round(float(x_lines[local_idx]))),
# #             line_width=line_width,
# #             ref_marker=ref_marker,
# #             rod_index=int(global_idx),
# #             params=params,
# #             y_trans_hint=0.0,
# #             y_mm_calib=None,
# #             angle_zero_calib=None,
# #             clamp_mm=True,
# #             return_cv_logging=True,
# #         )
# #
# #         outputs_max, dbg_max = estimate_translation_and_rotation(
# #             img_max,
# #             x_line=int(round(float(x_lines[local_idx]))),
# #             line_width=line_width,
# #             ref_marker=ref_marker,
# #             rod_index=int(global_idx),
# #             params=params,
# #             y_trans_hint=0.0,
# #             y_mm_calib=None,
# #             angle_zero_calib=None,
# #             clamp_mm=True,
# #             return_cv_logging=True,
# #         )
# #
# #         rod_y_min_px[local_idx] = float(dbg_min.get("y_trans_used_px", outputs_min[4]))
# #         rod_y_max_px[local_idx] = float(dbg_max.get("y_trans_used_px", outputs_max[4]))
# #         angle_min_deg[local_idx] = float(dbg_min.get("angle_combined_deg_raw", outputs_min[1]))
# #         angle_max_deg[local_idx] = float(dbg_max.get("angle_combined_deg_raw", outputs_max[1]))
# #         rod_angle_zero_deg[local_idx] = _circular_midpoint_deg(
# #             float(angle_min_deg[local_idx]),
# #             float(angle_max_deg[local_idx]),
# #         )
# #
# #     annotated_images = {
# #         "rod_min.png": _draw_rod_markers(
# #             img_min,
# #             x_lines,
# #             rod_y_min_px,
# #             rod_names,
# #             f"rod_min | scope={calibration_scope}",
# #         ),
# #         "rod_max.png": _draw_rod_markers(
# #             img_max,
# #             x_lines,
# #             rod_y_max_px,
# #             rod_names,
# #             f"rod_max | scope={calibration_scope}",
# #         ),
# #     }
# #
# #     calib_id = output_calib_id or _get_next_rod_calib_id()
# #
# #     data = RodRangeCalibrationData(
# #         calib_id=calib_id,
# #         source_dir=str(source_dir),
# #         rod_names=rod_names,
# #         x_lines=x_lines.astype(np.float32),
# #         rod_y_min_px=rod_y_min_px.astype(np.float32),
# #         rod_y_max_px=rod_y_max_px.astype(np.float32),
# #         rod_y_min_mm=rod_y_min_mm.astype(np.float32),
# #         rod_y_max_mm=rod_y_max_mm.astype(np.float32),
# #         rod_angle_zero_deg=rod_angle_zero_deg.astype(np.float32),
# #         image_names=["rod_min.png", "rod_max.png"],
# #         camera_calib_id=camera_calib_id,
# #         calibration_scope=calibration_scope,
# #     )
# #
# #     calib_dir = save_rod_range_calibration(artifacts_root, data, annotated_images)
# #
# #     if make_active:
# #         update_active_calibration_pointer(artifacts_root, rod_calib_id=calib_id)
# #
# #     return {
# #         "calib_id": calib_id,
# #         "camera_calib_id": camera_calib_id,
# #         "calib_dir": str(calib_dir),
# #         "arrays_dir": str(calib_dir / "arrays"),
# #         "images_calibrated_dir": str(calib_dir / "images_calibrated"),
# #         "calibration_scope": calibration_scope,
# #         "rod_names": rod_names,
# #         "cfg_keys": cfg_keys,
# #         "selected_indices": selected_indices,
# #         "x_lines": x_lines.tolist(),
# #         "rod_y_min_px": rod_y_min_px.tolist(),
# #         "rod_y_max_px": rod_y_max_px.tolist(),
# #         "rod_y_min_mm": rod_y_min_mm.tolist(),
# #         "rod_y_max_mm": rod_y_max_mm.tolist(),
# #         "rod_angle_zero_deg": rod_angle_zero_deg.tolist(),
# #         "image_names": ["rod_min.png", "rod_max.png"],
# #     }