from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .io import save_ball_pos_calibration
import json
from .types import BallPositionCalibrationProduct


ArrayLike = Union[Sequence[float], np.ndarray]
StrSeq = Sequence[str]


@dataclass(frozen=True)
class BallMmCalibrationModel:
    rod_names: np.ndarray
    rod_x_px: np.ndarray
    rod_x_mm: np.ndarray
    rod_y_min_px: np.ndarray
    rod_y_max_px: np.ndarray
    rod_y_min_mm: np.ndarray
    rod_y_max_mm: np.ndarray


def _utc_timestamp_id(prefix: str = 'calib_ball_pos') -> str:
    ts = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H-%M-%SZ')
    return f'{prefix}_{ts}'


def _as_1d_float(a: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(a, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError(f'{name} must not be empty')
    if not np.all(np.isfinite(arr)):
        raise ValueError(f'{name} contains non-finite values')
    return arr


def _as_rod_names(names: StrSeq) -> np.ndarray:
    arr = np.asarray(list(names), dtype=object).reshape(-1)
    if arr.size == 0:
        raise ValueError('rod_names must not be empty')
    if len(set(map(str, arr.tolist()))) != arr.size:
        raise ValueError('rod_names must be unique')
    return arr.astype(str)


def _validate_lengths(*arrays: Tuple[str, np.ndarray]) -> None:
    lengths = {name: arr.size for name, arr in arrays}
    if len(set(lengths.values())) != 1:
        raise ValueError(f'All calibration arrays must have identical length, got: {lengths}')


def _sort_by_x(*, rod_names: np.ndarray, rod_x_px: np.ndarray, rod_x_mm: np.ndarray, rod_y_min_px: np.ndarray,
               rod_y_max_px: np.ndarray, rod_y_min_mm: np.ndarray, rod_y_max_mm: np.ndarray) -> BallMmCalibrationModel:
    order = np.argsort(rod_x_px)
    return BallMmCalibrationModel(
        rod_names=rod_names[order],
        rod_x_px=rod_x_px[order],
        rod_x_mm=rod_x_mm[order],
        rod_y_min_px=rod_y_min_px[order],
        rod_y_max_px=rod_y_max_px[order],
        rod_y_min_mm=rod_y_min_mm[order],
        rod_y_max_mm=rod_y_max_mm[order],
    )


def build_ball_mm_model(
    *,
    rod_names: StrSeq,
    rod_x_px: ArrayLike,
    rod_x_mm: ArrayLike,
    rod_y_min_px: ArrayLike,
    rod_y_max_px: ArrayLike,
    rod_y_min_mm: ArrayLike,
    rod_y_max_mm: ArrayLike,
) -> BallMmCalibrationModel:
    rod_names = _as_rod_names(rod_names)
    rod_x_px = _as_1d_float(rod_x_px, 'rod_x_px')
    rod_x_mm = _as_1d_float(rod_x_mm, 'rod_x_mm')
    rod_y_min_px = _as_1d_float(rod_y_min_px, 'rod_y_min_px')
    rod_y_max_px = _as_1d_float(rod_y_max_px, 'rod_y_max_px')
    rod_y_min_mm = _as_1d_float(rod_y_min_mm, 'rod_y_min_mm')
    rod_y_max_mm = _as_1d_float(rod_y_max_mm, 'rod_y_max_mm')

    _validate_lengths(
        ('rod_names', rod_names),
        ('rod_x_px', rod_x_px),
        ('rod_x_mm', rod_x_mm),
        ('rod_y_min_px', rod_y_min_px),
        ('rod_y_max_px', rod_y_max_px),
        ('rod_y_min_mm', rod_y_min_mm),
        ('rod_y_max_mm', rod_y_max_mm),
    )

    if np.any(np.diff(np.sort(rod_x_px)) <= 0.0):
        raise ValueError('rod_x_px values must be pairwise distinct')
    if np.any(np.abs(rod_y_max_px - rod_y_min_px) < 1e-9):
        raise ValueError('At least one rod has a degenerate y-px range')

    return _sort_by_x(
        rod_names=rod_names,
        rod_x_px=rod_x_px,
        rod_x_mm=rod_x_mm,
        rod_y_min_px=rod_y_min_px,
        rod_y_max_px=rod_y_max_px,
        rod_y_min_mm=rod_y_min_mm,
        rod_y_max_mm=rod_y_max_mm,
    )


def load_rod_travel_ranges_from_yaml(config_path: Union[str, Path], rod_names: StrSeq) -> Dict[str, np.ndarray]:
    config_path = Path(config_path)
    data = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Invalid YAML structure in {config_path}')

    y_min_mm = []
    y_max_mm = []
    for rod_name in rod_names:
        if rod_name not in data:
            raise KeyError(f'Rod "{rod_name}" not found in {config_path}')
        entry = data[rod_name]
        if not isinstance(entry, dict):
            raise ValueError(f'Invalid config entry for rod "{rod_name}"')
        if 'y_min_mm' not in entry or 'y_max_mm' not in entry:
            raise KeyError(f'Rod "{rod_name}" in {config_path} requires y_min_mm and y_max_mm')
        y_min_mm.append(float(entry['y_min_mm']))
        y_max_mm.append(float(entry['y_max_mm']))

    return {
        'rod_names': np.asarray(list(rod_names), dtype=object),
        'rod_y_min_mm': np.asarray(y_min_mm, dtype=np.float64),
        'rod_y_max_mm': np.asarray(y_max_mm, dtype=np.float64),
    }


def _interp_scalar(x: float, xp: np.ndarray, fp: np.ndarray, *, clamp: bool) -> float:
    if clamp:
        x = float(np.clip(x, xp[0], xp[-1]))
    return float(np.interp(x, xp, fp))


def _neighbor_interval(x: float, xp: np.ndarray) -> Tuple[int, int, float]:
    if x <= xp[0]:
        return 0, 0, 0.0
    if x >= xp[-1]:
        i = xp.size - 1
        return i, i, 0.0
    j = int(np.searchsorted(xp, x, side='right'))
    i = j - 1
    x0 = float(xp[i])
    x1 = float(xp[j])
    alpha = 0.0 if abs(x1 - x0) < 1e-12 else float((x - x0) / (x1 - x0))
    return i, j, alpha


def convert_ball_px_to_mm(
    ball_x_px: float,
    ball_y_px: float,
    *,
    model: BallMmCalibrationModel,
    clamp_x: bool = True,
    clamp_y_within_each_rod: bool = False,
) -> Tuple[float, float]:
    x_px = float(ball_x_px)
    y_px = float(ball_y_px)

    x_mm = _interp_scalar(x_px, model.rod_x_px, model.rod_x_mm, clamp=clamp_x)
    i0, i1, alpha = _neighbor_interval(x_px, model.rod_x_px)

    def y_map_at_rod(idx: int) -> float:
        px0 = float(model.rod_y_min_px[idx])
        px1 = float(model.rod_y_max_px[idx])
        mm0 = float(model.rod_y_min_mm[idx])
        mm1 = float(model.rod_y_max_mm[idx])
        if clamp_y_within_each_rod:
            y_local = float(np.clip(y_px, min(px0, px1), max(px0, px1)))
        else:
            y_local = y_px
        return float(np.interp(y_local, [px0, px1], [mm0, mm1]))

    y0_mm = y_map_at_rod(i0)
    y1_mm = y_map_at_rod(i1)
    y_mm = (1.0 - alpha) * y0_mm + alpha * y1_mm
    return float(x_mm), float(y_mm)


def convert_ball_series_px_to_mm(
    ball_x_px: ArrayLike,
    ball_y_px: ArrayLike,
    *,
    model: BallMmCalibrationModel,
    clamp_x: bool = True,
    clamp_y_within_each_rod: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    x_arr = _as_1d_float(ball_x_px, 'ball_x_px')
    y_arr = _as_1d_float(ball_y_px, 'ball_y_px')
    if x_arr.size != y_arr.size:
        raise ValueError('ball_x_px and ball_y_px must have the same length')

    out_x = np.empty_like(x_arr, dtype=np.float64)
    out_y = np.empty_like(y_arr, dtype=np.float64)
    for k, (xv, yv) in enumerate(zip(x_arr, y_arr)):
        out_x[k], out_y[k] = convert_ball_px_to_mm(
            float(xv),
            float(yv),
            model=model,
            clamp_x=clamp_x,
            clamp_y_within_each_rod=clamp_y_within_each_rod,
        )
    return out_x, out_y


def convert_ball_dataframe_px_to_mm(
    df: pd.DataFrame,
    *,
    x_col: str = 'ball_x_c',
    y_col: str = 'ball_y_c',
    out_x_col: str = 'ball_x_mm',
    out_y_col: str = 'ball_y_mm',
    model: BallMmCalibrationModel,
    detected_col: Optional[str] = 'ball_detected',
    clamp_x: bool = True,
    clamp_y_within_each_rod: bool = False,
) -> pd.DataFrame:
    out = df.copy()
    out[out_x_col] = np.nan
    out[out_y_col] = np.nan

    if detected_col is not None and detected_col in out.columns:
        mask = out[detected_col].fillna(False).astype(bool).to_numpy()
    else:
        mask = np.isfinite(out[x_col].to_numpy(dtype=float)) & np.isfinite(out[y_col].to_numpy(dtype=float))

    if np.any(mask):
        x_mm, y_mm = convert_ball_series_px_to_mm(
            out.loc[mask, x_col].to_numpy(dtype=float),
            out.loc[mask, y_col].to_numpy(dtype=float),
            model=model,
            clamp_x=clamp_x,
            clamp_y_within_each_rod=clamp_y_within_each_rod,
        )
        out.loc[mask, out_x_col] = x_mm
        out.loc[mask, out_y_col] = y_mm
    return out


def create_ball_position_calibration(
    *,
    rod_names: StrSeq,
    rod_x_px: ArrayLike,
    rod_x_mm: ArrayLike,
    rod_y_min_px: ArrayLike,
    rod_y_max_px: ArrayLike,
    rod_y_min_mm: ArrayLike,
    rod_y_max_mm: ArrayLike,
    rod_calib_id: Optional[str] = None,
    camera_calib_id: Optional[str] = None,
    ball_pos_calib_id: Optional[str] = None,
    artifacts_root: Optional[Path] = None,
) -> BallPositionCalibrationProduct:
    model = build_ball_mm_model(
        rod_names=rod_names,
        rod_x_px=rod_x_px,
        rod_x_mm=rod_x_mm,
        rod_y_min_px=rod_y_min_px,
        rod_y_max_px=rod_y_max_px,
        rod_y_min_mm=rod_y_min_mm,
        rod_y_max_mm=rod_y_max_mm,
    )

    ball_pos_calib_id = ball_pos_calib_id or _utc_timestamp_id()
    root = save_ball_pos_calibration(
        ball_pos_calib_id=ball_pos_calib_id,
        rod_names=model.rod_names.tolist(),
        rod_x_px=model.rod_x_px,
        rod_x_mm=model.rod_x_mm,
        rod_y_min_px=model.rod_y_min_px,
        rod_y_max_px=model.rod_y_max_px,
        rod_y_min_mm=model.rod_y_min_mm,
        rod_y_max_mm=model.rod_y_max_mm,
        rod_calib_id=rod_calib_id,
        camera_calib_id=camera_calib_id,
        artifacts_root=artifacts_root,
    )

    return BallPositionCalibrationProduct(
        ball_pos_calib_id=str(ball_pos_calib_id),
        artifacts_dir=root,
        rod_calib_id=rod_calib_id,
        camera_calib_id=camera_calib_id,
        rod_names=model.rod_names.astype(str).tolist(),
        rod_x_px=model.rod_x_px.astype(float).tolist(),
        rod_x_mm=model.rod_x_mm.astype(float).tolist(),
        rod_y_min_px=model.rod_y_min_px.astype(float).tolist(),
        rod_y_max_px=model.rod_y_max_px.astype(float).tolist(),
        rod_y_min_mm=model.rod_y_min_mm.astype(float).tolist(),
        rod_y_max_mm=model.rod_y_max_mm.astype(float).tolist(),
    )


def create_ball_position_calibration_from_yaml(
    *,
    rod_names: StrSeq,
    rod_x_px: ArrayLike,
    rod_x_mm: ArrayLike,
    rod_y_min_px: ArrayLike,
    rod_y_max_px: ArrayLike,
    rods_config_yaml: Union[str, Path],
    rod_calib_id: Optional[str] = None,
    camera_calib_id: Optional[str] = None,
    ball_pos_calib_id: Optional[str] = None,
    artifacts_root: Optional[Path] = None,
) -> BallPositionCalibrationProduct:
    mm_ranges = load_rod_travel_ranges_from_yaml(rods_config_yaml, rod_names=rod_names)
    return create_ball_position_calibration(
        rod_names=rod_names,
        rod_x_px=rod_x_px,
        rod_x_mm=rod_x_mm,
        rod_y_min_px=rod_y_min_px,
        rod_y_max_px=rod_y_max_px,
        rod_y_min_mm=mm_ranges['rod_y_min_mm'],
        rod_y_max_mm=mm_ranges['rod_y_max_mm'],
        rod_calib_id=rod_calib_id,
        camera_calib_id=camera_calib_id,
        ball_pos_calib_id=ball_pos_calib_id,
        artifacts_root=artifacts_root,
    )




CANONICAL_5_ROD_NAMES = ("bar_1", "bar_3", "bar_5", "bar_2", "bar_1")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def load_rod_calibration_from_artifacts(
    *,
    rod_calib_id: str,
    artifacts_root: Union[str, Path] = 'artifacts',
    rod_names: Optional[StrSeq] = None,
) -> Dict[str, np.ndarray]:
    artifacts_root = Path(artifacts_root)
    root = artifacts_root / 'calibrations' / str(rod_calib_id)
    meta_path = root / 'metadata.json'
    if not meta_path.exists():
        raise FileNotFoundError(f'Rod calibration metadata not found: {meta_path}')
    meta = _load_json(meta_path)
    files = meta.get('files', {})

    def _load_arr(key: str) -> np.ndarray:
        rel = files.get(key)
        if rel is None:
            raise KeyError(f'Rod calibration metadata missing file entry: {key}')
        arr_path = root / rel
        if not arr_path.exists():
            raise FileNotFoundError(f'Rod calibration array not found: {arr_path}')
        return np.load(arr_path, allow_pickle=False).reshape(-1)

    n_rods = int(meta.get('n_rods', 0))
    if n_rods <= 0:
        raise ValueError(f'Invalid n_rods in {meta_path}: {n_rods}')

    if rod_names is None:
        if n_rods == 5:
            names = np.asarray(CANONICAL_5_ROD_NAMES, dtype=object)
        else:
            raise ValueError(
                'rod_names wurden nicht übergeben und können nur für n_rods=5 automatisch '
                'zugeordnet werden.'
            )
    else:
        names = _as_rod_names(rod_names)
        if names.size != n_rods:
            raise ValueError(f'rod_names length {names.size} != n_rods {n_rods}')

    return {
        'rod_names': names.astype(str),
        'rod_y_min_px': _load_arr('rod_y_min_px').astype(np.float64),
        'rod_y_max_px': _load_arr('rod_y_max_px').astype(np.float64),
        'rod_y_min_mm': _load_arr('rod_y_min_mm').astype(np.float64),
        'rod_y_max_mm': _load_arr('rod_y_max_mm').astype(np.float64),
        'camera_calib_id': meta.get('camera_calib_id'),
    }


def load_camera_x_lines_from_artifacts(
    *,
    camera_calib_id: str,
    artifacts_root: Union[str, Path] = 'artifacts',
) -> np.ndarray:
    artifacts_root = Path(artifacts_root)
    root = artifacts_root / 'calibrations' / str(camera_calib_id)
    npy_path = root / 'arrays' / 'x_lines.npy'
    if npy_path.exists():
        return np.load(npy_path, allow_pickle=False).reshape(-1).astype(np.float64)

    meta_path = root / 'metadata.json'
    if meta_path.exists():
        meta = _load_json(meta_path)
        files = meta.get('files', {})
        rel = files.get('x_lines')
        if rel is not None:
            arr_path = root / rel
            if arr_path.exists():
                return np.load(arr_path, allow_pickle=False).reshape(-1).astype(np.float64)

    raise FileNotFoundError(
        f'Camera calibration x_lines not found under {root}. Expected arrays/x_lines.npy or metadata file entry.'
    )


def create_ball_position_calibration_from_existing_rod_calibration(
    *,
    rod_calib_id: str,
    rod_x_mm: ArrayLike,
    artifacts_root: Union[str, Path] = 'artifacts',
    camera_calib_id: Optional[str] = None,
    rod_names: Optional[StrSeq] = None,
    ball_pos_calib_id: Optional[str] = None,
) -> BallPositionCalibrationProduct:
    rod = load_rod_calibration_from_artifacts(
        rod_calib_id=rod_calib_id,
        artifacts_root=artifacts_root,
        rod_names=rod_names,
    )
    cam_id = str(camera_calib_id or rod.get('camera_calib_id') or '')
    if not cam_id:
        raise ValueError('camera_calib_id ist weder explizit übergeben noch in der Rod-Kalibrierung hinterlegt.')

    rod_x_px = load_camera_x_lines_from_artifacts(
        camera_calib_id=cam_id,
        artifacts_root=artifacts_root,
    )

    return create_ball_position_calibration(
        rod_names=rod['rod_names'],
        rod_x_px=rod_x_px,
        rod_x_mm=rod_x_mm,
        rod_y_min_px=rod['rod_y_min_px'],
        rod_y_max_px=rod['rod_y_max_px'],
        rod_y_min_mm=rod['rod_y_min_mm'],
        rod_y_max_mm=rod['rod_y_max_mm'],
        rod_calib_id=rod_calib_id,
        camera_calib_id=cam_id,
        ball_pos_calib_id=ball_pos_calib_id,
        artifacts_root=Path(artifacts_root),
    )

def default_rod_x_mm_for_4_human_rods() -> np.ndarray:
    raise NotImplementedError(
        'Die realen x-Positionen der Stangenachsen sind weiterhin setupspezifisch und '
        'müssen aus der Tischgeometrie ergänzt werden.'
    )
