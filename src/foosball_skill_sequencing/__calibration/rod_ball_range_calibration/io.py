from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


def save_ball_pos_calibration(
    *,
    ball_pos_calib_id: str,
    rod_names: Iterable[str],
    rod_x_px: np.ndarray,
    rod_x_mm: np.ndarray,
    rod_y_min_px: np.ndarray,
    rod_y_max_px: np.ndarray,
    rod_y_min_mm: np.ndarray,
    rod_y_max_mm: np.ndarray,
    rod_calib_id: Optional[str] = None,
    camera_calib_id: Optional[str] = None,
    artifacts_root: Optional[Path] = None,
) -> Path:
    artifacts_root = Path(artifacts_root) if artifacts_root is not None else Path('artifacts')
    root = artifacts_root / 'calibrations' / str(ball_pos_calib_id)
    arrays_dir = root / 'arrays'
    arrays_dir.mkdir(parents=True, exist_ok=True)

    np.save(arrays_dir / 'rod_x_px.npy', rod_x_px.astype(np.float64))
    np.save(arrays_dir / 'rod_x_mm.npy', rod_x_mm.astype(np.float64))
    np.save(arrays_dir / 'rod_y_min_px.npy', rod_y_min_px.astype(np.float64))
    np.save(arrays_dir / 'rod_y_max_px.npy', rod_y_max_px.astype(np.float64))
    np.save(arrays_dir / 'rod_y_min_mm.npy', rod_y_min_mm.astype(np.float64))
    np.save(arrays_dir / 'rod_y_max_mm.npy', rod_y_max_mm.astype(np.float64))

    metadata = {
        'ball_pos_calib_id': str(ball_pos_calib_id),
        'rod_calib_id': rod_calib_id,
        'camera_calib_id': camera_calib_id,
        'rod_names': list(rod_names),
        'files': {
            'rod_x_px': 'arrays/rod_x_px.npy',
            'rod_x_mm': 'arrays/rod_x_mm.npy',
            'rod_y_min_px': 'arrays/rod_y_min_px.npy',
            'rod_y_max_px': 'arrays/rod_y_max_px.npy',
            'rod_y_min_mm': 'arrays/rod_y_min_mm.npy',
            'rod_y_max_mm': 'arrays/rod_y_max_mm.npy',
        },
    }
    (root / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return root
