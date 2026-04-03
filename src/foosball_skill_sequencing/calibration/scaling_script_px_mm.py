from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
POINTER_PATH = ARTIFACTS_ROOT / "registry" / "active_calibration_pointer.json"

BALL_CONFIG_PATH = REPO_ROOT / "configs" / "calibration" / "calib_ball_config.yaml"


@dataclass(frozen=True)
class WorldScalingFactors:
    world_scaling_id: str
    ball_calib_id: str
    rod_calib_id: str | None
    x_left_px: float
    x_right_px: float
    y_top_px: float
    y_bottom_px: float
    x_left_mm: float
    x_right_mm: float
    y_top_mm: float
    y_bottom_mm: float
    o_x_px: float
    o_y_px: float
    k_x_mm_per_px: float
    k_y_mm_per_px: float
    rod_names: list[str]
    o_y_px_rods: np.ndarray
    k_y_mm_per_px_rods: np.ndarray
    case_order: list[str]

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "world_scaling_id": self.world_scaling_id,
            "ball_calib_id": self.ball_calib_id,
            "rod_calib_id": self.rod_calib_id,
            "case_order": self.case_order,
            "x_left_px": self.x_left_px,
            "x_right_px": self.x_right_px,
            "y_top_px": self.y_top_px,
            "y_bottom_px": self.y_bottom_px,
            "x_left_mm": self.x_left_mm,
            "x_right_mm": self.x_right_mm,
            "y_top_mm": self.y_top_mm,
            "y_bottom_mm": self.y_bottom_mm,
            "o_x_px": self.o_x_px,
            "o_y_px": self.o_y_px,
            "k_x_mm_per_px": self.k_x_mm_per_px,
            "k_y_mm_per_px": self.k_y_mm_per_px,
            "rod_names": self.rod_names,
            "o_y_px_rods_shape": list(self.o_y_px_rods.shape),
            "k_y_mm_per_px_rods_shape": list(self.k_y_mm_per_px_rods.shape),
            "o_y_px_rods": self.o_y_px_rods.astype(float).tolist(),
            "k_y_mm_per_px_rods": self.k_y_mm_per_px_rods.astype(float).tolist(),
            "axis_convention": {
                "image_x": "increases from left to right",
                "image_y": "increases from top to bottom",
                "world_x": "positive towards left side of field, negative towards right side",
                "world_y": "negative towards top side of field, positive towards bottom side",
            },
        }


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must contain a mapping at top level.")
    return data


def _load_pointer(pointer_path: Path = POINTER_PATH) -> dict[str, Any]:
    if not pointer_path.exists():
        raise FileNotFoundError(f"Active calibration pointer not found: {pointer_path}")
    with pointer_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Pointer file must contain a JSON object: {pointer_path}")
    return payload


def _update_pointer(**entries: str | None) -> Path:
    registry_dir = _ensure_dir(ARTIFACTS_ROOT / "registry")
    payload: dict[str, Any] = {}
    if POINTER_PATH.exists():
        with POINTER_PATH.open("r", encoding="utf-8") as f:
            payload = json.load(f)

    for key, value in entries.items():
        if value is not None:
            payload[key] = value

    with POINTER_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    return POINTER_PATH


def _calib_arrays_dir(calib_id: str) -> Path:
    return ARTIFACTS_ROOT / "calibrations" / calib_id / "arrays"


def _world_scaling_dir(world_scaling_id: str) -> Path:
    return ARTIFACTS_ROOT / "world_scaling" / world_scaling_id


def _get_latest_world_scaling_id() -> str:
    root = ARTIFACTS_ROOT / "world_scaling"
    if not root.exists():
        raise FileNotFoundError(f"No world_scaling directory found: {root}")
    dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not dirs:
        raise FileNotFoundError(f"No world scaling artifacts found in: {root}")
    return dirs[-1].name


def _get_active_or_latest_world_scaling_id() -> str:
    pointer = _load_pointer()
    world_scaling_id = pointer.get("world_scaling_id")
    if isinstance(world_scaling_id, str) and world_scaling_id:
        return world_scaling_id
    return _get_latest_world_scaling_id()


def _load_ball_calibration_from_pointer() -> tuple[str, np.ndarray, np.ndarray, list[str]]:
    pointer = _load_pointer()
    ball_calib_id = pointer.get("ball_calib_id")
    if not isinstance(ball_calib_id, str) or not ball_calib_id:
        raise KeyError("Pointer does not contain 'ball_calib_id'.")

    arrays_dir = _calib_arrays_dir(ball_calib_id)
    ball_px = np.load(arrays_dir / "ball_px.npy")
    ball_mm = np.load(arrays_dir / "ball_mm.npy")
    case_order = np.load(arrays_dir / "case_order.npy", allow_pickle=True).astype(str).tolist()

    if ball_px.shape != (4, 2):
        raise ValueError(f"ball_px must have shape (4, 2), got {ball_px.shape}")
    if ball_mm.shape != (4, 2):
        raise ValueError(f"ball_mm must have shape (4, 2), got {ball_mm.shape}")
    if len(case_order) != 4:
        raise ValueError(f"case_order must have length 4, got {len(case_order)}")

    return ball_calib_id, ball_px.astype(np.float64), ball_mm.astype(np.float64), case_order


def _load_rod_calibration_from_pointer() -> tuple[str | None, dict[str, np.ndarray] | None]:
    pointer = _load_pointer()
    rod_calib_id = pointer.get("rod_calib_id")
    if not isinstance(rod_calib_id, str) or not rod_calib_id:
        return None, None

    arrays_dir = _calib_arrays_dir(rod_calib_id)
    payload = {
        "x_lines": np.load(arrays_dir / "x_lines.npy").astype(np.float64),
        "rod_y_min_px": np.load(arrays_dir / "rod_y_min_px.npy").astype(np.float64),
        "rod_y_max_px": np.load(arrays_dir / "rod_y_max_px.npy").astype(np.float64),
        "rod_y_min_mm": np.load(arrays_dir / "rod_y_min_mm.npy").astype(np.float64),
        "rod_y_max_mm": np.load(arrays_dir / "rod_y_max_mm.npy").astype(np.float64),
        "rod_angle_zero_deg": np.load(arrays_dir / "rod_angle_zero_deg.npy").astype(np.float64),
        "rod_names": np.load(arrays_dir / "rod_names.npy").astype(str),
    }
    return rod_calib_id, payload


def _case_index(case_order: list[str]) -> dict[str, int]:
    expected = {"top_left", "top_right", "bottom_right", "bottom_left"}
    found = set(case_order)
    if found != expected:
        raise ValueError(
            f"case_order must contain exactly {sorted(expected)}, got {case_order}"
        )
    return {name: idx for idx, name in enumerate(case_order)}


def _compute_scaling_from_ball_calibration(
    *,
    world_scaling_id: str,
    ball_calib_id: str,
    rod_calib_id: str | None,
    ball_px: np.ndarray,
    ball_mm: np.ndarray,
    case_order: list[str],
    rod_payload: dict[str, np.ndarray] | None,
) -> WorldScalingFactors:
    idx = _case_index(case_order)

    tl = idx["top_left"]
    tr = idx["top_right"]
    br = idx["bottom_right"]
    bl = idx["bottom_left"]

    x_left_px = float((ball_px[tl, 0] + ball_px[bl, 0]) / 2.0)
    x_right_px = float((ball_px[tr, 0] + ball_px[br, 0]) / 2.0)
    y_top_px = float((ball_px[tl, 1] + ball_px[tr, 1]) / 2.0)
    y_bottom_px = float((ball_px[bl, 1] + ball_px[br, 1]) / 2.0)

    x_left_mm = float((ball_mm[tl, 0] + ball_mm[bl, 0]) / 2.0)
    x_right_mm = float((ball_mm[tr, 0] + ball_mm[br, 0]) / 2.0)
    y_top_mm = float((ball_mm[tl, 1] + ball_mm[tr, 1]) / 2.0)
    y_bottom_mm = float((ball_mm[bl, 1] + ball_mm[br, 1]) / 2.0)

    if np.isclose(x_right_px, x_left_px):
        raise ZeroDivisionError("x_right_px and x_left_px are equal; cannot compute k_x.")
    if np.isclose(y_bottom_px, y_top_px):
        raise ZeroDivisionError("y_bottom_px and y_top_px are equal; cannot compute k_y.")

    o_x_px = float((x_right_px + x_left_px) / 2.0)
    o_y_px = float((y_bottom_px + y_top_px) / 2.0)
    k_x_mm_per_px = float((x_right_mm - x_left_mm) / (x_right_px - x_left_px))
    k_y_mm_per_px = float((y_bottom_mm - y_top_mm) / (y_bottom_px - y_top_px))

    if rod_payload is None or rod_calib_id is None:
        rod_names: list[str] = []
        o_y_px_rods = np.empty((0,), dtype=np.float64)
        k_y_mm_per_px_rods = np.empty((0,), dtype=np.float64)
    else:
        rod_names = rod_payload["rod_names"].astype(str).tolist()
        rod_y_min_px = rod_payload["rod_y_min_px"].astype(np.float64)
        rod_y_max_px = rod_payload["rod_y_max_px"].astype(np.float64)
        rod_y_min_mm = rod_payload["rod_y_min_mm"].astype(np.float64)
        rod_y_max_mm = rod_payload["rod_y_max_mm"].astype(np.float64)

        if not (
            rod_y_min_px.shape == rod_y_max_px.shape == rod_y_min_mm.shape == rod_y_max_mm.shape
        ):
            raise ValueError("Rod calibration arrays must all have identical shape.")

        diff_px = rod_y_max_px - rod_y_min_px
        if np.any(np.isclose(diff_px, 0.0)):
            raise ZeroDivisionError("At least one rod has degenerate y-px range.")

        o_y_px_rods = (rod_y_max_px + rod_y_min_px) / 2.0
        k_y_mm_per_px_rods = (rod_y_max_mm - rod_y_min_mm) / diff_px

    return WorldScalingFactors(
        world_scaling_id=world_scaling_id,
        ball_calib_id=ball_calib_id,
        rod_calib_id=rod_calib_id,
        x_left_px=x_left_px,
        x_right_px=x_right_px,
        y_top_px=y_top_px,
        y_bottom_px=y_bottom_px,
        x_left_mm=x_left_mm,
        x_right_mm=x_right_mm,
        y_top_mm=y_top_mm,
        y_bottom_mm=y_bottom_mm,
        o_x_px=o_x_px,
        o_y_px=o_y_px,
        k_x_mm_per_px=k_x_mm_per_px,
        k_y_mm_per_px=k_y_mm_per_px,
        rod_names=rod_names,
        o_y_px_rods=o_y_px_rods.astype(np.float64),
        k_y_mm_per_px_rods=k_y_mm_per_px_rods.astype(np.float64),
        case_order=case_order,
    )


def _save_world_scaling_artifact(factors: WorldScalingFactors) -> Path:
    scaling_dir = _ensure_dir(_world_scaling_dir(factors.world_scaling_id))
    arrays_dir = _ensure_dir(scaling_dir / "arrays")

    np.save(arrays_dir / "o_x_px.npy", np.asarray(factors.o_x_px, dtype=np.float64))
    np.save(arrays_dir / "o_y_px.npy", np.asarray(factors.o_y_px, dtype=np.float64))
    np.save(arrays_dir / "k_x_mm_per_px.npy", np.asarray(factors.k_x_mm_per_px, dtype=np.float64))
    np.save(arrays_dir / "k_y_mm_per_px.npy", np.asarray(factors.k_y_mm_per_px, dtype=np.float64))

    np.save(arrays_dir / "o_y_px_rods.npy", np.asarray(factors.o_y_px_rods, dtype=np.float64))
    np.save(arrays_dir / "k_y_mm_per_px_rods.npy", np.asarray(factors.k_y_mm_per_px_rods, dtype=np.float64))
    np.save(arrays_dir / "rod_names.npy", np.asarray(factors.rod_names, dtype=np.str_))

    np.save(
        arrays_dir / "world_scaling_vector.npy",
        np.asarray(
            [factors.o_x_px, factors.o_y_px, factors.k_x_mm_per_px, factors.k_y_mm_per_px],
            dtype=np.float64,
        ),
    )
    np.save(arrays_dir / "case_order.npy", np.asarray(factors.case_order, dtype=np.str_))

    metadata = factors.to_metadata_dict()
    with (scaling_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return scaling_dir


def compute_world_cs_scaling_factors(*, make_active: bool = True) -> dict[str, Any]:
    ball_calib_id, ball_px, ball_mm, case_order = _load_ball_calibration_from_pointer()
    rod_calib_id, rod_payload = _load_rod_calibration_from_pointer()

    world_scaling_id = f"world_scaling_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

    factors = _compute_scaling_from_ball_calibration(
        world_scaling_id=world_scaling_id,
        ball_calib_id=ball_calib_id,
        rod_calib_id=rod_calib_id,
        ball_px=ball_px,
        ball_mm=ball_mm,
        case_order=case_order,
        rod_payload=rod_payload,
    )

    scaling_dir = _save_world_scaling_artifact(factors)

    if make_active:
        _update_pointer(world_scaling_id=world_scaling_id)

    return {
        "world_scaling_id": factors.world_scaling_id,
        "scaling_dir": str(scaling_dir),
        "ball_calib_id": factors.ball_calib_id,
        "rod_calib_id": factors.rod_calib_id,
        "o_x_px": factors.o_x_px,
        "o_y_px": factors.o_y_px,
        "k_x_mm_per_px": factors.k_x_mm_per_px,
        "k_y_mm_per_px": factors.k_y_mm_per_px,
        "rod_names": factors.rod_names,
        "o_y_px_rods": factors.o_y_px_rods.tolist(),
        "k_y_mm_per_px_rods": factors.k_y_mm_per_px_rods.tolist(),
        "x_left_px": factors.x_left_px,
        "x_right_px": factors.x_right_px,
        "y_top_px": factors.y_top_px,
        "y_bottom_px": factors.y_bottom_px,
        "x_left_mm": factors.x_left_mm,
        "x_right_mm": factors.x_right_mm,
        "y_top_mm": factors.y_top_mm,
        "y_bottom_mm": factors.y_bottom_mm,
        "case_order": factors.case_order,
    }


def get_world_cs_scaling_factors() -> dict[str, Any]:
    world_scaling_id = _get_active_or_latest_world_scaling_id()
    arrays_dir = _world_scaling_dir(world_scaling_id) / "arrays"

    o_x_px = float(np.load(arrays_dir / "o_x_px.npy"))
    o_y_px = float(np.load(arrays_dir / "o_y_px.npy"))
    k_x_mm_per_px = float(np.load(arrays_dir / "k_x_mm_per_px.npy"))
    k_y_mm_per_px = float(np.load(arrays_dir / "k_y_mm_per_px.npy"))

    rod_names_path = arrays_dir / "rod_names.npy"
    o_y_px_rods_path = arrays_dir / "o_y_px_rods.npy"
    k_y_mm_per_px_rods_path = arrays_dir / "k_y_mm_per_px_rods.npy"

    if rod_names_path.exists() and o_y_px_rods_path.exists() and k_y_mm_per_px_rods_path.exists():
        rod_names = np.load(rod_names_path).astype(str).tolist()
        o_y_px_rods = np.load(o_y_px_rods_path).astype(np.float64)
        k_y_mm_per_px_rods = np.load(k_y_mm_per_px_rods_path).astype(np.float64)
    else:
        rod_names = []
        o_y_px_rods = np.empty((0,), dtype=np.float64)
        k_y_mm_per_px_rods = np.empty((0,), dtype=np.float64)

    return {
        "world_scaling_id": world_scaling_id,
        "o_x_px": o_x_px,
        "o_y_px": o_y_px,
        "k_x_mm_per_px": k_x_mm_per_px,
        "k_y_mm_per_px": k_y_mm_per_px,
        "rod_names": rod_names,
        "o_y_px_rods": o_y_px_rods,
        "k_y_mm_per_px_rods": k_y_mm_per_px_rods,
    }


def _rod_index_from_identifier(rod_identifier: str | int, rod_names: list[str]) -> int:
    if isinstance(rod_identifier, int):
        idx = int(rod_identifier)
        if idx < 0 or idx >= len(rod_names):
            raise IndexError(f"rod index {idx} out of range for {len(rod_names)} rods")
        return idx

    if rod_identifier not in rod_names:
        raise KeyError(f"Unknown rod identifier '{rod_identifier}'. Available: {rod_names}")
    return rod_names.index(rod_identifier)


def calc_x_y_world_pos(
    x_px: float | np.ndarray,
    y_px: float | np.ndarray,
    *,
    scaling: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if scaling is None:
        scaling = get_world_cs_scaling_factors()

    o_x = float(scaling["o_x_px"])
    o_y = float(scaling["o_y_px"])
    k_x = float(scaling["k_x_mm_per_px"])
    k_y = float(scaling["k_y_mm_per_px"])

    x_px_arr = np.asarray(x_px, dtype=np.float64)
    y_px_arr = np.asarray(y_px, dtype=np.float64)

    x_world = (x_px_arr - o_x) * k_x
    y_world = (y_px_arr - o_y) * k_y
    return x_world, y_world


def calc_rod_y_world_pos(
    y_px: float | np.ndarray,
    *,
    rod_identifier: str | int,
    scaling: dict[str, Any] | None = None,
) -> np.ndarray:
    if scaling is None:
        scaling = get_world_cs_scaling_factors()

    rod_names = list(scaling["rod_names"])
    if len(rod_names) == 0:
        raise RuntimeError("No rod-specific scaling vectors found in active world scaling artifact.")

    idx = _rod_index_from_identifier(rod_identifier, rod_names)

    o_y_rods = np.asarray(scaling["o_y_px_rods"], dtype=np.float64)
    k_y_rods = np.asarray(scaling["k_y_mm_per_px_rods"], dtype=np.float64)

    y_px_arr = np.asarray(y_px, dtype=np.float64)
    return (y_px_arr - float(o_y_rods[idx])) * float(k_y_rods[idx])


def test_min_max_mm() -> dict[str, Any]:
    scaling = get_world_cs_scaling_factors()
    ball_calib_id, ball_px, ball_mm, case_order = _load_ball_calibration_from_pointer()
    rod_calib_id, rod_payload = _load_rod_calibration_from_pointer()

    if rod_payload is None or rod_calib_id is None:
        raise RuntimeError("No active rod calibration available for testing.")

    ball_cfg = _load_yaml(BALL_CONFIG_PATH)

    report: dict[str, Any] = {
        "world_scaling_id": scaling["world_scaling_id"],
        "ball_calib_id": ball_calib_id,
        "rod_calib_id": rod_calib_id,
        "ball": {},
        "rods": [],
    }

    idx = _case_index(case_order)

    ball_cfg_map = ball_cfg.get("ball_mm_positions")
    if not isinstance(ball_cfg_map, dict):
        raise KeyError("calib_ball_config.yaml must contain 'ball_mm_positions'.")

    for case in ["top_left", "top_right", "bottom_right", "bottom_left"]:
        i = idx[case]
        x_px = float(ball_px[i, 0])
        y_px = float(ball_px[i, 1])
        x_calc, y_calc = calc_x_y_world_pos(x_px, y_px, scaling=scaling)
        cfg_xy = ball_cfg_map[case]
        x_ref = float(cfg_xy[0])
        y_ref = float(cfg_xy[1])

        report["ball"][case] = {
            "x_px": x_px,
            "y_px": y_px,
            "x_mm_config": x_ref,
            "y_mm_config": y_ref,
            "x_mm_calc": float(x_calc),
            "y_mm_calc": float(y_calc),
            "dx_mm": float(x_calc - x_ref),
            "dy_mm": float(y_calc - y_ref),
        }

    rod_names = rod_payload["rod_names"].astype(str).tolist()
    x_lines = rod_payload["x_lines"]
    rod_y_min_px = rod_payload["rod_y_min_px"]
    rod_y_max_px = rod_payload["rod_y_max_px"]
    rod_y_min_mm = rod_payload["rod_y_min_mm"]
    rod_y_max_mm = rod_payload["rod_y_max_mm"]

    for name, x_px, y_min_px, y_max_px, y_min_ref, y_max_ref in zip(
        rod_names, x_lines, rod_y_min_px, rod_y_max_px, rod_y_min_mm, rod_y_max_mm
    ):
        x_calc, _ = calc_x_y_world_pos(float(x_px), float(y_min_px), scaling=scaling)
        y_min_calc = calc_rod_y_world_pos(float(y_min_px), rod_identifier=name, scaling=scaling)
        y_max_calc = calc_rod_y_world_pos(float(y_max_px), rod_identifier=name, scaling=scaling)

        report["rods"].append(
            {
                "rod_name": name,
                "x_px": float(x_px),
                "x_mm_calc": float(x_calc),
                "y_min_px": float(y_min_px),
                "y_max_px": float(y_max_px),
                "y_min_mm_artifact": float(y_min_ref),
                "y_max_mm_artifact": float(y_max_ref),
                "y_min_mm_calc": float(y_min_calc),
                "y_max_mm_calc": float(y_max_calc),
                "dy_min_mm": float(y_min_calc - y_min_ref),
                "dy_max_mm": float(y_max_calc - y_max_ref),
            }
        )

    print("\nBALL")
    for case, item in report["ball"].items():
        print(
            f"{case}: "
            f"x physisch={item['x_mm_config']:.3f}, x berechnet={item['x_mm_calc']:.3f}, dx={item['dx_mm']:.3f} | "
            f"y physisch={item['y_mm_config']:.3f}, y berechnet={item['y_mm_calc']:.3f}, dy={item['dy_mm']:.3f}"
        )

    print("\nRODS")
    for item in report["rods"]:
        print(
            f"{item['rod_name']}: "
            f"y_min artifact={item['y_min_mm_artifact']:.3f}, y_min berechnet={item['y_min_mm_calc']:.3f}, diff={item['dy_min_mm']:.3f} | "
            f"y_max artifact={item['y_max_mm_artifact']:.3f}, y_max berechnet={item['y_max_mm_calc']:.3f}, diff={item['dy_max_mm']:.3f}"
        )

    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        type=str,
        default="compute",
        choices=["compute", "test", "convert", "convert-rod-y"],
    )
    ap.add_argument(
        "--make-active",
        action="store_true",
        help="Aktualisiert den active_calibration_pointer mit world_scaling_id.",
    )
    ap.add_argument("--x-px", type=float, default=None)
    ap.add_argument("--y-px", type=float, default=None)
    ap.add_argument("--rod-name", type=str, default=None)
    ap.add_argument("--rod-index", type=int, default=None)
    args = ap.parse_args()

    if args.mode == "compute":
        result = compute_world_cs_scaling_factors(make_active=args.make_active)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "test":
        result = test_min_max_mm()
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "convert":
        if args.x_px is None or args.y_px is None:
            raise ValueError("For --mode convert, both --x-px and --y-px are required.")
        x_mm, y_mm = calc_x_y_world_pos(args.x_px, args.y_px)
        result = {
            "x_px": args.x_px,
            "y_px": args.y_px,
            "x_mm": float(x_mm),
            "y_mm": float(y_mm),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "convert-rod-y":
        if args.y_px is None:
            raise ValueError("For --mode convert-rod-y, --y-px is required.")
        if args.rod_name is None and args.rod_index is None:
            raise ValueError("For --mode convert-rod-y, provide either --rod-name or --rod-index.")

        rod_identifier: str | int
        if args.rod_name is not None:
            rod_identifier = args.rod_name
        else:
            rod_identifier = int(args.rod_index)

        y_mm = calc_rod_y_world_pos(args.y_px, rod_identifier=rod_identifier)
        result = {
            "rod_identifier": rod_identifier,
            "y_px": args.y_px,
            "y_mm": float(y_mm),
        }
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    raise RuntimeError(f"Unsupported mode: {args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())



# from __future__ import annotations
# 
# import argparse
# import json
# from dataclasses import dataclass
# from datetime import datetime
# from pathlib import Path
# from typing import Any
# 
# import numpy as np
# import yaml
# 
# 
# REPO_ROOT = Path(__file__).resolve().parents[3]
# ARTIFACTS_ROOT = REPO_ROOT / "artifacts"
# POINTER_PATH = ARTIFACTS_ROOT / "registry" / "active_calibration_pointer.json"
# 
# BALL_CONFIG_PATH = REPO_ROOT / "configs" / "calibration" / "calib_ball_config.yaml"
# 
# 
# @dataclass(frozen=True)
# class WorldScalingFactors:
#     world_scaling_id: str
#     ball_calib_id: str
#     rod_calib_id: str | None
#     x_min_px: float
#     x_max_px: float
#     y_min_px: float
#     y_max_px: float
#     x_min_mm: float
#     x_max_mm: float
#     y_min_mm: float
#     y_max_mm: float
#     o_x_px: float
#     o_y_px: float
#     k_x_mm_per_px: float
#     k_y_mm_per_px: float
#     rod_names: list[str]
#     o_y_px_rods: np.ndarray
#     k_y_mm_per_px_rods: np.ndarray
#     case_order: list[str]
# 
#     def to_metadata_dict(self) -> dict[str, Any]:
#         return {
#             "world_scaling_id": self.world_scaling_id,
#             "ball_calib_id": self.ball_calib_id,
#             "rod_calib_id": self.rod_calib_id,
#             "case_order": self.case_order,
#             "x_min_px": self.x_min_px,
#             "x_max_px": self.x_max_px,
#             "y_min_px": self.y_min_px,
#             "y_max_px": self.y_max_px,
#             "x_min_mm": self.x_min_mm,
#             "x_max_mm": self.x_max_mm,
#             "y_min_mm": self.y_min_mm,
#             "y_max_mm": self.y_max_mm,
#             "o_x_px": self.o_x_px,
#             "o_y_px": self.o_y_px,
#             "k_x_mm_per_px": self.k_x_mm_per_px,
#             "k_y_mm_per_px": self.k_y_mm_per_px,
#             "rod_names": self.rod_names,
#             "o_y_px_rods_shape": list(self.o_y_px_rods.shape),
#             "k_y_mm_per_px_rods_shape": list(self.k_y_mm_per_px_rods.shape),
#             "o_y_px_rods": self.o_y_px_rods.astype(float).tolist(),
#             "k_y_mm_per_px_rods": self.k_y_mm_per_px_rods.astype(float).tolist(),
#         }
# 
# 
# def _ensure_dir(path: Path) -> Path:
#     path.mkdir(parents=True, exist_ok=True)
#     return path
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
# def _load_pointer(pointer_path: Path = POINTER_PATH) -> dict[str, Any]:
#     if not pointer_path.exists():
#         raise FileNotFoundError(f"Active calibration pointer not found: {pointer_path}")
#     with pointer_path.open("r", encoding="utf-8") as f:
#         payload = json.load(f)
#     if not isinstance(payload, dict):
#         raise ValueError(f"Pointer file must contain a JSON object: {pointer_path}")
#     return payload
# 
# 
# def _update_pointer(**entries: str | None) -> Path:
#     registry_dir = _ensure_dir(ARTIFACTS_ROOT / "registry")
#     payload: dict[str, Any] = {}
#     if POINTER_PATH.exists():
#         with POINTER_PATH.open("r", encoding="utf-8") as f:
#             payload = json.load(f)
# 
#     for key, value in entries.items():
#         if value is not None:
#             payload[key] = value
# 
#     with POINTER_PATH.open("w", encoding="utf-8") as f:
#         json.dump(payload, f, indent=2, ensure_ascii=False)
# 
#     return POINTER_PATH
# 
# 
# def _calib_arrays_dir(calib_id: str) -> Path:
#     return ARTIFACTS_ROOT / "calibrations" / calib_id / "arrays"
# 
# 
# def _world_scaling_dir(world_scaling_id: str) -> Path:
#     return ARTIFACTS_ROOT / "world_scaling" / world_scaling_id
# 
# 
# def _get_latest_world_scaling_id() -> str:
#     root = ARTIFACTS_ROOT / "world_scaling"
#     if not root.exists():
#         raise FileNotFoundError(f"No world_scaling directory found: {root}")
#     dirs = sorted([p for p in root.iterdir() if p.is_dir()])
#     if not dirs:
#         raise FileNotFoundError(f"No world scaling artifacts found in: {root}")
#     return dirs[-1].name
# 
# 
# def _get_active_or_latest_world_scaling_id() -> str:
#     pointer = _load_pointer()
#     world_scaling_id = pointer.get("world_scaling_id")
#     if isinstance(world_scaling_id, str) and world_scaling_id:
#         return world_scaling_id
#     return _get_latest_world_scaling_id()
# 
# 
# def _load_ball_calibration_from_pointer() -> tuple[str, np.ndarray, np.ndarray, list[str]]:
#     pointer = _load_pointer()
#     ball_calib_id = pointer.get("ball_calib_id")
#     if not isinstance(ball_calib_id, str) or not ball_calib_id:
#         raise KeyError("Pointer does not contain 'ball_calib_id'.")
# 
#     arrays_dir = _calib_arrays_dir(ball_calib_id)
#     ball_px = np.load(arrays_dir / "ball_px.npy")
#     ball_mm = np.load(arrays_dir / "ball_mm.npy")
#     case_order = np.load(arrays_dir / "case_order.npy", allow_pickle=True).astype(str).tolist()
# 
#     if ball_px.shape != (4, 2):
#         raise ValueError(f"ball_px must have shape (4, 2), got {ball_px.shape}")
#     if ball_mm.shape != (4, 2):
#         raise ValueError(f"ball_mm must have shape (4, 2), got {ball_mm.shape}")
#     if len(case_order) != 4:
#         raise ValueError(f"case_order must have length 4, got {len(case_order)}")
# 
#     return ball_calib_id, ball_px.astype(np.float64), ball_mm.astype(np.float64), case_order
# 
# 
# def _load_rod_calibration_from_pointer() -> tuple[str | None, dict[str, np.ndarray] | None]:
#     pointer = _load_pointer()
#     rod_calib_id = pointer.get("rod_calib_id")
#     if not isinstance(rod_calib_id, str) or not rod_calib_id:
#         return None, None
# 
#     arrays_dir = _calib_arrays_dir(rod_calib_id)
#     payload = {
#         "x_lines": np.load(arrays_dir / "x_lines.npy").astype(np.float64),
#         "rod_y_min_px": np.load(arrays_dir / "rod_y_min_px.npy").astype(np.float64),
#         "rod_y_max_px": np.load(arrays_dir / "rod_y_max_px.npy").astype(np.float64),
#         "rod_y_min_mm": np.load(arrays_dir / "rod_y_min_mm.npy").astype(np.float64),
#         "rod_y_max_mm": np.load(arrays_dir / "rod_y_max_mm.npy").astype(np.float64),
#         "rod_angle_zero_deg": np.load(arrays_dir / "rod_angle_zero_deg.npy").astype(np.float64),
#         "rod_names": np.load(arrays_dir / "rod_names.npy").astype(str),
#     }
#     return rod_calib_id, payload
# 
# 
# def _case_index(case_order: list[str]) -> dict[str, int]:
#     expected = {"top_left", "top_right", "bottom_right", "bottom_left"}
#     found = set(case_order)
#     if found != expected:
#         raise ValueError(
#             f"case_order must contain exactly {sorted(expected)}, got {case_order}"
#         )
#     return {name: idx for idx, name in enumerate(case_order)}
# 
# 
# def _compute_scaling_from_ball_calibration(
#     *,
#     world_scaling_id: str,
#     ball_calib_id: str,
#     rod_calib_id: str | None,
#     ball_px: np.ndarray,
#     ball_mm: np.ndarray,
#     case_order: list[str],
#     rod_payload: dict[str, np.ndarray] | None,
# ) -> WorldScalingFactors:
#     idx = _case_index(case_order)
# 
#     tl = idx["top_left"]
#     tr = idx["top_right"]
#     br = idx["bottom_right"]
#     bl = idx["bottom_left"]
# 
#     x_min_px = float((ball_px[tl, 0] + ball_px[bl, 0]) / 2.0)
#     x_max_px = float((ball_px[tr, 0] + ball_px[br, 0]) / 2.0)
#     y_min_px = float((ball_px[tl, 1] + ball_px[tr, 1]) / 2.0)
#     y_max_px = float((ball_px[bl, 1] + ball_px[br, 1]) / 2.0)
# 
#     x_min_mm = float((ball_mm[tl, 0] + ball_mm[bl, 0]) / 2.0)
#     x_max_mm = float((ball_mm[tr, 0] + ball_mm[br, 0]) / 2.0)
#     y_min_mm = float((ball_mm[tl, 1] + ball_mm[tr, 1]) / 2.0)
#     y_max_mm = float((ball_mm[bl, 1] + ball_mm[br, 1]) / 2.0)
# 
#     if np.isclose(x_max_px, x_min_px):
#         raise ZeroDivisionError("x_max_px and x_min_px are equal; cannot compute k_x.")
#     if np.isclose(y_max_px, y_min_px):
#         raise ZeroDivisionError("y_max_px and y_min_px are equal; cannot compute k_y.")
# 
#     o_x_px = float((x_max_px + x_min_px) / 2.0)
#     o_y_px = float((y_max_px + y_min_px) / 2.0)
#     k_x_mm_per_px = float((x_max_mm - x_min_mm) / (x_max_px - x_min_px))
#     k_y_mm_per_px = float((y_max_mm - y_min_mm) / (y_max_px - y_min_px))
# 
#     if rod_payload is None or rod_calib_id is None:
#         rod_names: list[str] = []
#         o_y_px_rods = np.empty((0,), dtype=np.float64)
#         k_y_mm_per_px_rods = np.empty((0,), dtype=np.float64)
#     else:
#         rod_names = rod_payload["rod_names"].astype(str).tolist()
#         rod_y_min_px = rod_payload["rod_y_min_px"].astype(np.float64)
#         rod_y_max_px = rod_payload["rod_y_max_px"].astype(np.float64)
#         rod_y_min_mm = rod_payload["rod_y_min_mm"].astype(np.float64)
#         rod_y_max_mm = rod_payload["rod_y_max_mm"].astype(np.float64)
# 
#         if not (
#             rod_y_min_px.shape == rod_y_max_px.shape == rod_y_min_mm.shape == rod_y_max_mm.shape
#         ):
#             raise ValueError("Rod calibration arrays must all have identical shape.")
# 
#         diff_px = rod_y_max_px - rod_y_min_px
#         if np.any(np.isclose(diff_px, 0.0)):
#             raise ZeroDivisionError("At least one rod has degenerate y-px range.")
# 
#         o_y_px_rods = (rod_y_max_px + rod_y_min_px) / 2.0
#         k_y_mm_per_px_rods = (rod_y_max_mm - rod_y_min_mm) / diff_px
# 
#     return WorldScalingFactors(
#         world_scaling_id=world_scaling_id,
#         ball_calib_id=ball_calib_id,
#         rod_calib_id=rod_calib_id,
#         x_min_px=x_min_px,
#         x_max_px=x_max_px,
#         y_min_px=y_min_px,
#         y_max_px=y_max_px,
#         x_min_mm=x_min_mm,
#         x_max_mm=x_max_mm,
#         y_min_mm=y_min_mm,
#         y_max_mm=y_max_mm,
#         o_x_px=o_x_px,
#         o_y_px=o_y_px,
#         k_x_mm_per_px=k_x_mm_per_px,
#         k_y_mm_per_px=k_y_mm_per_px,
#         rod_names=rod_names,
#         o_y_px_rods=o_y_px_rods.astype(np.float64),
#         k_y_mm_per_px_rods=k_y_mm_per_px_rods.astype(np.float64),
#         case_order=case_order,
#     )
# 
# 
# def _save_world_scaling_artifact(factors: WorldScalingFactors) -> Path:
#     scaling_dir = _ensure_dir(_world_scaling_dir(factors.world_scaling_id))
#     arrays_dir = _ensure_dir(scaling_dir / "arrays")
# 
#     np.save(arrays_dir / "o_x_px.npy", np.asarray(factors.o_x_px, dtype=np.float64))
#     np.save(arrays_dir / "o_y_px.npy", np.asarray(factors.o_y_px, dtype=np.float64))
#     np.save(arrays_dir / "k_x_mm_per_px.npy", np.asarray(factors.k_x_mm_per_px, dtype=np.float64))
#     np.save(arrays_dir / "k_y_mm_per_px.npy", np.asarray(factors.k_y_mm_per_px, dtype=np.float64))
# 
#     np.save(arrays_dir / "o_y_px_rods.npy", np.asarray(factors.o_y_px_rods, dtype=np.float64))
#     np.save(arrays_dir / "k_y_mm_per_px_rods.npy", np.asarray(factors.k_y_mm_per_px_rods, dtype=np.float64))
#     np.save(arrays_dir / "rod_names.npy", np.asarray(factors.rod_names, dtype=np.str_))
# 
#     np.save(
#         arrays_dir / "world_scaling_vector.npy",
#         np.asarray(
#             [factors.o_x_px, factors.o_y_px, factors.k_x_mm_per_px, factors.k_y_mm_per_px],
#             dtype=np.float64,
#         ),
#     )
#     np.save(arrays_dir / "case_order.npy", np.asarray(factors.case_order, dtype=np.str_))
# 
#     metadata = factors.to_metadata_dict()
#     with (scaling_dir / "metadata.json").open("w", encoding="utf-8") as f:
#         json.dump(metadata, f, indent=2, ensure_ascii=False)
# 
#     return scaling_dir
# 
# 
# def compute_world_cs_scaling_factors(*, make_active: bool = True) -> dict[str, Any]:
#     ball_calib_id, ball_px, ball_mm, case_order = _load_ball_calibration_from_pointer()
#     rod_calib_id, rod_payload = _load_rod_calibration_from_pointer()
# 
#     world_scaling_id = f"world_scaling_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
# 
#     factors = _compute_scaling_from_ball_calibration(
#         world_scaling_id=world_scaling_id,
#         ball_calib_id=ball_calib_id,
#         rod_calib_id=rod_calib_id,
#         ball_px=ball_px,
#         ball_mm=ball_mm,
#         case_order=case_order,
#         rod_payload=rod_payload,
#     )
# 
#     scaling_dir = _save_world_scaling_artifact(factors)
# 
#     if make_active:
#         _update_pointer(world_scaling_id=world_scaling_id)
# 
#     return {
#         "world_scaling_id": factors.world_scaling_id,
#         "scaling_dir": str(scaling_dir),
#         "ball_calib_id": factors.ball_calib_id,
#         "rod_calib_id": factors.rod_calib_id,
#         "o_x_px": factors.o_x_px,
#         "o_y_px": factors.o_y_px,
#         "k_x_mm_per_px": factors.k_x_mm_per_px,
#         "k_y_mm_per_px": factors.k_y_mm_per_px,
#         "rod_names": factors.rod_names,
#         "o_y_px_rods": factors.o_y_px_rods.tolist(),
#         "k_y_mm_per_px_rods": factors.k_y_mm_per_px_rods.tolist(),
#         "x_min_px": factors.x_min_px,
#         "x_max_px": factors.x_max_px,
#         "y_min_px": factors.y_min_px,
#         "y_max_px": factors.y_max_px,
#         "x_min_mm": factors.x_min_mm,
#         "x_max_mm": factors.x_max_mm,
#         "y_min_mm": factors.y_min_mm,
#         "y_max_mm": factors.y_max_mm,
#         "case_order": factors.case_order,
#     }
# 
# 
# def get_world_cs_scaling_factors() -> dict[str, Any]:
#     world_scaling_id = _get_active_or_latest_world_scaling_id()
#     arrays_dir = _world_scaling_dir(world_scaling_id) / "arrays"
# 
#     o_x_px = float(np.load(arrays_dir / "o_x_px.npy"))
#     o_y_px = float(np.load(arrays_dir / "o_y_px.npy"))
#     k_x_mm_per_px = float(np.load(arrays_dir / "k_x_mm_per_px.npy"))
#     k_y_mm_per_px = float(np.load(arrays_dir / "k_y_mm_per_px.npy"))
# 
#     rod_names_path = arrays_dir / "rod_names.npy"
#     o_y_px_rods_path = arrays_dir / "o_y_px_rods.npy"
#     k_y_mm_per_px_rods_path = arrays_dir / "k_y_mm_per_px_rods.npy"
# 
#     if rod_names_path.exists() and o_y_px_rods_path.exists() and k_y_mm_per_px_rods_path.exists():
#         rod_names = np.load(rod_names_path).astype(str).tolist()
#         o_y_px_rods = np.load(o_y_px_rods_path).astype(np.float64)
#         k_y_mm_per_px_rods = np.load(k_y_mm_per_px_rods_path).astype(np.float64)
#     else:
#         rod_names = []
#         o_y_px_rods = np.empty((0,), dtype=np.float64)
#         k_y_mm_per_px_rods = np.empty((0,), dtype=np.float64)
# 
#     return {
#         "world_scaling_id": world_scaling_id,
#         "o_x_px": o_x_px,
#         "o_y_px": o_y_px,
#         "k_x_mm_per_px": k_x_mm_per_px,
#         "k_y_mm_per_px": k_y_mm_per_px,
#         "rod_names": rod_names,
#         "o_y_px_rods": o_y_px_rods,
#         "k_y_mm_per_px_rods": k_y_mm_per_px_rods,
#     }
# 
# 
# def _rod_index_from_identifier(rod_identifier: str | int, rod_names: list[str]) -> int:
#     if isinstance(rod_identifier, int):
#         idx = int(rod_identifier)
#         if idx < 0 or idx >= len(rod_names):
#             raise IndexError(f"rod index {idx} out of range for {len(rod_names)} rods")
#         return idx
# 
#     if rod_identifier not in rod_names:
#         raise KeyError(f"Unknown rod identifier '{rod_identifier}'. Available: {rod_names}")
#     return rod_names.index(rod_identifier)
# 
# 
# def calc_x_y_world_pos(
#     x_px: float | np.ndarray,
#     y_px: float | np.ndarray,
#     *,
#     scaling: dict[str, Any] | None = None,
# ) -> tuple[np.ndarray, np.ndarray]:
#     if scaling is None:
#         scaling = get_world_cs_scaling_factors()
# 
#     o_x = float(scaling["o_x_px"])
#     o_y = float(scaling["o_y_px"])
#     k_x = float(scaling["k_x_mm_per_px"])
#     k_y = float(scaling["k_y_mm_per_px"])
# 
#     x_px_arr = np.asarray(x_px, dtype=np.float64)
#     y_px_arr = np.asarray(y_px, dtype=np.float64)
# 
#     x_world = (x_px_arr - o_x) * k_x
#     y_world = (y_px_arr - o_y) * k_y
#     return x_world, y_world
# 
# 
# def calc_rod_y_world_pos(
#     y_px: float | np.ndarray,
#     *,
#     rod_identifier: str | int,
#     scaling: dict[str, Any] | None = None,
# ) -> np.ndarray:
#     if scaling is None:
#         scaling = get_world_cs_scaling_factors()
# 
#     rod_names = list(scaling["rod_names"])
#     if len(rod_names) == 0:
#         raise RuntimeError("No rod-specific scaling vectors found in active world scaling artifact.")
# 
#     idx = _rod_index_from_identifier(rod_identifier, rod_names)
# 
#     o_y_rods = np.asarray(scaling["o_y_px_rods"], dtype=np.float64)
#     k_y_rods = np.asarray(scaling["k_y_mm_per_px_rods"], dtype=np.float64)
# 
#     y_px_arr = np.asarray(y_px, dtype=np.float64)
#     return (y_px_arr - float(o_y_rods[idx])) * float(k_y_rods[idx])
# 
# 
# def test_min_max_mm() -> dict[str, Any]:
#     scaling = get_world_cs_scaling_factors()
#     ball_calib_id, ball_px, ball_mm, case_order = _load_ball_calibration_from_pointer()
#     rod_calib_id, rod_payload = _load_rod_calibration_from_pointer()
# 
#     if rod_payload is None or rod_calib_id is None:
#         raise RuntimeError("No active rod calibration available for testing.")
# 
#     ball_cfg = _load_yaml(BALL_CONFIG_PATH)
# 
#     report: dict[str, Any] = {
#         "world_scaling_id": scaling["world_scaling_id"],
#         "ball_calib_id": ball_calib_id,
#         "rod_calib_id": rod_calib_id,
#         "ball": {},
#         "rods": [],
#     }
# 
#     idx = _case_index(case_order)
# 
#     ball_cfg_map = ball_cfg.get("ball_mm_positions")
#     if not isinstance(ball_cfg_map, dict):
#         raise KeyError("calib_ball_config.yaml must contain 'ball_mm_positions'.")
# 
#     for case in ["top_left", "top_right", "bottom_right", "bottom_left"]:
#         i = idx[case]
#         x_px = float(ball_px[i, 0])
#         y_px = float(ball_px[i, 1])
#         x_calc, y_calc = calc_x_y_world_pos(x_px, y_px, scaling=scaling)
#         cfg_xy = ball_cfg_map[case]
#         x_ref = float(cfg_xy[0])
#         y_ref = float(cfg_xy[1])
# 
#         report["ball"][case] = {
#             "x_px": x_px,
#             "y_px": y_px,
#             "x_mm_config": x_ref,
#             "y_mm_config": y_ref,
#             "x_mm_calc": float(x_calc),
#             "y_mm_calc": float(y_calc),
#             "dx_mm": float(x_calc - x_ref),
#             "dy_mm": float(y_calc - y_ref),
#         }
# 
#     rod_names = rod_payload["rod_names"].astype(str).tolist()
#     x_lines = rod_payload["x_lines"]
#     rod_y_min_px = rod_payload["rod_y_min_px"]
#     rod_y_max_px = rod_payload["rod_y_max_px"]
#     rod_y_min_mm = rod_payload["rod_y_min_mm"]
#     rod_y_max_mm = rod_payload["rod_y_max_mm"]
# 
#     for name, x_px, y_min_px, y_max_px, y_min_ref, y_max_ref in zip(
#         rod_names, x_lines, rod_y_min_px, rod_y_max_px, rod_y_min_mm, rod_y_max_mm
#     ):
#         x_calc, _ = calc_x_y_world_pos(float(x_px), float(y_min_px), scaling=scaling)
#         y_min_calc = calc_rod_y_world_pos(float(y_min_px), rod_identifier=name, scaling=scaling)
#         y_max_calc = calc_rod_y_world_pos(float(y_max_px), rod_identifier=name, scaling=scaling)
# 
#         report["rods"].append(
#             {
#                 "rod_name": name,
#                 "x_px": float(x_px),
#                 "x_mm_calc": float(x_calc),
#                 "y_min_px": float(y_min_px),
#                 "y_max_px": float(y_max_px),
#                 "y_min_mm_artifact": float(y_min_ref),
#                 "y_max_mm_artifact": float(y_max_ref),
#                 "y_min_mm_calc": float(y_min_calc),
#                 "y_max_mm_calc": float(y_max_calc),
#                 "dy_min_mm": float(y_min_calc - y_min_ref),
#                 "dy_max_mm": float(y_max_calc - y_max_ref),
#             }
#         )
# 
#     print("\nBALL")
#     for case, item in report["ball"].items():
#         print(
#             f"{case}: "
#             f"x physisch={item['x_mm_config']:.3f}, x berechnet={item['x_mm_calc']:.3f}, dx={item['dx_mm']:.3f} | "
#             f"y physisch={item['y_mm_config']:.3f}, y berechnet={item['y_mm_calc']:.3f}, dy={item['dy_mm']:.3f}"
#         )
# 
#     print("\nRODS")
#     for item in report["rods"]:
#         print(
#             f"{item['rod_name']}: "
#             f"y_min artifact={item['y_min_mm_artifact']:.3f}, y_min berechnet={item['y_min_mm_calc']:.3f}, diff={item['dy_min_mm']:.3f} | "
#             f"y_max artifact={item['y_max_mm_artifact']:.3f}, y_max berechnet={item['y_max_mm_calc']:.3f}, diff={item['dy_max_mm']:.3f}"
#         )
# 
#     return report
# 
# 
# def main() -> int:
#     ap = argparse.ArgumentParser()
#     ap.add_argument(
#         "--mode",
#         type=str,
#         default="compute",
#         choices=["compute", "test", "convert", "convert-rod-y"],
#     )
#     ap.add_argument(
#         "--make-active",
#         action="store_true",
#         help="Aktualisiert den active_calibration_pointer mit world_scaling_id.",
#     )
#     ap.add_argument("--x-px", type=float, default=None)
#     ap.add_argument("--y-px", type=float, default=None)
#     ap.add_argument("--rod-name", type=str, default=None)
#     ap.add_argument("--rod-index", type=int, default=None)
#     args = ap.parse_args()
# 
#     if args.mode == "compute":
#         result = compute_world_cs_scaling_factors(make_active=args.make_active)
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
# 
#     if args.mode == "test":
#         result = test_min_max_mm()
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
# 
#     if args.mode == "convert":
#         if args.x_px is None or args.y_px is None:
#             raise ValueError("For --mode convert, both --x-px and --y-px are required.")
#         x_mm, y_mm = calc_x_y_world_pos(args.x_px, args.y_px)
#         result = {
#             "x_px": args.x_px,
#             "y_px": args.y_px,
#             "x_mm": float(x_mm),
#             "y_mm": float(y_mm),
#         }
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
# 
#     if args.mode == "convert-rod-y":
#         if args.y_px is None:
#             raise ValueError("For --mode convert-rod-y, --y-px is required.")
#         if args.rod_name is None and args.rod_index is None:
#             raise ValueError("For --mode convert-rod-y, provide either --rod-name or --rod-index.")
# 
#         rod_identifier: str | int
#         if args.rod_name is not None:
#             rod_identifier = args.rod_name
#         else:
#             rod_identifier = int(args.rod_index)
# 
#         y_mm = calc_rod_y_world_pos(args.y_px, rod_identifier=rod_identifier)
#         result = {
#             "rod_identifier": rod_identifier,
#             "y_px": args.y_px,
#             "y_mm": float(y_mm),
#         }
#         print(json.dumps(result, indent=2, ensure_ascii=False))
#         return 0
# 
#     raise RuntimeError(f"Unsupported mode: {args.mode}")
# 
# 
# if __name__ == "__main__":
#     raise SystemExit(main())
