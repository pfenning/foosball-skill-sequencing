"""
Compute pixel-to-millimetre scaling factors for ball and rods.

Input
-----
Active ball calibration:
    arrays/ball_points_px.npy

Active rod calibration:
    arrays/upper_stop_y_px.npy
    arrays/lower_stop_y_px.npy

Physical reference coordinates:
    configs/calibration/calib_ball_config.yaml
    configs/calibration/calib_rods_config.yaml

Output
------
Separate NumPy arrays containing the ball and rod scaling factors,
plus one metadata.json file for provenance and human-readable inspection.
"""

from __future__ import annotations

import argparse
import json

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import yaml

from src.foosball_skill_sequencing.utilities.registry import (
    read_active_calibration_pointer,
    write_active_calibration_pointer,
)

from src.foosball_skill_sequencing.v2_00_calibration.world_scaling import (
    compute_ball_scaling,
    compute_rod_scaling,
)


BALL_POINT_ORDER = (
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
)


ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)


# Current keys in calib_rods_config.yaml.
ROD_CONFIG_KEYS = (
    "bar_3",
    "bar_5",
    "bar_2",
    "bar_1",
)


def repo_root() -> Path:
    """Return repository root."""

    return Path(__file__).resolve().parents[2]


def create_world_scaling_id() -> str:
    """Create identifier using local Berlin time."""

    timestamp = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime(
        "%Y-%m-%dT%H-%M-%S"
    )

    return (
        f"world_scaling_{timestamp}"
    )


def load_yaml(
    path: Path,
) -> dict:
    """Load one YAML configuration file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Config not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = yaml.safe_load(
            file
        )

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            f"Expected YAML mapping in {path}"
        )

    return data


def load_ball_mm_positions(
    config_path: Path,
) -> np.ndarray:
    """
    Load physical ball reference coordinates in the fixed point order.
    """

    config = load_yaml(
        config_path
    )

    positions = config.get(
        "ball_mm_positions"
    )

    if not isinstance(
        positions,
        dict,
    ):
        raise KeyError(
            "Ball config must contain "
            "'ball_mm_positions'."
        )

    return np.asarray(
        [
            positions[name]
            for name
            in BALL_POINT_ORDER
        ],
        dtype=np.float64,
    )


def load_rod_mm_limits(
    config_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    Load physical rod translation limits.

    The order corresponds to ROD_NAMES.
    """

    config = load_yaml(
        config_path
    )

    y_min_mm = []
    y_max_mm = []

    for config_key in ROD_CONFIG_KEYS:

        if config_key not in config:
            raise KeyError(
                f"Rod config does not contain "
                f"'{config_key}'."
            )

        entry = config[
            config_key
        ]

        y_min_mm.append(
            float(
                entry["y_min_mm"]
            )
        )

        y_max_mm.append(
            float(
                entry["y_max_mm"]
            )
        )

    return (
        np.asarray(
            y_min_mm,
            dtype=np.float64,
        ),
        np.asarray(
            y_max_mm,
            dtype=np.float64,
        ),
    )


def load_active_calibrations(
    root: Path,
) -> tuple[
    str,
    np.ndarray,
    str,
    np.ndarray,
    np.ndarray,
]:
    """
    Load active ball and rod calibration arrays.
    """

    pointer = (
        read_active_calibration_pointer()
    )

    if pointer is None:
        raise RuntimeError(
            "No active calibration pointer found."
        )

    if pointer.ball_calib_id is None:
        raise RuntimeError(
            "No active ball calibration is defined."
        )

    if pointer.rod_calib_id is None:
        raise RuntimeError(
            "No active rod calibration is defined."
        )

    ball_calib_id = (
        pointer.ball_calib_id
    )

    rod_calib_id = (
        pointer.rod_calib_id
    )

    ball_points_path = (
        root
        / "artifacts"
        / "calibrations"
        / ball_calib_id
        / "arrays"
        / "ball_points_px.npy"
    )

    rod_arrays_dir = (
        root
        / "artifacts"
        / "calibrations"
        / rod_calib_id
        / "arrays"
    )

    upper_stop_path = (
        rod_arrays_dir
        / "upper_stop_y_px.npy"
    )

    lower_stop_path = (
        rod_arrays_dir
        / "lower_stop_y_px.npy"
    )

    for path in (
        ball_points_path,
        upper_stop_path,
        lower_stop_path,
    ):
        if not path.exists():
            raise FileNotFoundError(
                f"Required calibration array not found: {path}"
            )

    ball_points_px = np.load(
        ball_points_path
    ).astype(
        np.float64
    )

    upper_stop_y_px = np.load(
        upper_stop_path
    ).astype(
        np.float64
    )

    lower_stop_y_px = np.load(
        lower_stop_path
    ).astype(
        np.float64
    )

    return (
        ball_calib_id,
        ball_points_px,
        rod_calib_id,
        upper_stop_y_px,
        lower_stop_y_px,
    )


def save_world_scaling(
    output_dir: Path,
    *,
    world_scaling_id: str,
    ball_calib_id: str,
    rod_calib_id: str,
    ball_scaling: dict,
    rod_scaling: dict,
    ball_points_px: np.ndarray,
    ball_points_mm: np.ndarray,
    upper_stop_y_px: np.ndarray,
    lower_stop_y_px: np.ndarray,
    y_min_mm: np.ndarray,
    y_max_mm: np.ndarray,
    ball_config_path: Path,
    rod_config_path: Path,
) -> None:
    """
    Save scaling factors as separate NumPy arrays and metadata.
    """

    arrays_dir = (
        output_dir
        / "arrays"
    )

    arrays_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Ball scaling
    # ---------------------------------------------------------

    np.save(
        arrays_dir
        / "o_x_px_ball.npy",
        np.asarray(
            ball_scaling[
                "o_x_px_ball"
            ],
            dtype=np.float64,
        ),
    )

    np.save(
        arrays_dir
        / "o_y_px_ball.npy",
        np.asarray(
            ball_scaling[
                "o_y_px_ball"
            ],
            dtype=np.float64,
        ),
    )

    np.save(
        arrays_dir
        / "k_x_mm_per_px_ball.npy",
        np.asarray(
            ball_scaling[
                "k_x_mm_per_px_ball"
            ],
            dtype=np.float64,
        ),
    )

    np.save(
        arrays_dir
        / "k_y_mm_per_px_ball.npy",
        np.asarray(
            ball_scaling[
                "k_y_mm_per_px_ball"
            ],
            dtype=np.float64,
        ),
    )

    # ---------------------------------------------------------
    # Rod scaling
    # ---------------------------------------------------------

    np.save(
        arrays_dir
        / "o_y_px_rods.npy",
        rod_scaling[
            "o_y_px_rods"
        ],
    )

    np.save(
        arrays_dir
        / "k_y_mm_per_px_rods.npy",
        rod_scaling[
            "k_y_mm_per_px_rods"
        ],
    )

    np.save(
        arrays_dir
        / "rod_names.npy",
        np.asarray(
            ROD_NAMES,
            dtype=np.str_,
        ),
    )

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    metadata = {
        "world_scaling_id":
            world_scaling_id,

        "ball_calib_id":
            ball_calib_id,

        "rod_calib_id":
            rod_calib_id,

        "ball_config":
            str(
                ball_config_path.resolve()
            ),

        "rod_config":
            str(
                rod_config_path.resolve()
            ),

        "ball": {
            "point_order":
                list(
                    BALL_POINT_ORDER
                ),

            "reference_points_px":
                ball_points_px.tolist(),

            "reference_points_mm":
                ball_points_mm.tolist(),

            "o_x_px_ball":
                float(
                    ball_scaling[
                        "o_x_px_ball"
                    ]
                ),

            "o_y_px_ball":
                float(
                    ball_scaling[
                        "o_y_px_ball"
                    ]
                ),

            "k_x_mm_per_px_ball":
                float(
                    ball_scaling[
                        "k_x_mm_per_px_ball"
                    ]
                ),

            "k_y_mm_per_px_ball":
                float(
                    ball_scaling[
                        "k_y_mm_per_px_ball"
                    ]
                ),
        },

        "rods": {
            "rod_order":
                list(
                    ROD_NAMES
                ),

            "upper_stop_y_px":
                upper_stop_y_px.tolist(),

            "lower_stop_y_px":
                lower_stop_y_px.tolist(),

            "y_min_mm":
                y_min_mm.tolist(),

            "y_max_mm":
                y_max_mm.tolist(),

            "o_y_px_rods":
                rod_scaling[
                    "o_y_px_rods"
                ].tolist(),

            "k_y_mm_per_px_rods":
                rod_scaling[
                    "k_y_mm_per_px_rods"
                ].tolist(),
        },

        "axis_convention": {
            "image_x":
                "increases from left to right",

            "image_y":
                "increases from top to bottom",

            "world_x":
                "positive towards left side of field",

            "world_y":
                "negative towards upper side of field, "
                "positive towards lower side",
        },
    }

    metadata_path = (
        output_dir
        / "metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def main() -> int:

    root = repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Compute ball and rod pixel-to-millimetre "
            "world-scaling factors."
        )
    )

    parser.add_argument(
        "--ball-config",
        type=Path,
        default=(
            root
            / "configs"
            / "calibration"
            / "calib_ball_config.yaml"
        ),
    )

    parser.add_argument(
        "--rod-config",
        type=Path,
        default=(
            root
            / "configs"
            / "calibration"
            / "calib_rods_config.yaml"
        ),
    )

    parser.add_argument(
        "--make-active",
        action="store_true",
    )

    args = parser.parse_args()

    ball_config_path = (
        args.ball_config
        if args.ball_config.is_absolute()
        else root / args.ball_config
    )

    rod_config_path = (
        args.rod_config
        if args.rod_config.is_absolute()
        else root / args.rod_config
    )

    # ---------------------------------------------------------
    # 1. Load calibration measurements
    # ---------------------------------------------------------

    (
        ball_calib_id,
        ball_points_px,
        rod_calib_id,
        upper_stop_y_px,
        lower_stop_y_px,
    ) = load_active_calibrations(
        root
    )

    # ---------------------------------------------------------
    # 2. Load physical reference coordinates
    # ---------------------------------------------------------

    ball_points_mm = (
        load_ball_mm_positions(
            ball_config_path
        )
    )

    (
        y_min_mm,
        y_max_mm,
    ) = load_rod_mm_limits(
        rod_config_path
    )

    # ---------------------------------------------------------
    # 3. Compute scaling
    # ---------------------------------------------------------

    ball_scaling = (
        compute_ball_scaling(
            ball_points_px,
            ball_points_mm,
        )
    )

    rod_scaling = (
        compute_rod_scaling(
            upper_stop_y_px,
            lower_stop_y_px,
            y_min_mm,
            y_max_mm,
        )
    )

    # ---------------------------------------------------------
    # 4. Save
    # ---------------------------------------------------------

    world_scaling_id = (
        create_world_scaling_id()
    )

    output_dir = (
        root
        / "artifacts"
        / "world_scaling"
        / world_scaling_id
    )

    save_world_scaling(
        output_dir,
        world_scaling_id=
            world_scaling_id,
        ball_calib_id=
            ball_calib_id,
        rod_calib_id=
            rod_calib_id,
        ball_scaling=
            ball_scaling,
        rod_scaling=
            rod_scaling,
        ball_points_px=
            ball_points_px,
        ball_points_mm=
            ball_points_mm,
        upper_stop_y_px=
            upper_stop_y_px,
        lower_stop_y_px=
            lower_stop_y_px,
        y_min_mm=
            y_min_mm,
        y_max_mm=
            y_max_mm,
        ball_config_path=
            ball_config_path,
        rod_config_path=
            rod_config_path,
    )

    # ---------------------------------------------------------
    # 5. Optional active pointer
    # ---------------------------------------------------------

    if args.make_active:

        write_active_calibration_pointer(
            world_scaling_id=
                world_scaling_id
        )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print()
    print(
        f"World scaling: {world_scaling_id}"
    )

    print()
    print("BALL")
    print(
        "  o_x_px_ball           = "
        f"{ball_scaling['o_x_px_ball']:.6f}"
    )
    print(
        "  o_y_px_ball           = "
        f"{ball_scaling['o_y_px_ball']:.6f}"
    )
    print(
        "  k_x_mm_per_px_ball    = "
        f"{ball_scaling['k_x_mm_per_px_ball']:.9f}"
    )
    print(
        "  k_y_mm_per_px_ball    = "
        f"{ball_scaling['k_y_mm_per_px_ball']:.9f}"
    )

    print()
    print("RODS")

    for (
        rod_name,
        offset,
        scale,
    ) in zip(
        ROD_NAMES,
        rod_scaling[
            "o_y_px_rods"
        ],
        rod_scaling[
            "k_y_mm_per_px_rods"
        ],
    ):
        print(
            f"  {rod_name:8s}: "
            f"o_y = {offset:9.4f} px | "
            f"k_y = {scale:.9f} mm/px"
        )

    print()
    print(
        f"Saved to: {output_dir}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )