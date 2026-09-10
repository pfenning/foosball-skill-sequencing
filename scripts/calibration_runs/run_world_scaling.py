"""
Compute pixel-to-millimetre scaling factors for ball and rod coordinates.

The world-scaling step combines:

Active ball calibration:
    arrays/ball_points_px.npy

Active rod calibration:
    arrays/upper_stop_y_px.npy
    arrays/lower_stop_y_px.npy

Physical reference coordinates:
    configs/calibration/calib_ball_config.yaml
    configs/calibration/calib_rods_config.yaml

The resulting scaling factors are stored as separate NumPy arrays together
with one metadata file containing calibration provenance, reference values,
and coordinate-system conventions.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root:
#
# Compute a new world scaling from the currently active ball and rod calibrations using the default physical-reference configurations:
#   python .\scripts\calibration_runs\run_world_scaling.py
#
# Compute the world scaling and immediately register it as the active world-scaling calibration:#
#   python .\scripts\calibration_runs\run_world_scaling.py --make-active
#
# Use a different ball-reference configuration:
#   python .\scripts\calibration_runs\run_world_scaling.py --ball-config configs\calibration\calib_ball_config.yaml
#
# Use a different rod-reference configuration:#
#   python .\scripts\calibration_runs\run_world_scaling.py --rod-config configs\calibration\calib_rods_config.yaml
#
# Use explicit ball and rod reference configurations and register the resulting scaling as active:#
#   python .\scripts\calibration_runs\run_world_scaling.py --ball-config configs\calibration\calib_ball_config.yaml --rod-config configs\calibration\calib_rods_config.yaml --make-active
#
# Requirements:
# - an active ball calibration must already exist,
# - an active rod calibration must already exist,
# - the configured physical reference coordinates must correspond to the calibration geometry used during data acquisition.
#
# If no explicit configuration paths are supplied, the script uses:
#   configs\calibration\calib_ball_config.yaml
#   configs\calibration\calib_rods_config.yaml
#
# =============================================================================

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

from src.foosball_skill_sequencing.calibration.world_scaling import (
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


# Rod identifiers currently used in calib_rods_config.yaml.
ROD_CONFIG_KEYS = (
    "bar_3",
    "bar_5",
    "bar_2",
    "bar_1",
)


def repo_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[2]


def create_world_scaling_id() -> str:
    """
    Create a timestamp-based world-scaling identifier.

    The timestamp is generated using the Europe/Berlin timezone.

    :return str: Identifier following the ``world_scaling_YYYY-MM-DD_HH-MM-SS`` naming scheme.
    """
    timestamp = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%dT%H-%M-%S")

    return (f"world_scaling_{timestamp}")


def load_yaml(
    path: Path,
) -> dict:
    """
    Load and validate one YAML configuration file.

    :param path: Path to the YAML configuration file.

    :return dict: Parsed YAML mapping.
    """
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r",encoding="utf-8",) as file:
        data = yaml.safe_load(file)

    if not isinstance(data,dict,):
        raise ValueError(f"Expected YAML mapping in {path}")

    return data


def load_ball_mm_positions(
    config_path: Path,
) -> np.ndarray:
    """
    Load physical ball reference coordinates in the fixed calibration order.

    :param config_path: Path to the ball-reference configuration.

    :return np.ndarray: Physical ball reference coordinates ordered according to ``BALL_POINT_ORDER``.
    """
    config = load_yaml(config_path)

    positions = config.get("ball_mm_positions")

    if not isinstance(positions,dict,):
        raise KeyError("Ball config must contain 'ball_mm_positions'.")

    return np.asarray([positions[name] for name in BALL_POINT_ORDER],dtype=np.float64,)


def load_rod_mm_limits(
    config_path: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
]:
    """
    Load the physical translation limits of the four processed rods.
    The returned array order corresponds to ``ROD_NAMES``.

    :param config_path: Path to the rod-reference configuration.

    :return tuple[np.ndarray, np.ndarray]: Minimum and maximum physical translation limits for all rods.
    """
    config = load_yaml(config_path)

    y_min_mm = []
    y_max_mm = []

    for config_key in ROD_CONFIG_KEYS:
        if config_key not in config:
            raise KeyError(f"Rod config does not contain '{config_key}'.")

        entry = config[config_key]

        y_min_mm.append(float(entry["y_min_mm"]))
        y_max_mm.append(float(entry["y_max_mm"]))

    return (
        np.asarray(y_min_mm,dtype=np.float64,),
        np.asarray(y_max_mm,dtype=np.float64,),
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
    Load the active ball and rod calibration measurements.

    :param root: Repository root directory.

    :return tuple[str, np.ndarray, str, np.ndarray, np.ndarray]: Ball calibration identifier, ball reference points in pixels, rod calibration identifier, upper-stop rod positions in pixels, and lower-stop rod positions in pixels.
    """
    pointer = (read_active_calibration_pointer())

    if pointer is None:
        raise RuntimeError("No active calibration pointer found.")
    if pointer.ball_calib_id is None:
        raise RuntimeError("No active ball calibration is defined.")
    if pointer.rod_calib_id is None:
        raise RuntimeError("No active rod calibration is defined.")

    ball_calib_id = (pointer.ball_calib_id)
    rod_calib_id = (pointer.rod_calib_id)

    ball_points_path = (root / "artifacts" / "calibrations" / ball_calib_id / "arrays" / "ball_points_px.npy" )
    rod_arrays_dir = (root / "artifacts" / "calibrations" / rod_calib_id / "arrays" )

    upper_stop_path = (rod_arrays_dir / "upper_stop_y_px.npy")
    lower_stop_path = (rod_arrays_dir / "lower_stop_y_px.npy")

    for path in ball_points_path,upper_stop_path,lower_stop_path,:
        if not path.exists():
            raise FileNotFoundError(f"Required calibration array not found: {path}")

    ball_points_px = np.load(ball_points_path).astype(np.float64)
    upper_stop_y_px = np.load(upper_stop_path).astype(np.float64)
    lower_stop_y_px = np.load(lower_stop_path).astype(np.float64)

    return ball_calib_id,ball_points_px,rod_calib_id,upper_stop_y_px,lower_stop_y_px,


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
    Persist world-scaling arrays and provenance metadata.

    Ball and rod scaling parameters are stored separately as NumPy arrays.
    The metadata file additionally records the source calibrations, physical reference coordinates, scaling results, and coordinate-system conventions.

    :param output_dir: Target world-scaling artifact directory.
    :param world_scaling_id: World-scaling identifier.
    :param ball_calib_id: Identifier of the ball calibration used.
    :param rod_calib_id: Identifier of the rod calibration used.
    :param ball_scaling: Computed ball scaling parameters.
    :param rod_scaling: Computed rod scaling parameters.
    :param ball_points_px: Ball calibration reference coordinates in pixels.
    :param ball_points_mm: Corresponding physical ball reference coordinates.
    :param upper_stop_y_px: Measured rod positions at the upper mechanical stop.
    :param lower_stop_y_px: Measured rod positions at the lower mechanical stop.
    :param y_min_mm: Physical minimum rod translation limits.
    :param y_max_mm: Physical maximum rod translation limits.
    :param ball_config_path: Ball-reference configuration used for the scaling calculation.
    :param rod_config_path: Rod-reference configuration used for the scaling calculation.
    """
    arrays_dir = (output_dir / "arrays")
    arrays_dir.mkdir(parents=True,exist_ok=True,)

    # Store ball pixel-to-millimetre scaling parameters.
    np.save(arrays_dir / "o_x_px_ball.npy",np.asarray(ball_scaling["o_x_px_ball"],dtype=np.float64,),)
    np.save(arrays_dir / "o_y_px_ball.npy",np.asarray(ball_scaling["o_y_px_ball"],dtype=np.float64,),)
    np.save(arrays_dir / "k_x_mm_per_px_ball.npy",np.asarray(ball_scaling["k_x_mm_per_px_ball"],dtype=np.float64,),)
    np.save(arrays_dir / "k_y_mm_per_px_ball.npy",np.asarray(ball_scaling["k_y_mm_per_px_ball"],dtype=np.float64,),)

    # Store rod translation scaling parameters and canonical rod order.
    np.save(arrays_dir / "o_y_px_rods.npy",rod_scaling["o_y_px_rods"],)
    np.save(arrays_dir / "k_y_mm_per_px_rods.npy",rod_scaling["k_y_mm_per_px_rods"],)
    np.save(arrays_dir / "rod_names.npy",np.asarray(ROD_NAMES,dtype=np.str_,),)

    # Store calibration provenance, reference measurements, and axis conventions in human-readable form.
    metadata = {
        "world_scaling_id": world_scaling_id,
        "ball_calib_id":ball_calib_id,
        "rod_calib_id":rod_calib_id,
        "ball_config":str(ball_config_path.resolve()),
        "rod_config":str(rod_config_path.resolve()),
        "ball": {
            "point_order":list(BALL_POINT_ORDER),
            "reference_points_px":ball_points_px.tolist(),
            "reference_points_mm":ball_points_mm.tolist(),
            "o_x_px_ball":float(ball_scaling["o_x_px_ball"]),
            "o_y_px_ball":float(ball_scaling["o_y_px_ball"]),
            "k_x_mm_per_px_ball":float(ball_scaling["k_x_mm_per_px_ball"]),
            "k_y_mm_per_px_ball":float(ball_scaling["k_y_mm_per_px_ball"]),
        },
        "rods": {
            "rod_order":list(ROD_NAMES),
            "upper_stop_y_px":upper_stop_y_px.tolist(),
            "lower_stop_y_px":lower_stop_y_px.tolist(),
            "y_min_mm":y_min_mm.tolist(),
            "y_max_mm":y_max_mm.tolist(),
            "o_y_px_rods":rod_scaling["o_y_px_rods"].tolist(),
            "k_y_mm_per_px_rods":rod_scaling["k_y_mm_per_px_rods"].tolist(),
        },
        "axis_convention": {
            "image_x":"increases from left to right",
            "image_y":"increases from top to bottom",
            "world_x":"positive towards left side of field",
            "world_y":"negative towards upper side of field, positive towards lower side",
        },
    }

    metadata_path = (output_dir / "metadata.json")
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False,),encoding="utf-8",)


def main() -> int:
    """Run the complete world-scaling calculation workflow."""

    root = repo_root()

    parser = argparse.ArgumentParser(description=("Compute ball and rod pixel-to-millimetre world-scaling factors."))

    parser.add_argument("--ball-config",type=Path,default=(root / "configs" / "calibration" / "calib_ball_config.yaml"))
    parser.add_argument("--rod-config",type=Path,default=(root / "configs" / "calibration" / "calib_rods_config.yaml"),)
    parser.add_argument("--make-active",action="store_true",)

    args = parser.parse_args()

    ball_config_path = (args.ball_config if args.ball_config.is_absolute() else root / args.ball_config)
    rod_config_path = (args.rod_config if args.rod_config.is_absolute() else root / args.rod_config)

    # Load the currently active ball and rod calibration measurements.
    ball_calib_id,ball_points_px,rod_calib_id,upper_stop_y_px,lower_stop_y_px, = load_active_calibrations(root)

    # Load the physical reference coordinates associated with both calibrations.
    ball_points_mm = (load_ball_mm_positions(ball_config_path))

    y_min_mm,y_max_mm, = load_rod_mm_limits(rod_config_path)

    # Compute ball and rod pixel-to-millimetre scaling parameters.
    ball_scaling = (compute_ball_scaling(ball_points_px,ball_points_mm,))
    rod_scaling = (compute_rod_scaling(upper_stop_y_px,lower_stop_y_px,y_min_mm,y_max_mm,))

    # Create the world-scaling artifact directory and persist all results.
    world_scaling_id = (create_world_scaling_id())

    output_dir = (root / "artifacts" / "world_scaling" / world_scaling_id )

    save_world_scaling(output_dir,
                       world_scaling_id=world_scaling_id,
                       ball_calib_id=ball_calib_id,
                       rod_calib_id=rod_calib_id,
                       ball_scaling=ball_scaling,
                       rod_scaling=rod_scaling,
                       ball_points_px=ball_points_px,
                       ball_points_mm=ball_points_mm,
                       upper_stop_y_px=upper_stop_y_px,
                       lower_stop_y_px=lower_stop_y_px,
                       y_min_mm=y_min_mm,
                       y_max_mm=y_max_mm,
                       ball_config_path=ball_config_path,
                       rod_config_path=rod_config_path,
    )

    # Optionally register the resulting world scaling as active.
    if args.make_active:
        write_active_calibration_pointer(world_scaling_id=world_scaling_id)

    # Print a compact summary of the resulting scaling parameters.
    print()
    print(f"World scaling: {world_scaling_id}")

    print()
    print("BALL")
    print("  o_x_px_ball           = {ball_scaling['o_x_px_ball']:.6f}")
    print("  o_y_px_ball           = {ball_scaling['o_y_px_ball']:.6f}")
    print("  k_x_mm_per_px_ball    = {ball_scaling['k_x_mm_per_px_ball']:.9f}")
    print("  k_y_mm_per_px_ball    = {ball_scaling['k_y_mm_per_px_ball']:.9f}")

    print()
    print("RODS")

    for rod_name,offset,scale, in zip(ROD_NAMES,rod_scaling["o_y_px_rods"],rod_scaling["k_y_mm_per_px_rods"],):
        print(f"  {rod_name:8s}: o_y = {offset:9.4f} px | k_y = {scale:.9f} mm/px")

    print()
    print(f"Saved to: {output_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )