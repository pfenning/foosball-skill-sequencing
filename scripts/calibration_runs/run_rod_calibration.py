"""
Perform the interactive calibration of the four relevant foosball rods.

Two camera images are acquired sequentially:

1. all four relevant rods positioned at the upper mechanical stop,
2. all four relevant rods positioned at the lower mechanical stop.

Each configuration is confirmed explicitly by pressing ENTER before the corresponding image is captured.

The first calibrated x-line belongs to the white goalkeeper rod and is not used for rod calibration. Therefore only ``x_lines[1:5]`` are evaluated.

Pixel-to-millimetre conversion is intentionally not performed here. It is handled separately during world-scaling calibration.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root:
#
# Perform a rod calibration using the currently active camera calibration, the active acquisition camera configuration, and the default CV config:
#
#   python .\scripts\calibration_runs\run_rod_calibration.py
#
# Perform the calibration and immediately register the result as the active rod calibration:
#   python .\scripts\calibration_runs\run_rod_calibration.py --make-active
#
# Use an explicit rod calibration ID:
#   python .\scripts\calibration_runs\run_rod_calibration.py --calib-id calib_2026-09-10T08-30-00_rods
#
# Use a different computer-vision configuration:
#   python .\scripts\calibration_runs\run_rod_calibration.py --cv-config configs\computer_vision\cv_config.yaml
#
# Combine an explicit calibration ID, custom CV configuration, and active pointer update:#
#   python .\scripts\calibration_runs\run_rod_calibration.py --cv-config configs\computer_vision\cv_config.yaml --calib-id calib_2026-09-10T08-30-00_rods --make-active
#
# Requirements:
# - an active camera calibration must already exist,
# - the configured Basler camera must be available,
# - all four relevant rods must be positioned manually at both mechanical
#   stops when prompted.
#
# If --cv-config is omitted, the script uses:#
#   configs\computer_vision\cv_config.yaml
#
# =============================================================================

import argparse
import json

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from zoneinfo import ZoneInfo

from src.foosball_skill_sequencing.utilities.registry import (
    read_active_calibration_pointer,
    write_active_calibration_pointer,
)

from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.camera_config import (
    resolve_active_acquisition,
)

from src.foosball_skill_sequencing.dataset_acquisition.basler_camera_setup.basler_device import (
    BaslerDevice,
)

from src.foosball_skill_sequencing.image_detection.utilities.algorithms_transl_rot import (
    QcCvParams,
)

from src.foosball_skill_sequencing.calibration.rod_calibration import (
    calibrate_rods,
)


def repo_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[2]


def create_calibration_id() -> str:
    """
    Create a timestamp-based rod calibration identifier.
    The timestamp is generated using the Europe/Berlin timezone.

    :return str: Calibration identifier following the ``calib_YYYY-MM-DDTHH-MM-SS_rods`` naming scheme.
    """

    timestamp = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%dT%H-%M-%S")

    return f"calib_{timestamp}_rods"


def load_yaml(
    path: Path,
) -> dict:
    """
    Load and validate a YAML configuration file.

    :param path: Path to the YAML file.

    :return dict: Parsed YAML mapping.
    """

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r",encoding="utf-8",) as file: data = yaml.safe_load(file)

    if not isinstance(data,dict,):
        raise ValueError(f"Expected YAML mapping in {path}")

    return data


def load_cv_parameters(
    config_path: Path,
) -> tuple[
    np.ndarray,
    int,
    QcCvParams,
]:
    """
    Load the parameters required by the rod-state estimation algorithm.

    :param config_path: Path to the computer-vision configuration file.

    :return tuple[np.ndarray, int, QcCvParams]: Reference marker, evaluation-line width, and rod CV parameters.
    """

    config = load_yaml(config_path)

    ref_marker = np.asarray(config["ref_marker"],dtype=np.float32,)
    line_width = int(config["line_width"])

    # Translate the historical YAML parameter names into the current
    # QcCvParams field names.
    params = QcCvParams(o_c=float(config["o_c"]),
                        n_b=int(config["n_b"]),
                        n_ph=int(config["n_ph"]),
                        s_m=float(config["s_m_all"]),
                        o_m_list_mid=np.asarray(config["o_m_list_mid"],
                                                dtype=np.float32,),
                        d_y_phase=int(config["d_y_phasenmessung"]),
                        d_x_phase=int(config["d_x_phasenmessung"]),
                        T_s_1=float(config["T_s_1"]),)

    return ref_marker,line_width,params,


def load_active_camera_calibration(
    root: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    str,
]:
    """
    Load geometric calibration artifacts from the active camera calibration.

    :param root: Repository root directory.

    :return tuple[np.ndarray, np.ndarray, str]: Combined remapping map, calibrated rod x-lines, and active camera calibration identifier.
    """
    pointer = (read_active_calibration_pointer())

    if pointer is None or pointer.camera_calib_id is None:
        raise RuntimeError("No active camera calibration is defined.")

    camera_calib_id = pointer.camera_calib_id
    arrays_dir = (root / "artifacts" / "calibrations" / camera_calib_id / "arrays" )
    combined_map_path = (arrays_dir / "combined_map.npy")
    x_lines_path = (arrays_dir / "x_lines.npy")

    if not combined_map_path.exists():
        raise FileNotFoundError(f"Missing combined_map.npy:\n{combined_map_path}")

    if not x_lines_path.exists():
        raise FileNotFoundError(f"Missing x_lines.npy:\n{x_lines_path}")

    combined_map = np.load(combined_map_path)
    x_lines = np.load(x_lines_path)

    return combined_map,x_lines,camera_calib_id,


def capture_one_frame(
    camera: BaslerDevice,
) -> tuple[
    np.ndarray,
    int,
]:
    """
    Capture exactly one fresh frame from an open Basler camera.
    Acquisition is started immediately before frame retrieval and stopped directly afterwards.

    :param camera: Open Basler camera device.

    :return tuple[np.ndarray, int]: Captured raw frame and camera hardware timestamp.
    """
    camera.start_grabbing()

    try:
        frame, timestamp_ns = next(camera.iter_frames())
    finally:
        camera.stop_grabbing()
    return frame,int(timestamp_ns),


def capture_calibration_images(
    root: Path,
) -> tuple[
    np.ndarray,
    int,
    np.ndarray,
    int,
]:
    """
    Acquire calibration images at both rod mechanical stops.
    The upper-stop and lower-stop configurations are each confirmed explicitly by the user before a fresh camera frame is captured.

    :param root: Repository root directory.

    :return tuple[np.ndarray, int, np.ndarray, int]: Upper-stop image and timestamp followed by lower-stop image and
        timestamp.
    """
    acquisition = (resolve_active_acquisition(root))

    camera = BaslerDevice(acquisition.basler_cfg)
    camera.open()

    try:
        # Acquire the first calibration image with all relevant rods at the upper mechanical stop.
        print()
        print("=" * 70)
        print("ROD CALIBRATION - IMAGE 1/2")
        print("=" * 70)
        print()
        print("Move ALL FOUR calibrated rods to the UPPER mechanical stop.")
        print("Clamp the calibration cube between the rods and the corresponding stop side.")
        print()
        input("Press ENTER when the rods are positioned correctly...")

        upper_raw, upper_timestamp_ns = (capture_one_frame(camera))

        print("Upper-stop image captured.")

        # Acquire the second calibration image with all relevant rods at the lower mechanical stop.
        print()
        print("=" * 70)
        print("ROD CALIBRATION - IMAGE 2/2")
        print("=" * 70)
        print()
        print("Move ALL FOUR calibrated rods to the LOWER mechanical stop.")
        print("Move the calibration cube to the opposite side and clamp it between the rods and the stop.")
        print()
        input("Press ENTER when the rods are positioned correctly...")

        lower_raw, lower_timestamp_ns = (capture_one_frame(camera))

        print("Lower-stop image captured.")

    finally:
        camera.close()

    return upper_raw,upper_timestamp_ns,lower_raw,lower_timestamp_ns,


def to_gray(
    image: np.ndarray,
) -> np.ndarray:
    """
    Return a contiguous grayscale representation of an image.
    Two-dimensional images are preserved directly. Three-channel BGR images are converted to grayscale.

    :param image: Input image.

    :return np.ndarray: Contiguous grayscale image.
    """
    if image.ndim == 2:
        return np.ascontiguousarray(image)

    if image.ndim == 3 and image.shape[2] == 3:
        return np.ascontiguousarray(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY,))

    raise ValueError(f"Unsupported image shape: {image.shape}")


def save_rod_calibration(
    output_dir: Path,
    result: dict,
    *,
    upper_image: np.ndarray,
    lower_image: np.ndarray,
    camera_calib_id: str,
    upper_timestamp_ns: int,
    lower_timestamp_ns: int,
) -> Path:
    """
    Persist rod-calibration images, numerical arrays, and provenance metadata.

    Numerical calibration results are stored separately as NumPy arrays. ``metadata.json`` contains descriptive information, rod ordering, x-line
    positions, and camera timestamps.

    :param output_dir: Target calibration artifact directory.
    :param result: Rod-calibration results.
    :param upper_image: Geometrically calibrated upper-stop image.
    :param lower_image: Geometrically calibrated lower-stop image.
    :param camera_calib_id: Identifier of the camera calibration used for remapping.
    :param upper_timestamp_ns: Camera timestamp of the upper-stop image.
    :param lower_timestamp_ns: Camera timestamp of the lower-stop image.

    :return Path: Rod calibration artifact directory.
    """
    images_dir = (output_dir / "images")
    arrays_dir = (output_dir / "arrays")

    images_dir.mkdir(parents=True,exist_ok=True,)
    arrays_dir.mkdir(parents=True,exist_ok=True,)

    # Store both geometrically calibrated stop images for visual verification.
    upper_image_path = (images_dir / "upper_stop.png")
    lower_image_path = (images_dir / "lower_stop.png")

    if not cv2.imwrite(str(upper_image_path),upper_image,):
        raise IOError(f"Could not save image: {upper_image_path}")

    if not cv2.imwrite(str(lower_image_path),lower_image,):
        raise IOError(f"Could not save image: {lower_image_path}")

    # Store the numerical rod-calibration results.
    np.save(arrays_dir / "upper_stop_y_px.npy", np.asarray(result["upper_y_px"],dtype=np.float32,),)
    np.save(arrays_dir / "lower_stop_y_px.npy", np.asarray(result["lower_y_px"],dtype=np.float32,),)
    np.save(arrays_dir / "angle_zero_deg.npy", np.asarray(result["angle_zero_deg"],dtype=np.float32,),)

    # Store the measured stop angles for later calibration verification.
    np.save(arrays_dir / "upper_stop_angle_deg.npy",np.asarray(result["upper_angle_deg"],dtype=np.float32,),)
    np.save(arrays_dir / "lower_stop_angle_deg.npy",np.asarray(result["lower_angle_deg"],dtype=np.float32,),)

    # Store rod ordering, calibration geometry, and image provenance.
    metadata = {
        "camera_calib_id": camera_calib_id,
        "rod_order":result["rod_names"],
        "rod_indices": [int(value) for value in result["rod_indices"]],
        "x_lines_px": [float(value) for value in result["x_lines_px"]],
        "upper_stop_timestamp_camera_ns":int(upper_timestamp_ns),
        "lower_stop_timestamp_camera_ns":int(lower_timestamp_ns),
    }
    metadata_path = (output_dir / "metadata.json")
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False,),encoding="utf-8",)

    return output_dir


def main() -> int:
    """Run the complete interactive rod-calibration workflow."""

    root = repo_root()

    parser = argparse.ArgumentParser(description="Interactive calibration of the four relevant foosball rods.")

    parser.add_argument("--cv-config",type=Path,default=(root/ "configs"/ "computer_vision"/ "cv_config.yaml"),)
    parser.add_argument("--calib-id",type=str,default=None,)
    parser.add_argument("--make-active",action="store_true",)

    args = parser.parse_args()

    # Load the currently active geometric camera calibration.
    combined_map,x_lines,camera_calib_id, = load_active_camera_calibration(root)

    print(f"Using camera calibration: {camera_calib_id}")
    print("Rod x-lines used:",np.asarray(x_lines)[1:5].tolist(),)

    # Load the parameters required by the rod CV algorithm.
    cv_config_path = (args.cv_config if args.cv_config.is_absolute() else root / args.cv_config)

    ref_marker,line_width,params, = load_cv_parameters(cv_config_path)

    # Acquire the upper-stop and lower-stop calibration images.
    upper_raw,upper_timestamp_ns,lower_raw,lower_timestamp_ns, = capture_calibration_images(root)

    # Apply the active geometric camera calibration to both images.
    upper_calibrated = cv2.remap(upper_raw,combined_map,None,cv2.INTER_LINEAR,)
    lower_calibrated = cv2.remap(lower_raw,combined_map,None,cv2.INTER_LINEAR,)

    upper_gray = to_gray(upper_calibrated)
    lower_gray = to_gray(lower_calibrated)

    # Determine rod translation limits and angular zero positions.
    print()
    print("Calculating rod calibration...")
    print()

    result = calibrate_rods(
        upper_gray,
        lower_gray,
        x_lines_all=x_lines,
        line_width=line_width,
        ref_marker=ref_marker,
        params=params,
    )

    # Generate or use the requested rod calibration identifier.
    calib_id = args.calib_idor or create_calibration_id()

    output_dir = (root / "artifacts" / "calibrations" / calib_id)

    # Persist calibration images, numerical results, and provenance metadata.
    save_rod_calibration(
        output_dir,
        result,
        upper_image=upper_calibrated,
        lower_image=lower_calibrated,
        camera_calib_id=camera_calib_id,
        upper_timestamp_ns=upper_timestamp_ns,
        lower_timestamp_ns=lower_timestamp_ns,
    )


    # Optionally register the resulting rod calibration as active.
    if args.make_active:
        pointer_path = (write_active_calibration_pointer(rod_calib_id=calib_id))

        print()
        print(f"Active calibration pointer: {pointer_path}")

    # Print a compact calibration summary.
    print()
    print(f"Rod calibration ID: {calib_id}")

    print(
        # Legacy output variable retained for reference.
        # f"Saved:             {output_path}"
        f"Saved:             {output_dir}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )