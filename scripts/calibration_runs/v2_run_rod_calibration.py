"""
Interactive rod calibration.

Two camera images are acquired sequentially:

1. all four relevant rods at the UPPER mechanical stop,
2. all four relevant rods at the LOWER mechanical stop.

The user explicitly confirms each configuration by pressing ENTER.

The first x-line from camera calibration is ignored. Therefore only

    x_lines[1:5]

are used for rod calibration.

Pixel-to-millimetre conversion is performed separately during
world scaling.
"""

from __future__ import annotations

import argparse
import json

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from zoneinfo import ZoneInfo

from src.foosball_skill_sequencing.common.registry import (
    read_active_calibration_pointer,
    write_active_calibration_pointer,
)

from src.foosball_skill_sequencing.v2_dataset_acquisition.recording_setup.camera_config import (
    resolve_active_acquisition,
)

from src.foosball_skill_sequencing.v2_dataset_acquisition.basler_camera_setup.basler_device import (
    BaslerDevice,
)

from src.foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.translation_rotation.algorithms_transl_rot import (
    QcCvParams,
)

from src.foosball_skill_sequencing.v2_calibration.rod_calibration import (
    calibrate_rods,
)


def repo_root() -> Path:
    """Return repository root."""

    return Path(__file__).resolve().parents[2]


def create_calibration_id() -> str:
    """Create a unique rod-calibration identifier."""

    timestamp = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime(
        "%Y-%m-%dT%H-%M-%S"
    )

    return (
        f"calib_{timestamp}_rods"
    )


def load_yaml(
    path: Path,
) -> dict:
    """Load one YAML file."""

    if not path.exists():
        raise FileNotFoundError(
            f"Config file not found: {path}"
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


def load_cv_parameters(
    config_path: Path,
) -> tuple[
    np.ndarray,
    int,
    QcCvParams,
]:
    """
    Load the parameters required by the rod CV algorithm.
    """

    config = load_yaml(
        config_path
    )

    ref_marker = np.asarray(
        config["ref_marker"],
        dtype=np.float32,
    )

    line_width = int(
        config["line_width"]
    )

    # The current YAML still uses three historical parameter names.
    # They are translated explicitly here.
    params = QcCvParams(
        o_c=float(
            config["o_c"]
        ),

        n_b=int(
            config["n_b"]
        ),

        n_ph=int(
            config["n_ph"]
        ),

        s_m=float(
            config["s_m_all"]
        ),

        o_m_list_mid=np.asarray(
            config["o_m_list_mid"],
            dtype=np.float32,
        ),

        d_y_phase=int(
            config[
                "d_y_phasenmessung"
            ]
        ),

        d_x_phase=int(
            config[
                "d_x_phasenmessung"
            ]
        ),

        T_s_1=float(
            config["T_s_1"]
        ),
    )

    return (
        ref_marker,
        line_width,
        params,
    )


def load_active_camera_calibration(
    root: Path,
) -> tuple[
    np.ndarray,
    np.ndarray,
    str,
]:
    """
    Load combined_map and x_lines from the active camera calibration.
    """

    pointer = (
        read_active_calibration_pointer()
    )

    if (
        pointer is None
        or pointer.camera_calib_id is None
    ):
        raise RuntimeError(
            "No active camera calibration is defined."
        )

    camera_calib_id = (
        pointer.camera_calib_id
    )

    arrays_dir = (
        root
        / "artifacts"
        / "calibrations"
        / camera_calib_id
        / "arrays"
    )

    combined_map_path = (
        arrays_dir
        / "combined_map.npy"
    )

    x_lines_path = (
        arrays_dir
        / "x_lines.npy"
    )

    if not combined_map_path.exists():
        raise FileNotFoundError(
            f"Missing combined_map.npy:\n"
            f"{combined_map_path}"
        )

    if not x_lines_path.exists():
        raise FileNotFoundError(
            f"Missing x_lines.npy:\n"
            f"{x_lines_path}"
        )

    combined_map = np.load(
        combined_map_path
    )

    x_lines = np.load(
        x_lines_path
    )

    return (
        combined_map,
        x_lines,
        camera_calib_id,
    )


def capture_one_frame(
    camera: BaslerDevice,
) -> tuple[
    np.ndarray,
    int,
]:
    """
    Start acquisition, retrieve one fresh frame and stop acquisition.
    """

    camera.start_grabbing()

    try:

        frame, timestamp_ns = next(
            camera.iter_frames()
        )

    finally:

        camera.stop_grabbing()

    return (
        frame,
        int(timestamp_ns),
    )


def capture_calibration_images(
    root: Path,
) -> tuple[
    np.ndarray,
    int,
    np.ndarray,
    int,
]:
    """
    Acquire the upper- and lower-stop calibration images.

    Each image is acquired only after explicit ENTER confirmation.
    """

    acquisition = (
        resolve_active_acquisition(
            root
        )
    )

    camera = BaslerDevice(
        acquisition.basler_cfg
    )

    camera.open()

    try:

        # -----------------------------------------------------
        # Image 1: upper stop
        # -----------------------------------------------------

        print()
        print("=" * 70)
        print("ROD CALIBRATION - IMAGE 1/2")
        print("=" * 70)
        print()
        print(
            "Move ALL FOUR calibrated rods to the UPPER mechanical stop."
        )
        print(
            "Clamp the calibration cube between the rods "
            "and the corresponding stop side."
        )
        print()
        input(
            "Press ENTER when the rods are positioned correctly..."
        )

        upper_raw, upper_timestamp_ns = (
            capture_one_frame(
                camera
            )
        )

        print(
            "Upper-stop image captured."
        )

        # -----------------------------------------------------
        # Image 2: lower stop
        # -----------------------------------------------------

        print()
        print("=" * 70)
        print("ROD CALIBRATION - IMAGE 2/2")
        print("=" * 70)
        print()
        print(
            "Move ALL FOUR calibrated rods to the LOWER mechanical stop."
        )
        print(
            "Move the calibration cube to the opposite side "
            "and clamp it between the rods and the stop."
        )
        print()
        input(
            "Press ENTER when the rods are positioned correctly..."
        )

        lower_raw, lower_timestamp_ns = (
            capture_one_frame(
                camera
            )
        )

        print(
            "Lower-stop image captured."
        )

    finally:

        camera.close()

    return (
        upper_raw,
        upper_timestamp_ns,
        lower_raw,
        lower_timestamp_ns,
    )


def to_gray(
    image: np.ndarray,
) -> np.ndarray:
    """Convert an image to grayscale if required."""

    if image.ndim == 2:
        return np.ascontiguousarray(
            image
        )

    if (
        image.ndim == 3
        and image.shape[2] == 3
    ):
        return np.ascontiguousarray(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY,
            )
        )

    raise ValueError(
        f"Unsupported image shape: {image.shape}"
    )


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
    Save rod-calibration images, numerical arrays and metadata.

    Numerical calibration parameters are stored as separate NumPy arrays.
    The metadata file contains only descriptive and provenance information.
    """

    images_dir = (
        output_dir
        / "images"
    )

    arrays_dir = (
        output_dir
        / "arrays"
    )

    images_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    arrays_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Calibration images
    # ---------------------------------------------------------

    upper_image_path = (
        images_dir
        / "upper_stop.png"
    )

    lower_image_path = (
        images_dir
        / "lower_stop.png"
    )

    if not cv2.imwrite(
        str(upper_image_path),
        upper_image,
    ):
        raise IOError(
            f"Could not save image: {upper_image_path}"
        )

    if not cv2.imwrite(
        str(lower_image_path),
        lower_image,
    ):
        raise IOError(
            f"Could not save image: {lower_image_path}"
        )

    # ---------------------------------------------------------
    # Numerical calibration arrays
    # ---------------------------------------------------------

    np.save(
        arrays_dir
        / "upper_stop_y_px.npy",
        np.asarray(
            result["upper_y_px"],
            dtype=np.float32,
        ),
    )

    np.save(
        arrays_dir
        / "lower_stop_y_px.npy",
        np.asarray(
            result["lower_y_px"],
            dtype=np.float32,
        ),
    )

    np.save(
        arrays_dir
        / "angle_zero_deg.npy",
        np.asarray(
            result["angle_zero_deg"],
            dtype=np.float32,
        ),
    )

    # Optional but useful for later verification:
    np.save(
        arrays_dir
        / "upper_stop_angle_deg.npy",
        np.asarray(
            result["upper_angle_deg"],
            dtype=np.float32,
        ),
    )

    np.save(
        arrays_dir
        / "lower_stop_angle_deg.npy",
        np.asarray(
            result["lower_angle_deg"],
            dtype=np.float32,
        ),
    )

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    metadata = {
        "camera_calib_id":
            camera_calib_id,

        "rod_order":
            result["rod_names"],

        "rod_indices": [
            int(value)
            for value
            in result["rod_indices"]
        ],

        "x_lines_px": [
            float(value)
            for value
            in result["x_lines_px"]
        ],

        "upper_stop_timestamp_camera_ns":
            int(
                upper_timestamp_ns
            ),

        "lower_stop_timestamp_camera_ns":
            int(
                lower_timestamp_ns
            ),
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

    return output_dir


def main() -> int:

    root = repo_root()

    parser = argparse.ArgumentParser(
        description=(
            "Interactive calibration of the "
            "four relevant foosball rods."
        )
    )

    parser.add_argument(
        "--cv-config",
        type=Path,
        default=(
            root
            / "configs"
            / "computer_vision"
            / "cv_config.yaml"
        ),
    )

    parser.add_argument(
        "--calib-id",
        type=str,
        default=None,
    )

    parser.add_argument(
        "--make-active",
        action="store_true",
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # 1. Load camera calibration
    # ---------------------------------------------------------

    (
        combined_map,
        x_lines,
        camera_calib_id,
    ) = load_active_camera_calibration(
        root
    )

    print(
        f"Using camera calibration: {camera_calib_id}"
    )

    print(
        "Rod x-lines used:",
        np.asarray(
            x_lines
        )[1:5].tolist(),
    )

    # ---------------------------------------------------------
    # 2. Load rod-CV parameters
    # ---------------------------------------------------------

    cv_config_path = (
        args.cv_config
        if args.cv_config.is_absolute()
        else root / args.cv_config
    )

    (
        ref_marker,
        line_width,
        params,
    ) = load_cv_parameters(
        cv_config_path
    )

    # ---------------------------------------------------------
    # 3. Acquire two images
    # ---------------------------------------------------------

    (
        upper_raw,
        upper_timestamp_ns,
        lower_raw,
        lower_timestamp_ns,
    ) = capture_calibration_images(
        root
    )

    # ---------------------------------------------------------
    # 4. Apply camera calibration
    # ---------------------------------------------------------

    upper_calibrated = cv2.remap(
        upper_raw,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    lower_calibrated = cv2.remap(
        lower_raw,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    upper_gray = to_gray(
        upper_calibrated
    )

    lower_gray = to_gray(
        lower_calibrated
    )

    # ---------------------------------------------------------
    # 5. Rod calibration
    # ---------------------------------------------------------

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

    # ---------------------------------------------------------
    # 6. Save result
    # ---------------------------------------------------------

    calib_id = (
        args.calib_id
        or create_calibration_id()
    )

    output_dir = (
        root
        / "artifacts"
        / "calibrations"
        / calib_id
    )

    save_rod_calibration(
        output_dir,
        result,
        upper_image=upper_calibrated,
        lower_image=lower_calibrated,
        camera_calib_id=camera_calib_id,
        upper_timestamp_ns=upper_timestamp_ns,
        lower_timestamp_ns=lower_timestamp_ns,
    )


    # ---------------------------------------------------------
    # 7. Optional active pointer
    # ---------------------------------------------------------

    if args.make_active:

        pointer_path = (
            write_active_calibration_pointer(
                rod_calib_id=calib_id
            )
        )

        print()
        print(
            f"Active calibration pointer: {pointer_path}"
        )

    print()
    print(
        f"Rod calibration ID: {calib_id}"
    )

    print(
        # f"Saved:             {output_path}"
        f"Saved:             {output_dir}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )