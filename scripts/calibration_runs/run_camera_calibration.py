"""
Perform the interactive geometric camera-image calibration.

By default, one frame is captured from the Basler camera configured through the active acquisition configuration. Alternatively, an existing calibration image can be supplied.

The calibration:
1. loads intrinsic camera parameters from YAML,
2. obtains one calibration image,
3. performs the interactive image calibration,
4. stores visual validation images,
5. stores all numerical calibration arrays,
6. stores descriptive calibration metadata.

The resulting calibration can optionally be registered as the active camera
calibration.
"""

# =============================================================================
# Example commands
# =============================================================================
#
# Run from the repository root:
#
# Capture one frame from the configured Basler camera and create a new camera calibration using the default calibration configuration:
#   python .\scripts\calibration_runs\run_camera_calibration.py
#
# Capture one frame and immediately register the resulting calibration as the active camera calibration:
#   python .\scripts\calibration_runs\run_camera_calibration.py --make-active
#
# Use an existing calibration image instead of capturing a new camera frame:
#   python .\scripts\calibration_runs\run_camera_calibration.py --image path\to\calibration_image.png
#
# Use an explicit calibration ID:
#   python .\scripts\calibration_runs\run_camera_calibration.py --calib-id calib_2026-09-10T08-30-00_camera
#
# Use a different camera-calibration YAML file:
#   python .\scripts\calibration_runs\run_camera_calibration.py --config configs\calibration\camera_calibration.yaml
#
# Combine an existing image, explicit calibration ID, and active-pointer update:
#   python .\scripts\calibration_runs\run_camera_calibration.py --image path\to\calibration_image.png --calib-id calib_2026-09-10T08-30-00_camera --make-active
#
# If --image is omitted, one frame is captured using the active acquisition configuration. If --config is omitted, the script uses:
#   configs\calibration\camera_calibration.yaml
#
# =============================================================================

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
import yaml
from zoneinfo import ZoneInfo

from src.foosball_skill_sequencing.calibration.camera_calibration import (
    calibrate_camera_image,
)

from src.foosball_skill_sequencing.utilities.registry import (
    write_active_calibration_pointer,
)


def repo_root() -> Path:
    """Return the repository root directory."""

    return Path(__file__).resolve().parents[2]


def create_calibration_id() -> str:
    """
    Create a timestamp-based camera calibration identifier.
    The identifier timestamp is generated using the Europe/Berlin timezone.

    :return str: Calibration identifier following the ``calib_YYYY-MM-DDTHH-MM-SS_camera`` naming scheme.
    """
    timestamp = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%Y-%m-%dT%H-%M-%S")

    return f"calib_{timestamp}_camera"


def load_config(
    path: Path,
) -> dict:
    """
    Load camera-calibration parameters from a YAML file.

    :param path: Path to the camera-calibration configuration file.

    :return dict: Parsed calibration configuration.
    """
    if not path.exists():
        raise FileNotFoundError(f"Calibration config not found: {path}")

    with path.open("r",encoding="utf-8",) as file: config = yaml.safe_load(file)

    if not isinstance(config,dict,):
        raise ValueError("Calibration config must contain a YAML mapping.")

    return config


def capture_camera_frame(
    root: Path,
) -> tuple[np.ndarray, dict]:
    """
    Capture exactly one frame using the active acquisition configuration.

    :param root: Repository root directory.

    :return tuple[np.ndarray, dict]: Captured raw camera frame and source metadata containing the camera hardware timestamp.
    """

    from src.foosball_skill_sequencing.dataset_acquisition.recording_setup.camera_config import (
        resolve_active_acquisition,
    )

    from src.foosball_skill_sequencing.dataset_acquisition.basler_camera_setup.basler_device import (
        BaslerDevice,
    )

    acquisition = (resolve_active_acquisition(root))
    camera = BaslerDevice(acquisition.basler_cfg)
    camera.open()

    try:
        camera.start_grabbing()
        frame_iterator = (camera.iter_frames())
        frame, timestamp_camera_ns = (next(frame_iterator))

    finally:
        try:
            camera.stop_grabbing()
        finally:
            camera.close()

    metadata = {
        "source": "camera",
        "timestamp_camera_ns": int(timestamp_camera_ns),
    }

    return frame,metadata


def save_image(
    path: Path,
    image: np.ndarray,
) -> None:
    """
    Save an image and raise an error if writing fails.

    :param path: Target image path.
    :param image: Image array to save.
    """
    path.parent.mkdir(parents=True,exist_ok=True,)
    success = cv2.imwrite(str(path),image,)

    if not success:
        raise IOError(f"Could not write image: {path}")


def save_calibration(
    output_dir: Path,
    result: dict,
    *,
    calib_id: str,
    config_path: Path,
    source_metadata: dict,
) -> None:
    """
    Persist camera-calibration artifacts required for runtime use and provenance.

    Visual validation images, numerical calibration arrays, and descriptive metadata are stored in separate artifact locations.

    :param output_dir: Target calibration artifact directory.
    :param result: Calibration results returned by ``calibrate_camera_image``.
    :param calib_id: Camera calibration identifier.
    :param config_path: Calibration configuration used for this run.
    :param source_metadata: Metadata describing the source calibration image.
    """
    images_dir = (output_dir / "images")
    arrays_dir = (output_dir / "arrays")

    images_dir.mkdir(parents=True,exist_ok=True,)
    arrays_dir.mkdir(parents=True,exist_ok=True,)

    # Store images for visual validation of the calibration result.
    save_image(images_dir / "base_raw.png",result["raw_image"],)
    save_image(images_dir / "base_undistorted.png",result["undistorted_image_annotated"],)
    save_image(images_dir / "base_calibrated.png",result["calibrated_image_annotated"],)

    # Store numerical calibration parameters required for later processing.
    np.save(arrays_dir / "intrinsics_mtx.npy",result["camera_matrix"],)
    np.save(arrays_dir / "dist.npy",result["distortion"],)
    np.save(arrays_dir / "camera_mtx.npy",result["new_camera_matrix"],)
    np.save(arrays_dir / "homography_H.npy",result["homography"],)
    np.save(arrays_dir / "homography_source_points.npy",result["homography_source_points"],)
    np.save(arrays_dir / "homography_destination_points.npy",result["homography_destination_points"],)
    np.save(arrays_dir / "combined_map.npy",result["combined_map"],)
    np.save(arrays_dir / "x_lines.npy",result["x_lines"],)

    # Store human-readable calibration provenance and selected geometry.
    roi = result["roi"]

    metadata = {
        "calib_id": calib_id,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_file": str(config_path.resolve()),
        "source": source_metadata,
        "image_shape_hw": list(result["raw_image"].shape[:2]),
        "roi": {
            "x": int(roi[0]),
            "y": int(roi[1]),
            "width": int(roi[2]),
            "height": int(roi[3]),
        },
        "x_lines": [int(value) for value in result["x_lines"]],
        "homography_source_points":result["homography_source_points"].tolist(),
        "homography_destination_points":result["homography_destination_points"].tolist(),
    }

    metadata_path = (output_dir / "metadata.json")
    metadata_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False,),encoding="utf-8",)


def main() -> int:
    """Run the interactive camera-calibration workflow."""

    root = repo_root()

    parser = argparse.ArgumentParser(description="Interactive calibration of the foosball camera image.")

    parser.add_argument("--config", type=Path, default=(root / "configs" / "calibration" / "camera_calibration.yaml"), help="Camera calibration YAML file.", )
    parser.add_argument("--image", type=Path, default=None, help="Optional calibration image. If omitted, one frame is captured from the camera.", )
    parser.add_argument("--calib-id",type=str,default=None,)
    parser.add_argument("--make-active", action="store_true", help="Set the resulting calibration as active camera calibration.", )

    args = parser.parse_args()

    # Resolve and load the camera-calibration configuration.
    config_path = (args.config if args.config.is_absolute() else root / args.config)

    config = load_config(config_path)

    intrinsics = (config["intrinsics"])

    camera_matrix = np.asarray(intrinsics["camera_matrix"],dtype=np.float64,)

    distortion = np.asarray(intrinsics["distortion"],dtype=np.float64,)

    if camera_matrix.shape != (3, 3):
        raise ValueError("intrinsics.camera_matrix must have shape (3, 3).")

    # Obtain the calibration image either from disk or directly from the camera.
    if args.image is not None:
        image_path = (args.image if args.image.is_absolute() else root / args.image)

        raw_image = cv2.imread(str(image_path),cv2.IMREAD_UNCHANGED,)

        if raw_image is None:
            raise FileNotFoundError(f"Could not read calibration image: {image_path}")

        source_metadata = {
            "source": "image",
            "path": str(image_path.resolve()),
        }
    else:
        raw_image,source_metadata, = capture_camera_frame(root)

    # Perform the interactive geometric camera-image calibration.
    result = calibrate_camera_image(raw_image,
                                    camera_matrix,
                                    distortion,
                                    n_lines=int(config.get("n_lines",5,)),
                                    display_scale=float(config.get("display_scale",0.75,)),
                                    display_gamma=float(config.get("display_gamma",0.30,)),
    )

    # Generate or use the requested camera calibration identifier.
    calib_id = (args.calib_id or create_calibration_id())

    output_dir = (root / "artifacts" / "calibrations" / calib_id)

    # Persist visual, numerical, and provenance artifacts.
    save_calibration(
        output_dir,
        result,
        calib_id=calib_id,
        config_path=config_path,
        source_metadata=source_metadata,
    )

    # Optionally register the resulting camera calibration as active.
    if args.make_active:
        pointer_path = (write_active_calibration_pointer(camera_calib_id=calib_id))

        print("Active camera calibration:",pointer_path,)

    # Print a compact calibration summary.
    print()
    print(f"Calibration ID: {calib_id}")
    print(f"Artifacts:      {output_dir}")
    print("x_lines:       ",result["x_lines"].tolist(),)

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )