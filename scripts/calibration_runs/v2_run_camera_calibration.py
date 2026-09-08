"""
Run the interactive camera image calibration.

By default, one frame is captured from the configured Basler camera.

Alternatively, an existing image can be supplied:

    python scripts/calibration_runs/run_camera_calibration.py \
        --image path/to/image.png

Use --make-active to register the resulting calibration as the current
camera calibration.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
import yaml
from zoneinfo import ZoneInfo

from src.foosball_skill_sequencing.v2_00_calibration.camera_calibration import (
    calibrate_camera_image,
)

from src.foosball_skill_sequencing.utilities.registry import (
    write_active_calibration_pointer,
)


def repo_root() -> Path:
    """Return repository root."""

    return Path(__file__).resolve().parents[2]


def create_calibration_id() -> str:
    """Create a unique UTC-based calibration identifier."""

    timestamp = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime(
        "%Y-%m-%dT%H-%M-%S"
    )

    return (
        f"calib_{timestamp}_camera"
    )


def load_config(
    path: Path,
) -> dict:
    """Load camera calibration parameters from YAML."""

    if not path.exists():
        raise FileNotFoundError(
            f"Calibration config not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(
            file
        )

    if not isinstance(
        config,
        dict,
    ):
        raise ValueError(
            "Calibration config must "
            "contain a YAML mapping."
        )

    return config


def capture_camera_frame(
    root: Path,
) -> tuple[np.ndarray, dict]:
    """
    Capture exactly one image using the acquisition camera configuration.
    """

    from src.foosball_skill_sequencing.v2_01_dataset_acquisition.recording_setup.camera_config import (
        resolve_active_acquisition,
    )

    from src.foosball_skill_sequencing.v2_01_dataset_acquisition.basler_camera_setup.basler_device import (
        BaslerDevice,
    )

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

        camera.start_grabbing()

        frame_iterator = (
            camera.iter_frames()
        )

        frame, timestamp_camera_ns = (
            next(frame_iterator)
        )

    finally:

        try:
            camera.stop_grabbing()

        finally:
            camera.close()

    metadata = {
        "source": "camera",
        "timestamp_camera_ns": int(
            timestamp_camera_ns
        ),
    }

    return (
        frame,
        metadata,
    )


def save_image(
    path: Path,
    image: np.ndarray,
) -> None:
    """Save an image and raise an error if writing fails."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(path),
        image,
    )

    if not success:
        raise IOError(
            f"Could not write image: {path}"
        )


def save_calibration(
    output_dir: Path,
    result: dict,
    *,
    calib_id: str,
    config_path: Path,
    source_metadata: dict,
) -> None:
    """
    Save the parameters required for runtime use and reproducibility.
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
    # Images for visual validation
    # ---------------------------------------------------------

    save_image(
        images_dir / "base_raw.png",
        result["raw_image"],
    )

    save_image(
        images_dir / "base_undistorted.png",
        result["undistorted_image_annotated"],
    )

    save_image(
        images_dir / "base_calibrated.png",
        result["calibrated_image_annotated"],
    )

    # ---------------------------------------------------------
    # Numerical calibration parameters
    # ---------------------------------------------------------

    np.save(
        arrays_dir / "intrinsics_mtx.npy",
        result["camera_matrix"],
    )

    np.save(
        arrays_dir / "dist.npy",
        result["distortion"],
    )

    np.save(
        arrays_dir / "camera_mtx.npy",
        result["new_camera_matrix"],
    )

    np.save(
        arrays_dir / "homography_H.npy",
        result["homography"],
    )

    np.save(
        arrays_dir
        / "homography_source_points.npy",
        result[
            "homography_source_points"
        ],
    )

    np.save(
        arrays_dir
        / "homography_destination_points.npy",
        result[
            "homography_destination_points"
        ],
    )

    np.save(
        arrays_dir / "combined_map.npy",
        result["combined_map"],
    )

    np.save(
        arrays_dir / "x_lines.npy",
        result["x_lines"],
    )

    # ---------------------------------------------------------
    # Human-readable metadata
    # ---------------------------------------------------------

    roi = result["roi"]

    metadata = {
        "calib_id": calib_id,

        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(
            timespec="seconds"
        ),

        "config_file": str(
            config_path.resolve()
        ),

        "source": source_metadata,

        "image_shape_hw": list(
            result["raw_image"].shape[:2]
        ),

        "roi": {
            "x": int(roi[0]),
            "y": int(roi[1]),
            "width": int(roi[2]),
            "height": int(roi[3]),
        },

        "x_lines": [
            int(value)
            for value
            in result["x_lines"]
        ],

        "homography_source_points":
            result[
                "homography_source_points"
            ].tolist(),

        "homography_destination_points":
            result[
                "homography_destination_points"
            ].tolist(),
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
            "Interactive calibration of the "
            "foosball camera image."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=(
            root
            / "configs"
            / "calibration"
            / "camera_calibration.yaml"
        ),
        help=(
            "Camera calibration YAML file."
        ),
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help=(
            "Optional calibration image. "
            "If omitted, one frame is "
            "captured from the camera."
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
        help=(
            "Set the resulting calibration "
            "as active camera calibration."
        ),
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # Config
    # ---------------------------------------------------------

    config_path = (
        args.config
        if args.config.is_absolute()
        else root / args.config
    )

    config = load_config(
        config_path
    )

    intrinsics = (
        config["intrinsics"]
    )

    camera_matrix = np.asarray(
        intrinsics["camera_matrix"],
        dtype=np.float64,
    )

    distortion = np.asarray(
        intrinsics["distortion"],
        dtype=np.float64,
    )

    if camera_matrix.shape != (3, 3):
        raise ValueError(
            "intrinsics.camera_matrix "
            "must have shape (3, 3)."
        )

    # ---------------------------------------------------------
    # Calibration image
    # ---------------------------------------------------------

    if args.image is not None:

        image_path = (
            args.image
            if args.image.is_absolute()
            else root / args.image
        )

        raw_image = cv2.imread(
            str(image_path),
            cv2.IMREAD_UNCHANGED,
        )

        if raw_image is None:
            raise FileNotFoundError(
                "Could not read calibration "
                f"image: {image_path}"
            )

        source_metadata = {
            "source": "image",
            "path": str(
                image_path.resolve()
            ),
        }

    else:

        (
            raw_image,
            source_metadata,
        ) = capture_camera_frame(
            root
        )

    # ---------------------------------------------------------
    # Actual calibration
    # ---------------------------------------------------------

    result = calibrate_camera_image(
        raw_image,
        camera_matrix,
        distortion,
        n_lines=int(
            config.get(
                "n_lines",
                5,
            )
        ),
        display_scale=float(
            config.get(
                "display_scale",
                0.75,
            )
        ),
        display_gamma=float(
            config.get(
                "display_gamma",
                0.30,
            )
        ),
    )

    # ---------------------------------------------------------
    # Save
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

    save_calibration(
        output_dir,
        result,
        calib_id=calib_id,
        config_path=config_path,
        source_metadata=source_metadata,
    )

    # ---------------------------------------------------------
    # Optional active calibration pointer
    # ---------------------------------------------------------

    if args.make_active:

        pointer_path = (
            write_active_calibration_pointer(
                camera_calib_id=calib_id
            )
        )

        print(
            "Active camera calibration:",
            pointer_path,
        )

    print()
    print(
        f"Calibration ID: {calib_id}"
    )
    print(
        f"Artifacts:      {output_dir}"
    )
    print(
        "x_lines:       ",
        result["x_lines"].tolist(),
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )