"""
Manual ball reference-point calibration.

The script

1. loads the active camera calibration,
2. captures one camera frame or loads an existing raw image,
3. applies the active camera calibration,
4. lets the user select four reference points,
5. stores the calibrated reference image,
6. stores the selected pixel coordinates as a NumPy array.

The reference points must be selected in the following order:

    1. top_left
    2. top_right
    3. bottom_right
    4. bottom_left

Pixel-to-millimetre conversion is intentionally NOT performed here.
It will be handled centrally in the world-scaling step.
"""

from __future__ import annotations

import argparse
import json

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from src.foosball_skill_sequencing.v2_00_calibration.point_selection import (
    pick_points,
    draw_points,
)

from src.foosball_skill_sequencing.utilities.registry import (
    read_active_calibration_pointer,
    write_active_calibration_pointer,
)

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.recording_setup.camera_config import (
    resolve_active_acquisition,
)

from src.foosball_skill_sequencing.v2_01_dataset_acquisition.basler_camera_setup.basler_device import (
    BaslerDevice,
)


POINT_NAMES = (
    "top_left",
    "top_right",
    "bottom_right",
    "bottom_left",
)


def repo_root() -> Path:
    """Return repository root."""

    return Path(__file__).resolve().parents[2]


def create_calibration_id() -> str:
    """
    Create a calibration identifier using local Berlin time.
    """

    timestamp = datetime.now(
        ZoneInfo("Europe/Berlin")
    ).strftime(
        "%Y-%m-%dT%H-%M-%S"
    )

    return f"calib_{timestamp}_ball"


def capture_camera_frame(
    root: Path,
) -> tuple[np.ndarray, dict]:
    """
    Capture exactly one frame using the active acquisition configuration.
    """

    acquisition = resolve_active_acquisition(
        root
    )

    camera = BaslerDevice(
        acquisition.basler_cfg
    )

    camera.open()

    try:
        camera.start_grabbing()

        frame, timestamp_camera_ns = next(
            camera.iter_frames()
        )

    finally:
        try:
            camera.stop_grabbing()
        finally:
            camera.close()

    source_metadata = {
        "source": "camera",
        "timestamp_camera_ns": int(
            timestamp_camera_ns
        ),
    }

    return (
        frame,
        source_metadata,
    )


def load_active_camera_calibration(
    root: Path,
) -> tuple[np.ndarray, str]:
    """
    Load the combined remapping map of the active camera calibration.

    Returns
    -------
    combined_map:
        Remapping array used for camera image calibration.

    camera_calib_id:
        Identifier of the active camera calibration.
    """

    pointer = read_active_calibration_pointer()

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

    combined_map_path = (
        root
        / "artifacts"
        / "calibrations"
        / camera_calib_id
        / "arrays"
        / "combined_map.npy"
    )

    if not combined_map_path.exists():
        raise FileNotFoundError(
            "combined_map.npy of the active "
            "camera calibration was not found:\n"
            f"{combined_map_path}"
        )

    combined_map = np.load(
        combined_map_path
    )

    return (
        combined_map,
        camera_calib_id,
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
            f"Could not save image: {path}"
        )


def save_ball_calibration(
    output_dir: Path,
    *,
    calibrated_image: np.ndarray,
    points_px: np.ndarray,
    camera_calib_id: str,
    source_metadata: dict,
) -> Path:
    """
    Save ball-calibration image, numerical array and metadata.

    Numerical calibration results are stored separately in ``arrays``.
    ``metadata.json`` contains only descriptive information and provenance.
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
    # Validate selected points
    # ---------------------------------------------------------

    points_px = np.asarray(
        points_px,
        dtype=np.float32,
    )

    if points_px.shape != (4, 2):
        raise ValueError(
            "Expected four 2D reference points, "
            f"got shape {points_px.shape}."
        )

    # ---------------------------------------------------------
    # Image used for manual point selection
    # ---------------------------------------------------------

    save_image(
        images_dir
        / "reference_image.png",
        calibrated_image,
    )

    # ---------------------------------------------------------
    # Numerical calibration result
    #
    # Row order:
    #   0: top_left
    #   1: top_right
    #   2: bottom_right
    #   3: bottom_left
    # ---------------------------------------------------------

    np.save(
        arrays_dir
        / "ball_points_px.npy",
        points_px,
    )

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    metadata = {
        "camera_calib_id":
            camera_calib_id,

        "point_order": list(
            POINT_NAMES
        ),

        "source":
            source_metadata,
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
            "Select four ball reference points "
            "in the geometrically calibrated camera image."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help=(
            "Optional raw camera image. "
            "If omitted, one frame is captured "
            "from the configured Basler camera."
        ),
    )

    parser.add_argument(
        "--calib-id",
        type=str,
        default=None,
        help="Optional ball calibration ID.",
    )

    parser.add_argument(
        "--make-active",
        action="store_true",
        help=(
            "Register the resulting calibration "
            "as the active ball calibration."
        ),
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # 1. Load active camera calibration
    # ---------------------------------------------------------

    (
        combined_map,
        camera_calib_id,
    ) = load_active_camera_calibration(
        root
    )

    print(
        f"Using camera calibration: "
        f"{camera_calib_id}"
    )

    # ---------------------------------------------------------
    # 2. Obtain one raw image
    # ---------------------------------------------------------

    if args.image is None:

        (
            raw_image,
            source_metadata,
        ) = capture_camera_frame(
            root
        )

    else:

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
                f"Could not read image: "
                f"{image_path}"
            )

        source_metadata = {
            "source": "image",
            "path": str(
                image_path.resolve()
            ),
        }

    # ---------------------------------------------------------
    # 3. Apply camera calibration
    # ---------------------------------------------------------

    calibrated_image = cv2.remap(
        raw_image,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    # ---------------------------------------------------------
    # 4. Select ball reference points
    # ---------------------------------------------------------

    print()
    print(
        "Select the ball reference points "
        "in the following order:"
    )
    print()
    print("  1. top_left")
    print("  2. top_right")
    print("  3. bottom_right")
    print("  4. bottom_left")
    print()

    points_px = pick_points(
        calibrated_image,
        4,
        title=(
            "Ball calibration: "
            "TL -> TR -> BR -> BL"
        ),
        scale=0.75,
        gamma=0.30,
    )

    annotated_image = draw_points(
        calibrated_image,
        points_px,
        labels=POINT_NAMES,
    )

    # ---------------------------------------------------------
    # 5. Create calibration directory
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

    # ---------------------------------------------------------
    # 6. Save calibration
    # ---------------------------------------------------------

    save_ball_calibration(
        output_dir,
        calibrated_image=annotated_image,
        points_px=points_px,
        camera_calib_id=camera_calib_id,
        source_metadata=source_metadata,
    )

    # ---------------------------------------------------------
    # 7. Optional active pointer
    # ---------------------------------------------------------

    if args.make_active:

        pointer_path = (
            write_active_calibration_pointer(
                ball_calib_id=calib_id
            )
        )

        print()
        print(
            f"Active calibration pointer: "
            f"{pointer_path}"
        )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    print()
    print(
        f"Ball calibration ID: "
        f"{calib_id}"
    )

    print(
        f"Saved:               "
        f"{output_dir}"
    )

    print()

    for name, point in zip(
        POINT_NAMES,
        points_px,
    ):
        print(
            f"{name:>12}: "
            f"x = {point[0]:.3f} px, "
            f"y = {point[1]:.3f} px"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )