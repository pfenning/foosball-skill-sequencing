"""
Rod detection for one raw grayscale camera frame.

The actual translation and rotation estimation is implemented in
``utilities/algorithms_transl_rot.py`` and is used without modification.

Processing pipeline
-------------------
1. Load the computer-vision parameters from ``cv_config.yaml``.
2. Apply the camera calibration using ``combined_map``.
3. Process the four relevant rods using the calibrated ``x_lines``.
4. Apply the calibrated angular zero offsets.
5. Return the detected rod states and store the existing CV logs.

Important
---------
The camera calibration provides five x-lines. The first line belongs to
``bar_1_w`` and is intentionally ignored here.

The four processed rods are therefore:

    x_lines[1] -> bar_3_b -> algorithm rod_index 1
    x_lines[2] -> bar_5_b -> algorithm rod_index 2
    x_lines[3] -> bar_2_b -> algorithm rod_index 3
    x_lines[4] -> bar_1_b -> algorithm rod_index 4

The original rod indices 1...4 are retained because
``algorithms_transl_rot.py`` uses them for rod-specific parameters.

Pixel-to-millimetre conversion is intentionally not performed here.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import yaml

from src.foosball_skill_sequencing.v2_image_detection.utilities.algorithms_transl_rot import (
    AngleZeroPerRod,
    CV_LOG_HEADER,
    PerRodPerFrame_Recorder,
    QcCvParams,
    RodAngleZeroCalibration,
    estimate_and_log,
)


# =============================================================================
# Rod configuration
# =============================================================================

ROD_NAMES = (
    "bar_3_b",
    "bar_5_b",
    "bar_2_b",
    "bar_1_b",
)

ROD_INDICES = (
    1,
    2,
    3,
    4,
)


# =============================================================================
# CV configuration
# =============================================================================

def load_cv_config(
    config_path: str | Path,
) -> tuple[QcCvParams, np.ndarray, int]:
    """
    Load the parameters required by ``algorithms_transl_rot.py``.

    The parameter mapping is identical to the previous
    ``run_cv_SINGLE_IMAGE.py`` / ``run_cv_legacy.py`` implementation.

    Returns
    -------
    params:
        Parameters for translation and rotation estimation.

    ref_marker:
        Reference marker used for translation estimation.

    line_width_px:
        Width of the vertical image region evaluated for each rod.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"CV config not found: {config_path}"
        )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"CV config must contain a YAML mapping: {config_path}"
        )

    # Translation reference signal
    ref_marker = np.asarray(
        config["ref_marker"],
        dtype=np.float32,
    ).reshape(-1)

    # Rod-specific offset between translation and rotation marker.
    #
    # IMPORTANT:
    # This array still contains the parameters for all original
    # rod indices 0...4 because algorithms_transl_rot.py accesses it
    # using the original rod_index.
    o_m_list_mid = np.asarray(
        config["o_m_list_mid"],
        dtype=np.float32,
    ).reshape(-1)

    line_width_px = int(
        config.get(
            "line_width",
            10,
        )
    )

    defaults = QcCvParams()

    params = QcCvParams(
        o_c=float(
            config.get(
                "o_c",
                40.0,
            )
        ),

        n_b=int(
            config.get(
                "n_b",
                3,
            )
        ),

        n_ph=int(
            config.get(
                "n_ph",
                5,
            )
        ),

        s_m=float(
            config.get(
                "s_m_all",
                13.0,
            )
        ),

        o_m_list_mid=
            o_m_list_mid,

        d_y_phase=int(
            config.get(
                "d_y_phasenmessung",
                3,
            )
        ),

        d_x_phase=int(
            config.get(
                "d_x_phasenmessung",
                20,
            )
        ),

        T_s_1=float(
            config.get(
                "T_s_1",
                16.0,
            )
        ),

        phase_shift=float(
            config.get(
                "phase_shift",
                defaults.phase_shift,
            )
        ),

        dft_correction_amp=float(
            config.get(
                "dft_correction_amp",
                defaults.dft_correction_amp,
            )
        ),

        dft_correction_phase=float(
            config.get(
                "dft_correction_phase",
                defaults.dft_correction_phase,
            )
        ),
    )

    return (
        params,
        ref_marker,
        line_width_px,
    )


# =============================================================================
# CV recorder
# =============================================================================

def open_rod_recorders(
    output_dir: Path,
    run_id: str,
) -> dict[int, PerRodPerFrame_Recorder]:
    """
    Create one existing ``PerRodPerFrame_Recorder`` for each processed rod.

    The recorder is retained because ``estimate_and_log`` uses it both
    for CSV logging and for angular unwrapping.
    """

    log_dir = (
        output_dir
        / "rod_cv_logs"
    )

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    recorders = {}

    for rod_name, rod_index in zip(
        ROD_NAMES,
        ROD_INDICES,
    ):

        log_path = (
            log_dir
            / f"{run_id}_{rod_name}_cv_log.csv"
        )

        recorders[rod_index] = (
            PerRodPerFrame_Recorder(
                log_path,
                header=CV_LOG_HEADER,
            )
        )

    return recorders


# =============================================================================
# Rod detection
# =============================================================================

def detect_rods(
    raw_frame_gray: np.ndarray,
    *,
    combined_map: np.ndarray,
    x_lines: np.ndarray,
    angle_zero_deg: np.ndarray,
    cv_config_path: str | Path,
    output_dir: str | Path,
    frame_index: int = 0,
    run_id: str = "single_frame",
) -> list[dict]:
    """
    Detect translation and rotation of the four relevant rods.

    Parameters
    ----------
    raw_frame_gray:
        Raw, geometrically uncalibrated grayscale camera frame.
    combined_map:
        Camera calibration map generated during camera calibration.
    x_lines:
        Five rod x-coordinates from camera calibration. The first x-line is intentionally ignored.
    angle_zero_deg:
        Four calibrated angular zero values in the order:
            bar_3_b,
            bar_5_b,
            bar_2_b,
            bar_1_b.
    cv_config_path:
        Path to ``cv_config.yaml``.
    output_dir:
        Directory in which the existing per-rod CV log files are written.
    frame_index:
        Frame index written into the CV log.
    run_id:
        Identifier used for the CV log filenames.
    Returns
    -------
    list[dict]
        One result dictionary per rod.

        Translation values are expressed in pixels.
        Angular values are expressed in degrees.
    """

    # =========================================================================
    # 1. Validate input image
    # =========================================================================

    raw_frame_gray = np.asarray(
        raw_frame_gray
    )

    if raw_frame_gray.ndim != 2:
        raise ValueError(
            "detect_rods expects an already grayscale image "
            f"with shape (H, W), got {raw_frame_gray.shape}."
        )

    # =========================================================================
    # 2. Load CV parameters
    # =========================================================================

    (
        params,
        ref_marker,
        line_width_px,
    ) = load_cv_config(
        cv_config_path
    )

    # =========================================================================
    # 3. Prepare calibration parameters
    # =========================================================================

    combined_map = np.asarray(
        combined_map
    )

    x_lines = np.asarray(
        x_lines,
        dtype=np.int32,
    ).reshape(-1)

    if x_lines.size != 5:
        raise ValueError(
            "Expected exactly five x_lines from camera calibration, "
            f"got {x_lines.size}."
        )

    # The first x-line belongs to bar_1_w and is not processed.
    used_x_lines = x_lines[
        1:5
    ]

    angle_zero_deg = np.asarray(
        angle_zero_deg,
        dtype=np.float64,
    ).reshape(-1)

    if angle_zero_deg.size != 4:
        raise ValueError(
            "angle_zero_deg must contain exactly four values."
        )

    angle_zero_calibration = AngleZeroPerRod(
        rods={
            rod_index: RodAngleZeroCalibration(
                angle_zero_deg=float(angle_zero_deg[i])
            )
            for i, rod_index in enumerate(ROD_INDICES)
        }
    )

    # =========================================================================
    # 4. Apply camera calibration
    #
    # This is identical to the previous single-image implementation:
    #
    #     frame_cal = cv2.remap(
    #         img_gray,
    #         combined_map,
    #         None,
    #         cv2.INTER_LINEAR,
    #     )
    #
    # =========================================================================

    calibrated_frame = cv2.remap(
        raw_frame_gray,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )

    # The existing rod CV works on float32 image values.
    frame_gray = calibrated_frame.astype(
        np.float32
    )

    # =========================================================================
    # 5. Initialize existing per-rod recorders
    # =========================================================================

    output_dir = Path(
        output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    recorders = open_rod_recorders(
        output_dir,
        run_id,
    )

    rod_results: list[dict] = []

    # =========================================================================
    # 6. Run existing rod CV
    #
    # IMPORTANT:
    # No mathematical change is made here.
    #
    # estimate_and_log() internally calls the unchanged
    # estimate_translation_and_rotation() implementation.
    # =========================================================================

    try:

        for (
            rod_name,
            rod_index,
            x_line,
        ) in zip(
            ROD_NAMES,
            ROD_INDICES,
            used_x_lines,
        ):

            outputs, row = estimate_and_log(
                recorders[
                    rod_index
                ],

                run_id=
                    run_id,

                frame_idx=
                    int(frame_index),

                img_gray=
                    frame_gray,

                x_line=
                    int(x_line),

                line_width=
                    int(line_width_px),

                ref_marker=
                    ref_marker,

                rod_index=
                    int(rod_index),

                params=
                    params,

                angle_zero_deg=
                    angle_zero_calibration,
            )

            (
                pos_int_px,
                angle_combined,
                phase_corrected,
                y_trans_px,
            ) = outputs

            # -------------------------------------------------------------
            # ``row`` already contains the complete diagnostic result
            # generated by estimate_and_log().
            #
            # We only add the human-readable rod name and x-line.
            # -------------------------------------------------------------

            result = {
                "rod_name":
                    rod_name,

                "x_line_px":
                    int(x_line),

                "pos_int_px":
                    float(pos_int_px),

                "y_trans_px":
                    float(y_trans_px),

                "angle_combined_deg":
                    float(angle_combined),

                "phase_corrected":
                    float(phase_corrected),

                "angle_zero_deg":
                    float(
                        row[
                            "angle_zero_deg"
                        ]
                    ),

                "angle_calibrated_deg":
                    float(
                        row[
                            "angle_comb_calib"
                        ]
                    ),

                "angle_calibrated_unwrapped_deg":
                    float(
                        row[
                            "angle_comb_calib_unwrapped"
                        ]
                    ),

                # Complete values produced by estimate_and_log().
                "cv_values":
                    dict(row),
            }

            rod_results.append(
                result
            )

    finally:

        for recorder in recorders.values():
            recorder.close()

    # =========================================================================
    # 7. Store one readable summary
    # =========================================================================

    result_path = (
        output_dir
        / f"{run_id}_rod_detection.json"
    )

    result_path.write_text(
        json.dumps(
            rod_results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    return rod_results


# =============================================================================
# Command-line example
# =============================================================================

def main() -> int:
    """
    Run rod detection on one stored raw grayscale image.

    The calibration parameters are supplied explicitly.
    No active-calibration registry is required.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Run rod translation and rotation detection "
            "on one raw grayscale image."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
        help="Raw grayscale input image.",
    )

    parser.add_argument(
        "--combined-map",
        type=Path,
        required=True,
        help="Path to combined_map.npy.",
    )

    parser.add_argument(
        "--x-lines",
        type=Path,
        required=True,
        help="Path to x_lines.npy.",
    )

    parser.add_argument(
        "--angle-zero",
        type=Path,
        required=True,
        help="Path to angle_zero_deg.npy.",
    )

    parser.add_argument(
        "--cv-config",
        type=Path,
        required=True,
        help="Path to cv_config.yaml.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for rod detection results.",
    )

    parser.add_argument(
        "--frame-index",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Load raw image
    #
    # IMREAD_UNCHANGED is intentional:
    # the script assumes that the supplied image is already grayscale.
    # -------------------------------------------------------------------------

    raw_frame = cv2.imread(
        str(args.image),
        cv2.IMREAD_UNCHANGED,
    )

    if raw_frame is None:
        raise FileNotFoundError(
            f"Could not read image: {args.image}"
        )

    if raw_frame.ndim != 2:
        raise ValueError(
            "The supplied image must already be grayscale. "
            f"Received shape: {raw_frame.shape}"
        )

    # -------------------------------------------------------------------------
    # Load calibration parameters
    # -------------------------------------------------------------------------

    combined_map = np.load(
        args.combined_map
    )

    x_lines = np.load(
        args.x_lines
    )

    angle_zero_deg = np.load(
        args.angle_zero
    )

    # -------------------------------------------------------------------------
    # Run detection
    # -------------------------------------------------------------------------

    results = detect_rods(
        raw_frame,
        combined_map=
            combined_map,
        x_lines=
            x_lines,
        angle_zero_deg=
            angle_zero_deg,
        cv_config_path=
            args.cv_config,
        output_dir=
            args.output_dir,
        frame_index=
            args.frame_index,
        run_id=
            args.image.stem,
    )

    # -------------------------------------------------------------------------
    # Compact terminal output
    # -------------------------------------------------------------------------

    print()
    print("Rod detection:")

    for result in results:

        print(
            f"  {result['rod_name']:8s} | "
            f"y = {result['y_trans_px']:8.3f} px | "
            f"angle = {result['angle_calibrated_deg']:8.3f} deg"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )