from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.foosball_skill_sequencing.v2_image_detection.v2_ball_detection import (
    ColorBallDetector,
)

from src.foosball_skill_sequencing.v2_image_detection.utilities.image_preprocessing import (
    bayer_rg8_to_bgr,
)

from src.foosball_skill_sequencing.v2_utilities.reading_world_scaling import (
    load_world_scaling,
)


# =============================================================================
# SETTINGS
# =============================================================================

RUN_DIR = Path(
    r"D:\DATASET_Aufnahme_v2\demonstration\session-01_2026-08-24"
    r"\skill_004\se-01_run_16-13-01"
)

RUN_ID = RUN_DIR.name

RAW_CHUNKS_DIR = RUN_DIR / "raw_chunks"

FRAMES_CSV = (
    RUN_DIR
    / f"{RUN_ID}_frames.csv"
)


# -------------------------------------------------------------------------
# Kalibrierung direkt angeben
# -------------------------------------------------------------------------

COMBINED_MAP_PATH = Path(
    r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\artifacts\calibrations\calib_2026-08-24T14-33-28_camera\arrays\combined_map.npy"
)

WORLD_SCALING_DIR = Path(
    r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\artifacts\world_scaling\world_scaling_2026-09-04T09-43-25"
)


# -------------------------------------------------------------------------
# YOLO
# -------------------------------------------------------------------------

YOLO_CONFIG = Path(
    r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing"
    r"\configs\computer_vision\yolo_cfg_v1.yaml"
)

DEVICE = "cuda:0"


# -------------------------------------------------------------------------
# Debug
# -------------------------------------------------------------------------

MAX_FRAMES = 100

# Die ersten Frames speichern, weil dein Fehler schon nach ca. 5 Frames kommt.
SAVE_FIRST_N_FRAMES = 30

OUTPUT_DIR = RUN_DIR / "debug_ball_detection"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# LOAD STATIC DATA
# =============================================================================

frames_df = pd.read_csv(
    FRAMES_CSV
)

combined_map = np.load(
    COMBINED_MAP_PATH,
    allow_pickle=False,
)

world_scaling = load_world_scaling(
    WORLD_SCALING_DIR
)

detector = ColorBallDetector(
    cfg_path=YOLO_CONFIG,
    device=DEVICE,
)


print()
print("==================================================")
print("SINGLE RUN BALL DETECTION")
print("==================================================")
print("Run:", RUN_ID)
print("Frames:", len(frames_df))
print("YOLO:", detector.checkpoint)
print()


# =============================================================================
# FRAME LOOP
# =============================================================================

current_chunk_id = None
current_chunk = None

results_rows = []


for counter, row in enumerate(
    frames_df.itertuples(index=False)
):

    if (
        MAX_FRAMES is not None
        and counter >= MAX_FRAMES
    ):
        break


    frame_idx = int(
        row.frame_idx
    )

    chunk_id = int(
        row.chunk_id
    )

    index_in_chunk = int(
        row.index_in_chunk
    )


    # ---------------------------------------------------------------------
    # Load chunk
    # ---------------------------------------------------------------------

    if chunk_id != current_chunk_id:

        chunk_path = (
            RAW_CHUNKS_DIR
            / f"chunk_{chunk_id:04d}.npy"
        )

        print(
            f"\nLoading {chunk_path.name}"
        )

        current_chunk = np.load(
            chunk_path,
            mmap_mode="r",
            allow_pickle=False,
        )

        current_chunk_id = chunk_id


    # ---------------------------------------------------------------------
    # RAW Bayer frame
    # ---------------------------------------------------------------------

    raw_frame = np.asarray(
        current_chunk[
            index_in_chunk
        ]
    )


    # ---------------------------------------------------------------------
    # BayerRG8 -> BGR
    # ---------------------------------------------------------------------

    frame_bgr = bayer_rg8_to_bgr(
        raw_frame
    )


    # ---------------------------------------------------------------------
    # Geometric calibration
    # ---------------------------------------------------------------------

    calibrated_frame = cv2.remap(
        frame_bgr,
        combined_map,
        None,
        cv2.INTER_LINEAR,
    )


    # ---------------------------------------------------------------------
    # YOLO
    # ---------------------------------------------------------------------

    ball = detector.detect(
        calibrated_frame
    )


    # ---------------------------------------------------------------------
    # Debug image statistics
    # ---------------------------------------------------------------------

    image_mean = float(
        np.mean(calibrated_frame)
    )

    image_std = float(
        np.std(calibrated_frame)
    )


    # ---------------------------------------------------------------------
    # Detection result
    # ---------------------------------------------------------------------

    if ball is None:

        print(
            f"frame {frame_idx:4d} | "
            f"NO BALL | "
            f"mean={image_mean:6.2f} | "
            f"std={image_std:6.2f}"
        )

        x_px = np.nan
        y_px = np.nan
        x_mm = np.nan
        y_mm = np.nan
        confidence = np.nan

    else:

        x_px = float(
            ball.x_px
        )

        y_px = float(
            ball.y_px
        )

        confidence = float(
            ball.confidence
        )

        x_mm, y_mm = (
            world_scaling.ball_px_to_mm(
                x_px,
                y_px,
            )
        )


        print(
            f"frame {frame_idx:4d} | "
            f"BALL | "
            f"conf={confidence:.3f} | "
            f"x={x_px:7.2f} | "
            f"y={y_px:7.2f} | "
            f"mean={image_mean:6.2f} | "
            f"std={image_std:6.2f}"
        )


    # ---------------------------------------------------------------------
    # CSV logging
    # ---------------------------------------------------------------------

    results_rows.append(
        {
            "frame_idx":
                frame_idx,

            "chunk_id":
                chunk_id,

            "index_in_chunk":
                index_in_chunk,

            "detected":
                ball is not None,

            "x_px":
                x_px,

            "y_px":
                y_px,

            "x_mm":
                x_mm,

            "y_mm":
                y_mm,

            "confidence":
                confidence,

            "image_mean":
                image_mean,

            "image_std":
                image_std,
        }
    )


    # ---------------------------------------------------------------------
    # Save debug images
    # ---------------------------------------------------------------------

    if counter < SAVE_FIRST_N_FRAMES:

        debug_image = (
            calibrated_frame.copy()
        )

        if ball is not None:

            x1 = int(
                ball.x_px
                - ball.width_px / 2
            )

            y1 = int(
                ball.y_px
                - ball.height_px / 2
            )

            x2 = int(
                ball.x_px
                + ball.width_px / 2
            )

            y2 = int(
                ball.y_px
                + ball.height_px / 2
            )

            cv2.rectangle(
                debug_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

            cv2.putText(
                debug_image,
                f"{confidence:.3f}",
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        else:

            cv2.putText(
                debug_image,
                "NO BALL",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )


        output_image = (
            OUTPUT_DIR
            / f"frame_{frame_idx:05d}.png"
        )

        cv2.imwrite(
            str(output_image),
            debug_image,
        )


# =============================================================================
# SAVE RESULTS
# =============================================================================

results_df = pd.DataFrame(
    results_rows
)

output_csv = (
    OUTPUT_DIR
    / "ball_detection_debug.csv"
)

results_df.to_csv(
    output_csv,
    index=False,
)


print()
print("==================================================")
print("DONE")
print("==================================================")
print(
    "Processed:",
    len(results_df)
)

print(
    "Detected:",
    int(results_df["detected"].sum())
)

print(
    "Missed:",
    int((~results_df["detected"]).sum())
)

print(
    "CSV:",
    output_csv
)