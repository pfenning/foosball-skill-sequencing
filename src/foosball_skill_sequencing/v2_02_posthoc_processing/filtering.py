"""Filter one trajectory and compute first/second time derivatives."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.foosball_skill_sequencing.v2_meta_templates.metadata_writers.processing_meta import (
    build_csv_file_entry,
    write_processing_metadata,
)


BERLIN = ZoneInfo(
    "Europe/Berlin"
)


TARGET_COLUMNS = (
    "ball_x_mm",
    "ball_y_mm",

    "bar_3_b_y_trans_mm",
    "bar_3_b_angle_combined_unwrapped_deg",

    "bar_5_b_y_trans_mm",
    "bar_5_b_angle_combined_unwrapped_deg",

    "bar_2_b_y_trans_mm",
    "bar_2_b_angle_combined_unwrapped_deg",

    "bar_1_b_y_trans_mm",
    "bar_1_b_angle_combined_unwrapped_deg",
)


META_COLUMNS = (
    "frame_idx",
    "chunk_id",
    "index_in_chunk",
    "ts_cam_ns",
    "delta_cam_ns",
)


@dataclass(frozen=True)
class FilterParams:

    kalman_eta: float = 10000.0
    kalman_var: float = 0.01

    savgol_window_length: int = 21
    savgol_polyorder: int = 3

    fallback_dt_s: float = 1.0 / 250.0

    # ball_x_cutoff_mm: float = 617.0  # muss ich entfernen, da YOLO manchmal Falsch-Detektionen liefert


def _numeric(
    series: pd.Series,
) -> pd.Series:

    if pd.api.types.is_numeric_dtype(
        series
    ):
        return series.astype(
            float
        )

    return pd.to_numeric(
        series
        .astype(str)
        .str.replace(
            ",",
            ".",
            regex=False,
        )
        .str.strip(),

        errors="coerce",
    )


def _dt_seconds(
    delta_cam_ns: np.ndarray,
    fallback: float,
) -> np.ndarray:

    dt = (
        np.asarray(
            delta_cam_ns,
            dtype=float,
        )
        * 1e-9
    )

    invalid = (
        ~np.isfinite(
            dt
        )
        | (
            dt <= 0.0
        )
    )

    dt[
        invalid
    ] = float(
        fallback
    )

    return dt


def _kalman_1d(
    measurements: np.ndarray,
    delta_cam_ns: np.ndarray,
    params: FilterParams,
) -> np.ndarray:
    """
    Use the existing project Kalman filter.

    Missing values use prediction only.
    """

    import torch

    from external.Robust_NDPs_IsaacSim.utilities.models.kalman_filter import (
        KalmanFilter,
    )

    values = np.asarray(
        measurements,
        dtype=float,
    )

    dt_s = _dt_seconds(
        delta_cam_ns,
        params.fallback_dt_s,
    )

    kf = KalmanFilter(
        num_obs=1,
        num_envs=1,
        device="cpu",
    )

    kf.eta = (
        kf.eye.clone()
        * params.kalman_eta
    )

    kf.var = (
        torch.eye(
            1
        )
        * params.kalman_var
    ).unsqueeze(
        0
    )

    filtered = np.full(
        len(
            values
        ),
        np.nan,
        dtype=float,
    )

    initialized = False

    for i, value in enumerate(
        values
    ):

        kf.stm[
            :,
            0,
            1,
        ] = float(
            dt_s[
                i
            ]
        )

        if not initialized:

            if np.isfinite(
                value
            ):

                kf.state[
                    0,
                    0,
                ] = float(
                    value
                )

                kf.state[
                    0,
                    1,
                ] = 0.0

                initialized = True

            filtered[
                i
            ] = (
                float(
                    kf.state[
                        0,
                        0,
                    ].item()
                )
                if initialized
                else np.nan
            )

            continue

        kf.predict()

        if np.isfinite(
            value
        ):

            measurement = torch.tensor(
                [
                    [
                        value
                    ]
                ],
                dtype=torch.float32,
            )

            kf.correct(
                measurement
            )

        filtered[
            i
        ] = float(
            kf.state[
                0,
                0,
            ].item()
        )

    return filtered


def _valid_savgol_window(
    n: int,
    requested: int,
    polyorder: int,
) -> int:

    if n <= polyorder:
        raise ValueError(
            "Too few samples for Savitzky-Golay: "
            f"n={n}, p={polyorder}"
        )

    window = min(
        int(
            requested
        ),
        n,
    )

    if window % 2 == 0:
        window -= 1

    minimum = (
        polyorder
        + 2
    )

    if minimum % 2 == 0:
        minimum += 1

    window = max(
        window,
        minimum,
    )

    if window > n:
        window = (
            n
            if n % 2
            else n - 1
        )

    if window <= polyorder:
        raise ValueError(
            "Invalid Savitzky-Golay window: "
            f"{window}"
        )

    return window


def _savgol(
    values: np.ndarray,
    params: FilterParams,
) -> np.ndarray:

    values = np.asarray(
        values,
        dtype=float,
    )

    if np.all(
        ~np.isfinite(
            values
        )
    ):
        return np.full_like(
            values,
            np.nan,
        )

    valid = np.isfinite(
        values
    )

    if not np.all(
        valid
    ):

        idx = np.arange(
            len(
                values
            )
        )

        values = np.interp(
            idx,
            idx[
                valid
            ],
            values[
                valid
            ],
        )

    return savgol_filter(
        values,

        window_length=
            _valid_savgol_window(
                len(
                    values
                ),
                params.savgol_window_length,
                params.savgol_polyorder,
            ),

        polyorder=
            params.savgol_polyorder,
    )


def _backward_difference(
    values: np.ndarray,
    dt_s: np.ndarray,
) -> np.ndarray:

    values = np.asarray(
        values,
        dtype=float,
    )

    dt_s = np.asarray(
        dt_s,
        dtype=float,
    )

    out = np.full(
        len(
            values
        ),
        np.nan,
        dtype=float,
    )

    for i in range(
        1,
        len(
            values
        ),
    ):

        if (
            np.isfinite(
                values[
                    i
                ]
            )
            and np.isfinite(
                values[
                    i - 1
                ]
            )
            and np.isfinite(
                dt_s[
                    i
                ]
            )
            and dt_s[
                i
            ] > 0.0
        ):

            out[
                i
            ] = (
                values[
                    i
                ]
                - values[
                    i - 1
                ]
            ) / dt_s[
                i
            ]

    return out


# def _mask_ball_after_goal(
#     df: pd.DataFrame,
#     cutoff_mm: float,
# ) -> int | None:
#
#     trigger = (
#         "ball_x_mm_unfiltered"
#     )
#
#     if trigger not in df.columns:
#         return None
#
#     values = _numeric(
#         df[
#             trigger
#         ]
#     ).to_numpy(
#         dtype=float
#     )
#
#     indices = np.where(
#         np.isfinite(
#             values
#         )
#         & (
#             values
#             > cutoff_mm
#         )
#     )[0]
#
#     if len(
#         indices
#     ) == 0:
#         return None
#
#     start = int(
#         indices[
#             0
#         ]
#     )
#
#     ball_columns = [
#         column
#         for column
#         in df.columns
#
#         if (
#             column.startswith(
#                 "ball_x_mm_"
#             )
#             or column.startswith(
#                 "ball_y_mm_"
#             )
#         )
#     ]
#
#     df.loc[
#         start:,
#         ball_columns,
#     ] = np.nan
#
#     return start


def _order_columns(
    df: pd.DataFrame,
) -> pd.DataFrame:

    preferred = [
        column
        for column
        in META_COLUMNS

        if column
        in df.columns
    ]

    groups = []

    for target in TARGET_COLUMNS:

        groups.extend(
            f"{target}_{suffix}"

            for suffix
            in (
                "unfiltered",
                "kf",
                "filtered",
                "vel",
                "acc",
            )

            if (
                f"{target}_{suffix}"
                in df.columns
            )
        )

    excluded = (
        set(
            preferred
        )
        | set(
            groups
        )
    )

    remaining = [
        column
        for column
        in df.columns

        if column
        not in excluded
    ]

    return df.loc[
        :,
        (
            preferred
            + remaining
            + groups
        ),
    ]


def filter_trajectory(
    *,
    repo_root: Path,
    data_root: Path,
    session_id: str,
    skill_id: str,
    run_id: str,
    input_csv: Path,
    source_metadata: Path,
    output_csv: Path,
    output_metadata: Path,
    params: FilterParams,
) -> Path:

    started_at = datetime.now(
        tz=BERLIN
    )

    df = pd.read_csv(
        input_csv
    )

    required = [
        "delta_cam_ns",
        *TARGET_COLUMNS,
    ]

    missing = [
        column
        for column
        in required

        if column
        not in df.columns
    ]

    if missing:
        raise ValueError(
            "Trajectory is missing filter columns: "
            f"{missing}"
        )

    work = df.copy()

    for column in required:
        work[
            column
        ] = _numeric(
            work[
                column
            ]
        )

    # ----------------------------------------------- Neu

    ball_x = work[
        "ball_x_mm"
    ].to_numpy(
        dtype=float
    )

    ball_y = work[
        "ball_y_mm"
    ].to_numpy(
        dtype=float
    )

    ball_valid = (
            np.isfinite(ball_x)
            & np.isfinite(ball_y)
            & (np.abs(ball_x) <= 634.5)  # Spielfeldmaße: 120cm x 68 cm, Ball hat 34,5mm Durchmesser; Ball muss im vollen Umfang durchs Tor sein
            & (np.abs(ball_y) <= 340.0)  # Ball kann nicht durch Außenwände durch, also keinen Ball draufrechnen
    )

    ball_x_for_filtering = ball_x.copy()
    ball_y_for_filtering = ball_y.copy()

    ball_x_for_filtering[
        ~ball_valid
    ] = np.nan

    ball_y_for_filtering[
        ~ball_valid
    ] = np.nan

    #--------- Neu


    dt_s = _dt_seconds(
        work[
            "delta_cam_ns"
        ].to_numpy(),
        params.fallback_dt_s,
    )

    output = work.drop(
        columns=list(
            TARGET_COLUMNS
        )
    ).copy()

    missing_input_values = 0

    for column in TARGET_COLUMNS:

        # raw = work[
        #     column
        # ].to_numpy(
        #     dtype=float
        # )

        # ----- Neu
        if column == "ball_x_mm":

            raw = ball_x_for_filtering.copy()

        elif column == "ball_y_mm":

            raw = ball_y_for_filtering.copy()

        else:

            raw = work[
                column
            ].to_numpy(
                dtype=float
            )

        # ---- Neu Ende

        missing_input_values += int(
            np.count_nonzero(
                ~np.isfinite(
                    raw
                )
            )
        )

        kalman = _kalman_1d(
            raw,
            work[
                "delta_cam_ns"
            ].to_numpy(),
            params,
        )

        smooth = _savgol(
            kalman,
            params,
        )

        velocity = _backward_difference(
            smooth,
            dt_s,
        )

        acceleration = _backward_difference(
            velocity,
            dt_s,
        )

        output[
            f"{column}_unfiltered"
        ] = raw

        output[
            f"{column}_kf"
        ] = kalman

        output[
            f"{column}_filtered"
        ] = smooth

        output[
            f"{column}_vel"
        ] = velocity

        output[
            f"{column}_acc"
        ] = acceleration

    # cutoff_index = _mask_ball_after_goal(
    #     output,
    #     params.ball_x_cutoff_mm,
    # )

    # Pixel coordinates and wrapped angles are no longer needed
    # after the trajectory level.
    drop_columns = [
        column
        for column
        in output.columns

        if (
            column in {
                "ball_x_px",
                "ball_y_px",
                "ball_width_px",
                "ball_height_px",
            }

            or column.endswith(
                "_y_trans_px"
            )

            or column.endswith(
                "_angle_combined_deg"
            )
        )
    ]

    output = output.drop(
        columns=drop_columns,
        errors="ignore",
    )

    output = _order_columns(
        output
    )

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        output_csv,
        index=False,
    )

    ended_at = datetime.now(
        tz=BERLIN
    )

    file_entry = build_csv_file_entry(
        csv_path=
            output_csv,

        dataframe=
            output,

        data_root=
            data_root,

        name=
            f"{run_id}_filtered",

        role=
            "filtered_state_trajectory",

        description=(
            "Trajectory after Kalman filtering, "
            "Savitzky-Golay smoothing and "
            "backward-difference velocity/acceleration "
            "calculation."
        ),
    )

    metadata_parameters = {
        "methods_used": {
            "kalman_filter": {
                "eta":
                    params.kalman_eta,

                "var":
                    params.kalman_var,

                "purpose":
                    "Fill missing detections and estimate a continuous position signal.",
            },

            "savitzky_golay": {
                "window_length":
                    params.savgol_window_length,

                "polyorder":
                    params.savgol_polyorder,

                "purpose":
                    "Smooth position signals before numerical differentiation.",
            },

            "time_derivation": {
                "timebase":
                    "delta_cam_ns",

                "method":
                    "backward_difference",

                "fallback_dt_s":
                    params.fallback_dt_s,
            },
        },

        "target_columns":
            list(
                TARGET_COLUMNS
            ),

        # "ball_cutoff": {
        #     "applied":
        #         cutoff_index
        #         is not None,
        #
        #     "threshold_ball_x_mm":
        #         params.ball_x_cutoff_mm,
        #
        #     "first_masked_row_index":
        #         cutoff_index,
        # },
    }

    quality = {
        "status":
            "passed",

        "score":
            1.0,

        "metrics": [
            {
                "name":
                    "num_input_samples",

                "value":
                    int(
                        len(
                            df
                        )
                    ),

                "unit":
                    "samples",

                "description":
                    "Number of samples before filtering.",
            },

            {
                "name":
                    "num_output_samples",

                "value":
                    int(
                        len(
                            output
                        )
                    ),

                "unit":
                    "samples",

                "description":
                    "Number of samples after filtering.",
            },

            {
                "name":
                    "num_missing_input_values",

                "value":
                    int(
                        missing_input_values
                    ),

                "unit":
                    "values",

                "description":
                    "Non-finite target values presented to the Kalman filter.",
            },
        ],

        "exclusion_reason":
            None,

        "notes":
            None,
    }

    write_processing_metadata(
        processing_level=
            "filtered",

        output_path=
            output_metadata,

        source_metadata_path=
            source_metadata,

        data_root=
            data_root,

        repo_root=
            repo_root,

        session_id=
            session_id,

        skill_id=
            skill_id,

        run_id=
            run_id,

        started_at=
            started_at,

        ended_at=
            ended_at,

        parameters=
            metadata_parameters,

        files=[
            file_entry
        ],

        integrity_files=[
            output_csv
        ],

        integrity_base_dir=
            output_csv.parent,

        integrity_scope=
            "filtered_processing_files",

        quality=
            quality,
    )

    return output_csv