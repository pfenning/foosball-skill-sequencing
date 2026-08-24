"""
Load and apply the v2 world-scaling calibration.

The scaling is stored as NumPy arrays in one world-scaling artifact directory.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WorldScaling:
    """Pixel-to-millimetre scaling for ball and rods."""

    world_scaling_id: str

    # Ball scaling
    o_x_px_ball: float
    o_y_px_ball: float
    k_x_mm_per_px_ball: float
    k_y_mm_per_px_ball: float

    # Rod scaling
    rod_names: tuple[str, ...]
    o_y_px_rods: np.ndarray
    k_y_mm_per_px_rods: np.ndarray


    def ball_px_to_mm(
        self,
        x_px: float,
        y_px: float,
    ) -> tuple[float, float]:
        """Convert ball center coordinates from px to mm."""

        x_mm = (
            float(x_px)
            - self.o_x_px_ball
        ) * self.k_x_mm_per_px_ball

        y_mm = (
            float(y_px)
            - self.o_y_px_ball
        ) * self.k_y_mm_per_px_ball

        return float(x_mm), float(y_mm)


    def rod_y_px_to_mm(
        self,
        y_px: float,
        *,
        rod_name: str,
    ) -> float:
        """Convert one rod translation from px to mm."""

        if rod_name not in self.rod_names:
            raise KeyError(
                f"Unknown rod '{rod_name}'. "
                f"Available rods: {self.rod_names}"
            )

        index = self.rod_names.index(
            rod_name
        )

        y_mm = (
            float(y_px)
            - float(
                self.o_y_px_rods[index]
            )
        ) * float(
            self.k_y_mm_per_px_rods[index]
        )

        return float(y_mm)


def load_world_scaling(
    world_scaling_dir: str | Path,
) -> WorldScaling:
    """Load one complete v2 world-scaling artifact."""

    world_scaling_dir = Path(
        world_scaling_dir
    ).resolve()

    arrays_dir = (
        world_scaling_dir
        / "arrays"
    )

    metadata_path = (
        world_scaling_dir
        / "metadata.json"
    )

    if not arrays_dir.is_dir():
        raise FileNotFoundError(
            f"World-scaling arrays not found: {arrays_dir}"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"World-scaling metadata not found: {metadata_path}"
        )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(
            file
        )

    rod_names = tuple(
        np.load(
            arrays_dir / "rod_names.npy",
            allow_pickle=False,
        ).astype(str).tolist()
    )

    o_y_px_rods = np.asarray(
        np.load(
            arrays_dir / "o_y_px_rods.npy",
            allow_pickle=False,
        ),
        dtype=np.float64,
    ).reshape(-1)

    k_y_mm_per_px_rods = np.asarray(
        np.load(
            arrays_dir / "k_y_mm_per_px_rods.npy",
            allow_pickle=False,
        ),
        dtype=np.float64,
    ).reshape(-1)

    if not (
        len(rod_names)
        == len(o_y_px_rods)
        == len(k_y_mm_per_px_rods)
    ):
        raise ValueError(
            "Rod world-scaling arrays have inconsistent lengths."
        )

    return WorldScaling(
        world_scaling_id=str(
            metadata[
                "world_scaling_id"
            ]
        ),

        o_x_px_ball=float(
            np.load(
                arrays_dir / "o_x_px_ball.npy",
                allow_pickle=False,
            )
        ),

        o_y_px_ball=float(
            np.load(
                arrays_dir / "o_y_px_ball.npy",
                allow_pickle=False,
            )
        ),

        k_x_mm_per_px_ball=float(
            np.load(
                arrays_dir / "k_x_mm_per_px_ball.npy",
                allow_pickle=False,
            )
        ),

        k_y_mm_per_px_ball=float(
            np.load(
                arrays_dir / "k_y_mm_per_px_ball.npy",
                allow_pickle=False,
            )
        ),

        rod_names=rod_names,

        o_y_px_rods=o_y_px_rods,

        k_y_mm_per_px_rods=(
            k_y_mm_per_px_rods
        ),
    )