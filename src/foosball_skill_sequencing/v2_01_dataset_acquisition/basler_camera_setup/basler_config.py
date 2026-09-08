from dataclasses import dataclass
from typing import Literal


PixelFormat = Literal["Mono8", "BayerRG8", "RGB8"]


@dataclass(frozen=True)
class BaslerConfig:
    """Runtime configuration of the Basler camera."""

    # Device selection
    serial_number: str | None = None

    # User set
    user_set_selector: str = "Default"
    load_user_set: bool = True

    # Acquisition
    fps: float = 250.0
    acquisition_frame_rate_enable: bool = True
    exposure_time_micros: float = 3500.0
    pixel_format: PixelFormat = "Mono8"
    gain_db: float | None = None
    gamma: float | None = None

    # ROI
    width: int = 1432
    height: int = 900
    offset_x: int = 24
    offset_y: int = 96

    # Pylon retrieval / buffering
    retrieve_timeout_ms: int = 5000
    max_num_buffer: int | None = None