from dataclasses import dataclass
from typing import Literal

PixelFormat = Literal["Mono8", "BayerRG8", "RGB8"]

@dataclass(frozen=True)
class BaslerConfig:
    """
    Runtime configuration of the Basler camera.
    The configuration contains device selection, acquisition parameters, region-of-interest settings and Pylon-specific retrieval options.
    """

    # Camera device selection.
    serial_number: str | None = None

    # Camera user-set configuration.
    user_set_selector: str = "Default"
    load_user_set: bool = True

    # Image acquisition settings.
    fps: float = 250.0
    acquisition_frame_rate_enable: bool = True
    exposure_time_micros: float = 3500.0
    pixel_format: PixelFormat = "Mono8"
    gain_db: float | None = None
    gamma: float | None = None

    # Region-of-interest settings.
    width: int = 1432
    height: int = 900
    offset_x: int = 24
    offset_y: int = 96

    # Pylon image retrieval and buffering settings.
    retrieve_timeout_ms: int = 5000
    max_num_buffer: int | None = None