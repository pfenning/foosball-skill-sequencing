from dataclasses import dataclass
from typing import Literal, Optional

# defines type alias meaning PixelFormat allows only to be in the shape of "Mono8", "BayerRGB" or "RGB8"
PixelFormat = Literal["Mono8", "BayerRG8", "RGB8"]

@dataclass(frozen=True)
class BaslerConfig:
    """
    Description:
        configuration class for the basler camera in use
    """
    # camera selection
    serial_number: Optional[str] = None  # if None: first device the system finds

    # acquisition
    fps: float = 250.0  # target frame rate per second
    exposure_time_micros: float = 3500.0
    pixel_format: PixelFormat = "BayerRG8"  # Mono8

    # ROI
    width: int = 1432
    height: int = 900
    offset_x: int = 24
    offset_y: int = 96

    # pylon retrieve
    retrieve_timeout_ms: int = 5000  # TODO was ist das, woher kommt es?

    # internal buffers (pylon)
    # NOTE: optional tuning, depends on driver/camera
    max_num_buffer: Optional[int] = None  # if None: driver default value, Integer: e.g. 50..500
