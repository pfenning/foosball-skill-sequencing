from pathlib import Path
from typing import Literal, Optional, Any
import yaml
from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

# PROJECT_ROOT = Path(__file__).resolve().parents[3]

class CameraROI(BaseModel):
    model_config = ConfigDict(extra="forbid") # typos stopped

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    offset_x: int = Field(ge=0, default=0)
    offset_y: int = Field(ge=0, default=0)


class CameraConfig(BaseModel):
    """
    Kamera-Config für BaslerDevice + FrameGrabber.
    """
    model_config = ConfigDict(extra="forbid") # typos stopped

    schema_version: str = Field(default="1.0.0")
    name: str = Field(default="basler_default")

    kind: Literal["basler_pylon"] = "basler_pylon"
    serial_number: Optional[str] = None

    pixel_format: str = Field(default="Mono8", min_length=1)
    exposure_time_us: float = Field(default=2500.0, gt=0)
    acquisition_fps: float = Field(default=70.0, gt=0)

    roi: Optional[CameraROI] = None

    timestamp_source: Literal["host", "device"] = "host"

    buffer_count: int = Field(default=10, ge=1)
    drop_policy: Literal["drop_oldest", "drop_newest", "block"] = "drop_oldest"

    preview: bool = False
    debug_on: bool = False

    @field_validator("pixel_format")
    @classmethod
    def _strip_pixel_format(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("pixel_format must be non-empty")
        return v

    @model_validator(mode="after")
    def _cross_checks(self):
        # Beispiel: wenn device timestamps gewünscht, ist das später optional zu prüfen
        return self


def load_camera_config(path: Path) -> CameraConfig:
    with path.open("r", encoding="utf-8") as f:
        data: Any = yaml.safe_load(f) or {}
    return CameraConfig.model_validate(data)
