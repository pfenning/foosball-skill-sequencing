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



# # src/foosball_skill_sequencing/acquisition/basler_camera/basler_config.py
# from __future__ import annotations
#
# from pathlib import Path
# from typing import Any, Literal, Optional
#
# import yaml
# from pydantic import BaseModel, ConfigDict, Field
#
#
# class BaslerROI(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     width: int = Field(gt=0)  # standard: GenICam SFNC Width (concept)
#     height: int = Field(gt=0)  # standard: GenICam SFNC Height (concept)
#     offset_x: int = Field(ge=0)  # standard: GenICam SFNC OffsetX (concept)
#     offset_y: int = Field(ge=0)  # standard: GenICam SFNC OffsetY (concept)
#
#
# class BaslerIdentification(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     model: str = "acA1440-220uc"  # standard: GenICam device model string (concept)
#     serial_number: Optional[str] = None  # standard: GenICam DeviceInfo SerialNumber (concept)
#     sensor: str = "Sony IMX273"  # vendor spec (Basler)
#
#
# class BaslerSensorCharacteristics(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     shutter: Literal["global", "rolling", "unknown"] = "global"  # vendor spec
#     scan_type: Literal["progressive", "interlaced", "unknown"] = "progressive"  # vendor spec
#
#     pixel_size_um_x: float = 3.45  # vendor spec # TODO: KONTROLLIEREN!!!
#     pixel_size_um_y: float = 3.45  # vendor spec
#
#     adc_bit_depth: str = "TODO"  # TODO: verify via nodes/datasheet
#     output_bit_depth_supported: list[int] = [10, 12]  # vendor spec (depends on PixelFormat)
#
#
# class BaslerUserSet(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     selector: str = "Default"  # standard: GenICam UserSetSelector (concept)
#     load: bool = True  # standard: GenICam UserSetLoad (concept)
#
#
# class BaslerAcquisitionParams(BaseModel):
#     """
#     Parameters that affect raw stream output.
#
#     # standard: GenICam SFNC (concept mapping)
#     """
#     model_config = ConfigDict(extra="forbid")
#
#     user_set: BaslerUserSet = BaslerUserSet()
#
#     pixel_format: str = "Mono8"  # standard: GenICam SFNC PixelFormat (concept)
#     exposure_time_us: float = 3500.0  # standard: GenICam SFNC ExposureTime (concept, µs normalized)
#     gain_db: Optional[float] = None  # standard: GenICam SFNC Gain (concept) | TODO if used
#     gamma: Optional[float] = None  # standard: GenICam SFNC Gamma (concept) | TODO if used
#
#     acquisition_frame_rate_enable: bool = True  # standard: GenICam SFNC AcquisitionFrameRateEnable (concept)
#     acquisition_fps: float = 250.0  # standard: GenICam SFNC AcquisitionFrameRate (concept)
#
#     roi: Optional[BaslerROI] = BaslerROI(width=1432, height=900, offset_x=24, offset_y=96)
#
#
# class BaslerTransportParams(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     interface: str = "USB3 Vision"  # vendor/spec
#     host_buffer_count: int = 64  # implementation-specific: pylon host buffering
#     device_link_throughput_limit: str = "TODO"  # TODO if tuning needed
#
#
# class BaslerTimestampParams(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     enable_chunk_data: bool = False  # standard: GenICam ChunkDataControl (concept)
#     chunk_timestamp: str = "TODO"  # standard: ChunkTimestamp concept | TODO if used
#
#
# class BaslerCalibrationReference(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     intrinsic_mtx: Optional[str] = None  # standard: OpenCV camera calibration model (informal)
#     distortion_coeffs: Optional[str] = None  # standard: OpenCV camera calibration model (informal)
#     calibration_date_utc: Optional[str] = None  # standard: RFC 3339 (ISO 8601 profile)
#     calibration_method: Optional[str] = None  # project-specific
#
#
# class BaslerEnvironmentContext(BaseModel):
#     model_config = ConfigDict(extra="forbid")
#
#     lighting: str = "TODO"  # project-specific (required by your dataset spec)
#     table_state: str = "TODO"  # project-specific
#     marker_state: str = "TODO"  # project-specific
#     mechanical_pretension: str = "TODO"  # project-specific
#     temperature_c: str = "TODO"  # project-specific
#
#
# class BaslerCameraConfig(BaseModel):
#     """
#     Basler-specific config to drive pypylon node setting.
#
#     # standard: GenICam SFNC + Basler Pylon (concept mapping) (adapted)
#     """
#     model_config = ConfigDict(extra="forbid")
#
#     schema_version: str = Field(default="1")  # project-specific: fsss schema versioning
#
#     kind: Literal["basler_pylon"] = "basler_pylon"  # project-specific vocabulary
#
#     identification: BaslerIdentification = BaslerIdentification()
#     sensor_characteristics: BaslerSensorCharacteristics = BaslerSensorCharacteristics()
#
#     acquisition: BaslerAcquisitionParams = BaslerAcquisitionParams()
#     transport: BaslerTransportParams = BaslerTransportParams()
#     timestamps: BaslerTimestampParams = BaslerTimestampParams()
#
#     calibration_reference: BaslerCalibrationReference = BaslerCalibrationReference()
#     environment_context: BaslerEnvironmentContext = BaslerEnvironmentContext()
#
#
# def _load_yaml(path: Path) -> dict[str, Any]:
#     with path.open("r", encoding="utf-8") as f:
#         obj = yaml.safe_load(f) or {}
#     if not isinstance(obj, dict):
#         raise ValueError(f"YAML root must be a mapping: {path}")
#     return obj
#
#
# def load_basler_camera_config(path: Path) -> BaslerCameraConfig:
#     return BaslerCameraConfig.model_validate(_load_yaml(path))
