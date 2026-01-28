
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


'''
    frozen=True:    Frame ist "immutable" (wichtig für Threads)
    slots=True:     Speicher- und Zugriffsoptimierung
'''
@dataclass(frozen=True, slots=True)
class Frame:
    """
    Canonical frame object passed through the pipeline.

    image:
        HxW (Mono) or HxWxC (Color) numpy array.
    ts_host_s:
        Host timestamp in seconds (monotonic or perf_counter-based).
    ts_device_ns:
        Optional device timestamp in nanoseconds, if supported.
    frame_id:
        Incrementing integer ID produced by the grabber.
    camera_meta:
        Key-value metadata (exposure, gain, fps, roi, pixel_format, etc.)
    """
    # tatsächliches Bild (Mono oder Color). Feld = "Payload"
    image: np.ndarray

    # Host-Zeitstempel (Sekunden) -> time.perf_counter(), time.time()
    #   Nutzen: Latenzmessung, Dropout-Analyse, Zeitbasis in der Pipeline
    ts_host_s: float

    # Device-Zeitstempel (Nanosekunden) [falls Kamera das liefert]
    ts_device_ns: Optional[int] # entweder Typ "int" oder "None" (None besonders für Sim relevant)
    # if frame.ts_device_ns is not None:
    #     t = frame.ts_device_ns
    # else:
    #     t = frame.ts_host_s
    #
    # in Tabellen:
    # df["ts_device_ns"] = [frame.ts_device_ns]

    # laufende ID
    # Nutzen: Dropouts werden sichtbar (fehlende IDs), alignments/joints in Tabellen leichter
    frame_id: int

    # flexibles Feld für alle möglichen Metadaten, die später entstehen:
    #   Exposure, Gain, ROI, PixelFormat, Temperatur, Firmware, etc...)
    # pro Run, evtl pro Frame dokumentieren für FDM
    camera_meta: dict[str, Any] = field(default_factory=dict) # pixel_format, fps, roi, device (basler: exposure,



# ------------------------
# DEFAULT THIS ONE
# ------------------------
#   python scripts/subcategory_scripts/run_camera_stream.py  --record --bench --duration-s 30 --stop-on-key --stop-key q

# run-struktur + csv + snapshots, OHNE IMAGES
#   --csv-only --duration-s 30 --bench

# PNG + CSV + snapshots + optional raw dump
#   --record --raw-dump --duration-s 30 --bench


# Standard (dein Default): PNG + frames.csv + snapshots, 30 s @ 250 fps
# python run_camera_stream.py --record --duration-s 30 --bench
#
# Optionaler Audit-Run mit zusätzlichem Raw-Dump
# python run_camera_stream.py --record --duration-s 30 --bench --raw-dump
#
# Falls du später Speicher/Schreibzeit reduzieren willst (ohne Informationsverlust für Geometrie meist okay):
# python run_camera_stream.py --record --duration-s 30 --bench --img-format jpg --jpg-quality 95

#
# from dataclasses import dataclass, field
# from typing import Any, Optional
#
# import numpy as np
#
#
# '''
#     frozen=True:    Frame ist "immutable" (wichtig für Threads)
#     slots=True:     Speicher- und Zugriffsoptimierung
# '''
# @dataclass(frozen=True, slots=True)
# class Frame:
#     """
#     Canonical frame object passed through the pipeline.
#
#     image:
#         HxW (Mono) or HxWxC (Color) numpy array.
#     ts_host_s:
#         Host timestamp in seconds (monotonic or perf_counter-based).
#     ts_device_ns:
#         Optional device timestamp in nanoseconds, if supported.
#     frame_id:
#         Incrementing integer ID produced by the grabber.
#     camera_meta:
#         Key-value metadata (exposure, gain, fps, roi, pixel_format, etc.)
#     """
#     # tatsächliches Bild (Mono oder Color). Feld = "Payload"
#     image: np.ndarray
#
#     # Host-Zeitstempel (Sekunden) -> time.perf_counter(), time.time()
#     #   Nutzen: Latenzmessung, Dropout-Analyse, Zeitbasis in der Pipeline
#     ts_host_s: float
#
#     # Device-Zeitstempel (Nanosekunden) [falls Kamera das liefert]
#     ts_device_ns: Optional[int] # entweder Typ "int" oder "None" (None besonders für Sim relevant)
#     # if frame.ts_device_ns is not None:
#     #     t = frame.ts_device_ns
#     # else:
#     #     t = frame.ts_host_s
#     #
#     # in Tabellen:
#     # df["ts_device_ns"] = [frame.ts_device_ns]
#
#     # laufende ID
#     # Nutzen: Dropouts werden sichtbar (fehlende IDs), alignments/joints in Tabellen leichter
#     frame_id: int
#
#     # flexibles Feld für alle möglichen Metadaten, die später entstehen:
#     #   Exposure, Gain, ROI, PixelFormat, Temperatur, Firmware, etc...)
#     # pro Run, evtl pro Frame dokumentieren für FDM
#     camera_meta: dict[str, Any] = field(default_factory=dict) # pixel_format, fps, roi, device (basler: exposure,
#
#
#
# # # src/foosball_skill_sequencing/acquisition/types.py
# # from __future__ import annotations
# #
# # from dataclasses import dataclass
# # from datetime import datetime, timezone
# # from typing import Any, Optional
# #
# # import numpy as np
# #
# # from datetime import datetime
# # from zoneinfo import ZoneInfo  # Python ≥3.9
# #
# # _BERLIN = ZoneInfo("Europe/Berlin")
# #
# # def utc_now_rfc3339_micro() -> str:
# #     # standard: RFC 3339 (ISO 8601 profile), localized to Europe/Berlin
# #     return datetime.now(_BERLIN).isoformat(timespec="microseconds")
# #
# #
# # # def utc_now_rfc3339_micro() -> str:
# # #     """
# # #     Wallclock timestamp in RFC3339, UTC, microsecond resolution.
# # #     # standard: RFC 3339 (ISO 8601 profile)
# # #     """
# # #     return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
# #
# #
# # @dataclass(frozen=True, slots=True)
# # class FrameRecord:
# #     """
# #     One acquired raw frame + timestamps + minimal metadata.
# #
# #     Timestamps:
# #     - ts_utc: wall-clock at receipt (UTC)
# #       # standard: RFC 3339 (ISO 8601 profile)
# #     - ts_host_ns: monotonic host timestamp at receipt
# #       # standard: OpenTelemetry timing notion (monotonic host clock) (adapted)
# #     - ts_device_raw: device-provided timestamp (raw unit, camera-specific)
# #       # standard: GenICam/Pylon timestamp concept (raw)
# #     """
# #     frame_id: int  # project-specific: sequential, must be lückenlos
# #     image: np.ndarray
# #
# #     ts_utc: str
# #     ts_host_ns: int
# #     ts_device_raw: Optional[int]
# #
# #     # Optional identifiers from camera if available
# #     device_frame_counter: Optional[int]  # standard: GenICam ChunkFramecounter concept (if enabled) | otherwise TODO
# #     device_block_id: Optional[int]  # pylon GrabResult.BlockID (implementation-specific)
# #
# #     pixel_format: Optional[str]  # standard: GenICam SFNC PixelFormat (concept)
# #     width: int  # standard: GenICam SFNC Width (concept)
# #     height: int  # standard: GenICam SFNC Height (concept)
# #
# #
# # @dataclass(frozen=True, slots=True)
# # class RunIntegrity:
# #     """
# #     Derived integrity signals for logging/manifest.
# #     """
# #     frames_written: int
# #     first_frame_id: int
# #     last_frame_id: int
# #     dropped_frames: int  # derived via monotonic id continuity
# #     drop_detected: bool
# #     first_ts_utc: str
# #     last_ts_utc: str
# #     first_ts_host_ns: int
# #     last_ts_host_ns: int
# #     first_ts_device_raw: Optional[int]
# #     last_ts_device_raw: Optional[int]
# #     mean_dt_host_ms: Optional[float]
# #     max_dt_host_ms: Optional[float]
# #     min_dt_host_ms: Optional[float]
# #
# #
# # @dataclass(frozen=True, slots=True)
# # class CameraRuntimeInfo:
# #     """
# #     Runtime camera identification read from device at start.
# #
# #     # standard: W3C PROV (prov:Agent attributes) (adapted)
# #     """
# #     vendor: Optional[str]
# #     model: Optional[str]
# #     serial_number: Optional[str]
# #     firmware_version: Optional[str]
# #     device_version: Optional[str]
# #
# #
# # @dataclass(frozen=True, slots=True)
# # class RunStartRecord:
# #     """
# #     Minimal record written immediately at run start.
# #
# #     # standard: W3C PROV (prov:Activity start) (adapted)
# #     """
# #     run_id: str
# #     start_time_utc: str  # standard: RFC 3339
# #     device_kind: str
# #     camera_runtime: CameraRuntimeInfo
# #     stream_policy_path: str
# #     camera_config_path: str
# #     notes: dict[str, Any]
