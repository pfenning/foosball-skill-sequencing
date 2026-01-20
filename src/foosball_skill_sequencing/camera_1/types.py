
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