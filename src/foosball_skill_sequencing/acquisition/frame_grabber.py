"""
Loop + Backpressure + Drop-Policy

In Live-Systemen ist die Kamera oft schneller/konstanter als die Verarbeitung (CV).
Ohne Pufferung & definerter Drop-Regelung kommt es zu:
    - "Ruckeln" (Processing blockiert Acquisition)
    - unkontrolliertes Memory-Wachstum
    - nicht reduzierbare Dropouts

FrameGrabber entkoppelt...:
    - Producer:     Kamera erzeugt Frames (möglichst konstant)
    - Consumer:     Verarbeitung liest Frames (kann langsamer sein)
    => Producer läuft in Background-Thread und schreibt Frames in eine bounded Queue

Bounded Queue:
    - Datenstruktur mit einer festen, vordefinierten maximalen Kapazität, die nicht überschritten werden kann.
    - Nutzen im Multi-Threading
    - wenn die Queue...
        - voll ist: Producer blockiert, bis wieder Platz frei ist
        - leer ist: Consumer blockiert, bis neue Daten verfügbar sind
"""
import queue
import threading
# import time
from dataclasses import dataclass
from typing import Iterator, Literal, Optional, Protocol

from .types import Frame


class CameraDevice(Protocol):
    def open(self) -> None: ...
    def close(self) -> None: ...
    def is_open(self) -> bool: ...
    def grab(self) -> Frame: ...



"""
Backpressure-Verhalten
    block:                      
        Producer wartet, bis Consumer Platz schafft
        Vorteil: keine Drops.
        Nachteil: Kamera-Timing kann „stehen bleiben“; du verlierst Real-Time-Charakter.
    drop_newest:                
        Wenn Queue voll, wird das neue Frame verworfen
        Vorteil: Consumer arbeitet „stabil“ alte Frames ab.
        Nachteil: du arbeitest ggf. auf veralteten Frames; für Echtzeitsteuerung schlecht.
    drop_oldest (default):      
        Wenn Queue voll, schmeißt du das älteste Frame weg und nimmst das neue
        Vorteil: Consumer bekommt möglichst aktuelle Frames (typisch für Real-Time).
        Nachteil: du verlierst Frames, aber kontrolliert und messbar.
"""
DropPolicy = Literal["drop_oldest", "drop_newest", "block"]


@dataclass
class GrabberStats:
    frames_produced: int = 0
    frames_delivered: int = 0
    frames_dropped: int = 0
    last_ts_host_s: Optional[float] = None

    def snapshot(self) -> dict:
        """
        frames_produced: wie viele Frames Kamera geliefert hat
        frames_delivered: wie viele Frames downstream verarbeit
        frames_dropped: wie viele Frames verworfen wurden
        last_ts_host_s: last seen timestamp (Debug/Monitoring) -> zB. 795830.0456369

        :return:
        """
        return {
            "frames_produced": self.frames_produced,
            "frames_delivered": self.frames_delivered,
            "frames_dropped": self.frames_dropped,
            "last_ts_host_s": self.last_ts_host_s,
        }


class FrameGrabber:
    """
    Background grabber thread + consumer iterator.

    Motivation:
    - decouple camera timing from downstream processing
    - explicitly control backpressure behavior via drop policy
    """
    def __init__(
        self,
        device: CameraDevice,
        buffer_count: int = 10,
        drop_policy: DropPolicy = "drop_oldest", # für Live-Feedback wichtig
    ) -> None:
        if buffer_count < 1:
            raise ValueError("buffer_count must be >= 1")

        self._device = device
        self._drop_policy = drop_policy
        self._q: queue.Queue[Frame] = queue.Queue(maxsize=buffer_count)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.stats = GrabberStats()

        self._producer_exc: Exception | None = None
        self._producer_exc_str: str | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("FrameGrabber already started")

        self._stop.clear()
        self._device.open()

        self._thread = threading.Thread(target=self._producer_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._device.is_open():
            self._device.close()

        # Drain queue to avoid keeping large arrays alive
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def __enter__(self) -> "FrameGrabber":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()

    def frames(self, timeout_s: float = 1.0) -> Iterator[Frame]:
        """
        Consumer iterator.
        If no frames are produced, throw "TimeoutError".

        timeout_s:
            How long to wait for next frame before raising TimeoutError.
        """
        while not self._stop.is_set():
            try:
                frame = self._q.get(timeout=timeout_s)
            except queue.Empty:
                # Wenn Producer gestorben ist: echten Grund melden
                if self._producer_exc is not None:
                    raise RuntimeError(
                        f"Producer thread stopped due to: {self._producer_exc_str}") from self._producer_exc
                raise TimeoutError("No frame received within timeout") from None

            self.stats.frames_delivered += 1
            yield frame

    def is_running(self) -> bool:
        return self._thread is not None and not self._stop.is_set()

    # -------------------------
    # Internal
    # -------------------------
    def _producer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._device.grab()
            except Exception as e:
                # In a production system, log + stop.
                self._producer_exc = e
                self._producer_exc_str = repr(e)
                self._stop.set()
                break

            self.stats.frames_produced += 1
            self.stats.last_ts_host_s = frame.ts_host_s

            if self._drop_policy == "block":
                # blocks until space available
                self._q.put(frame)
                continue

            if self._drop_policy == "drop_newest":
                # if full, drop the incoming frame
                if self._q.full():
                    self.stats.frames_dropped += 1
                    continue
                self._q.put(frame)
                continue

            # drop_oldest (default): if full, pop one then put
            if self._q.full():
                try:
                    _ = self._q.get_nowait()
                    self.stats.frames_dropped += 1
                except queue.Empty:
                    pass
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                # race condition fallback
                self.stats.frames_dropped += 1
                continue


# from dataclasses import dataclass, field
# from typing import Any, Optional
#
# import numpy as np
#
# '''
#     frozen=True:    Frame ist "immutable" (wichtig für Threads)
#     slots=True:     Speicher- und Zugriffsoptimierung
# '''
#
#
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
#     ts_device_ns: Optional[int]  # entweder Typ "int" oder "None" (None besonders für Sim relevant)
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
#     camera_meta: dict[str, Any] = field(default_factory=dict)  # pixel_format, fps, roi, device (basler: exposure,
#
#

# """
# Loop + Backpressure + Drop-Policy
#
# In Live-Systemen ist die Kamera oft schneller/konstanter als die Verarbeitung (CV).
# Ohne Pufferung & definerter Drop-Regelung kommt es zu:
#     - "Ruckeln" (Processing blockiert Acquisition)
#     - unkontrolliertes Memory-Wachstum
#     - nicht reduzierbare Dropouts
#
# FrameGrabber entkoppelt...:
#     - Producer:     Kamera erzeugt Frames (möglichst konstant)
#     - Consumer:     Verarbeitung liest Frames (kann langsamer sein)
#     => Producer läuft in Background-Thread und schreibt Frames in eine bounded Queue
#
# Bounded Queue:
#     - Datenstruktur mit einer festen, vordefinierten maximalen Kapazität, die nicht überschritten werden kann.
#     - Nutzen im Multi-Threading
#     - wenn die Queue...
#         - voll ist: Producer blockiert, bis wieder Platz frei ist
#         - leer ist: Consumer blockiert, bis neue Daten verfügbar sind
# """
# import queue
# import threading
# # import time
# from dataclasses import dataclass
# from typing import Iterator, Literal, Optional, Protocol
#
# from .types import Frame
#
#
# class CameraDevice(Protocol):
#     def open(self) -> None: ...
#     def close(self) -> None: ...
#     def is_open(self) -> bool: ...
#     def grab(self) -> Frame: ...
#
#
#
# """
# Backpressure-Verhalten
#     block:
#         Producer wartet, bis Consumer Platz schafft
#         Vorteil: keine Drops.
#         Nachteil: Kamera-Timing kann „stehen bleiben“; du verlierst Real-Time-Charakter.
#     drop_newest:
#         Wenn Queue voll, wird das neue Frame verworfen
#         Vorteil: Consumer arbeitet „stabil“ alte Frames ab.
#         Nachteil: du arbeitest ggf. auf veralteten Frames; für Echtzeitsteuerung schlecht.
#     drop_oldest (default):
#         Wenn Queue voll, schmeißt du das älteste Frame weg und nimmst das neue
#         Vorteil: Consumer bekommt möglichst aktuelle Frames (typisch für Real-Time).
#         Nachteil: du verlierst Frames, aber kontrolliert und messbar.
# """
# DropPolicy = Literal["drop_oldest", "drop_newest", "block"]
#
#
# @dataclass
# class GrabberStats:
#     frames_produced: int = 0
#     frames_delivered: int = 0
#     frames_dropped: int = 0
#     last_ts_host_s: Optional[float] = None
#
#     def snapshot(self) -> dict:
#         """
#         frames_produced: wie viele Frames Kamera geliefert hat
#         frames_delivered: wie viele Frames downstream verarbeit
#         frames_dropped: wie viele Frames verworfen wurden
#         last_ts_host_s: last seen timestamp (Debug/Monitoring) -> zB. 795830.0456369
#
#         :return:
#         """
#         return {
#             "frames_produced": self.frames_produced,
#             "frames_delivered": self.frames_delivered,
#             "frames_dropped": self.frames_dropped,
#             "last_ts_host_s": self.last_ts_host_s,
#         }
#
#
# class FrameGrabber:
#     """
#     Background grabber thread + consumer iterator.
#
#     Motivation:
#     - decouple camera timing from downstream processing
#     - explicitly control backpressure behavior via drop policy
#     """
#     def __init__(
#         self,
#         device: CameraDevice,
#         buffer_count: int = 10,
#         drop_policy: DropPolicy = "drop_oldest", # für Live-Feedback wichtig
#     ) -> None:
#         if buffer_count < 1:
#             raise ValueError("buffer_count must be >= 1")
#
#         # self._device = device
#         self._drop_policy = drop_policy
#         self._q: queue.Queue[Frame] = queue.Queue(maxsize=buffer_count)
#         self._stop = threading.Event()
#         self._thread: Optional[threading.Thread] = None
#         self.stats = GrabberStats()
#
#         self._producer_exc: Exception | None = None
#         self._producer_exc_str: str | None = None
#
#     def start(self) -> None:
#         if self._thread is not None:
#             raise RuntimeError("FrameGrabber already started")
#
#         self._stop.clear()
#         self._device.open()
#
#         self._thread = threading.Thread(target=self._producer_loop, daemon=True)
#         self._thread.start()
#
#     def stop(self) -> None:
#         self._stop.set()
#         if self._thread is not None:
#             self._thread.join(timeout=2.0)
#             self._thread = None
#         if self._device.is_open():
#             self._device.close()
#
#         # Drain queue to avoid keeping large arrays alive
#         try:
#             while True:
#                 self._q.get_nowait()
#         except queue.Empty:
#             pass
#
#     def __enter__(self) -> "FrameGrabber":
#         self.start()
#         return self
#
#     def __exit__(self, exc_type, exc, tb) -> None:
#         self.stop()
#
#     def frames(self, timeout_s: float = 1.0) -> Iterator[Frame]:
#         """
#         Consumer iterator.
#         If no frames are produced, throw "TimeoutError".
#
#         timeout_s:
#             How long to wait for next frame before raising TimeoutError.
#         """
#         while not self._stop.is_set():
#             try:
#                 frame = self._q.get(timeout=timeout_s)
#             except queue.Empty:
#                 # Wenn Producer gestorben ist: echten Grund melden
#                 if self._producer_exc is not None:
#                     raise RuntimeError(
#                         f"Producer thread stopped due to: {self._producer_exc_str}") from self._producer_exc
#                 raise TimeoutError("No frame received within timeout") from None
#
#             self.stats.frames_delivered += 1
#             yield frame
#
#     def is_running(self) -> bool:
#         return self._thread is not None and not self._stop.is_set()
#
#     # -------------------------
#     # Internal
#     # -------------------------
#     def _producer_loop(self) -> None:
#         while not self._stop.is_set():
#             try:
#                 frame = self._device.grab()
#             except Exception as e:
#                 # In a production system, log + stop.
#                 self._producer_exc = e
#                 self._producer_exc_str = repr(e)
#                 self._stop.set()
#                 break
#
#             self.stats.frames_produced += 1
#             self.stats.last_ts_host_s = frame.ts_host_s
#
#             if self._drop_policy == "block":
#                 # blocks until space available
#                 self._q.put(frame)
#                 continue
#
#             if self._drop_policy == "drop_newest":
#                 # if full, drop the incoming frame
#                 if self._q.full():
#                     self.stats.frames_dropped += 1
#                     continue
#                 self._q.put(frame)
#                 continue
#
#             # drop_oldest (default): if full, pop one then put
#             if self._q.full():
#                 try:
#                     _ = self._q.get_nowait()
#                     self.stats.frames_dropped += 1
#                 except queue.Empty:
#                     pass
#             try:
#                 self._q.put_nowait(frame)
#             except queue.Full:
#                 # race condition fallback
#                 self.stats.frames_dropped += 1
#                 continue
#
#
# # # src/foosball_skill_sequencing/acquisition/frame_grabber.py
# # from __future__ import annotations
# #
# # import time
# # from dataclasses import dataclass
# # from typing import Optional
# #
# # import numpy as np
# #
# # from .types import FrameRecord, utc_now_rfc3339_micro
# # from .basler_camera.basler_config import BaslerCameraConfig
# #
# # try:
# #     from pypylon import pylon as py
# # except Exception as e:  # pragma: no cover
# #     py = None  # type: ignore[assignment]
# #     _PYPYLON_IMPORT_ERROR = e
# #
# #
# # @dataclass
# # class GrabStats:
# #     produced: int = 0
# #     last_frame_id: Optional[int] = None
# #     last_ts_host_ns: Optional[int] = None
# #
# #     def snapshot(self) -> dict:
# #         return {
# #             "frames_produced": self.produced,
# #             "last_frame_id": self.last_frame_id,
# #             "last_ts_host_ns": self.last_ts_host_ns,
# #         }
# #
# #
# # class BaslerFrameGrabber:
# #     """
# #     Synchronous grabber using pypylon.
# #
# #     Guarantees:
# #     - timestamps captured per frame:
# #       - ts_utc (RFC3339 UTC) at receipt
# #       - ts_host_ns (perf_counter_ns) at receipt
# #       - ts_device_raw (grab.TimeStamp) if available
# #     - no async processing
# #     """
# #     def __init__(self, cfg: BaslerCameraConfig) -> None:
# #         if py is None:  # pragma: no cover
# #             raise ImportError("pypylon is not available.") from _PYPYLON_IMPORT_ERROR
# #
# #         self.cfg = cfg
# #         self.cam: Optional["py.InstantCamera"] = None
# #         self.stats = GrabStats()
# #         self._frame_id = 0
# #
# #     def __enter__(self) -> "BaslerFrameGrabber":
# #         self.open()
# #         return self
# #
# #     def __exit__(self, exc_type, exc, tb) -> None:
# #         self.close()
# #
# #     def open(self) -> None:
# #         tl = py.TlFactory.GetInstance()
# #         devices = tl.EnumerateDevices()
# #         if not devices:
# #             raise RuntimeError("No Basler/Pylon devices found.")
# #
# #         serial = self.cfg.identification.serial_number
# #         dev_info = None
# #         if serial:
# #             for d in devices:
# #                 try:
# #                     if d.GetSerialNumber() == serial:
# #                         dev_info = d
# #                         break
# #                 except Exception:
# #                     continue
# #             if dev_info is None:
# #                 raise RuntimeError(f"Basler device with serial_number='{serial}' not found.")
# #         else:
# #             dev_info = devices[0]
# #
# #         cam = py.InstantCamera(tl.CreateDevice(dev_info))
# #         cam.Open()
# #
# #         # deterministic baseline
# #         self._apply_userset(cam)
# #
# #         # transport buffers (host-side)
# #         try:
# #             cam.MaxNumBuffer = int(self.cfg.transport.host_buffer_count)
# #         except Exception:
# #             pass
# #
# #         # apply acquisition nodes
# #         self._apply_acquisition(cam)
# #
# #         # start grabbing
# #         try:
# #             cam.StartGrabbing(py.GrabStrategy_OneByOne, py.GrabLoop_ProvidedByUser)
# #         except Exception:
# #             cam.StartGrabbing(py.GrabStrategy_LatestImageOnly, py.GrabLoop_ProvidedByUser)
# #
# #         self.cam = cam
# #         self._frame_id = 0
# #         self.stats = GrabStats()
# #
# #     def close(self) -> None:
# #         if self.cam is None:
# #             return
# #         try:
# #             if self.cam.IsGrabbing():
# #                 self.cam.StopGrabbing()
# #         except Exception:
# #             pass
# #         try:
# #             if self.cam.IsOpen():
# #                 self.cam.Close()
# #         except Exception:
# #             pass
# #         self.cam = None
# #
# #     def grab(self, timeout_ms: int = 2000) -> FrameRecord:
# #         if self.cam is None:
# #             raise RuntimeError("BaslerFrameGrabber is not open().")
# #
# #         # receipt timestamps
# #         ts_host_ns = time.perf_counter_ns()  # standard: OpenTelemetry timing notion (adapted)
# #         ts_utc = utc_now_rfc3339_micro()  # standard: RFC 3339
# #
# #         grab = self.cam.RetrieveResult(timeout_ms, py.TimeoutHandling_ThrowException)
# #         try:
# #             if not grab.GrabSucceeded():
# #                 msg = (
# #                     f"Grab failed. ErrorCode={getattr(grab, 'ErrorCode', None)} "
# #                     f"ErrorDescription={getattr(grab, 'ErrorDescription', None)}"
# #                 )
# #                 raise RuntimeError(msg)
# #
# #             # raw array (no conversion)
# #             img = grab.Array
# #             if not isinstance(img, np.ndarray):
# #                 img = np.asarray(img)
# #
# #             # device timestamp (raw units)
# #             ts_dev_raw: Optional[int]
# #             try:
# #                 ts_dev_raw = int(grab.TimeStamp)
# #             except Exception:
# #                 ts_dev_raw = None
# #
# #             # optional ids
# #             dev_block_id = None
# #             try:
# #                 dev_block_id = int(grab.BlockID)
# #             except Exception:
# #                 dev_block_id = None
# #
# #             # NOTE: chunk frame counter requires enabling chunk data; keep TODO
# #             dev_frame_counter = None
# #
# #             h, w = int(img.shape[0]), int(img.shape[1])
# #             rec = FrameRecord(
# #                 frame_id=self._frame_id,
# #                 image=img,
# #                 ts_utc=ts_utc,
# #                 ts_host_ns=ts_host_ns,
# #                 ts_device_raw=ts_dev_raw,
# #                 device_frame_counter=dev_frame_counter,
# #                 device_block_id=dev_block_id,
# #                 pixel_format=self.cfg.acquisition.pixel_format,
# #                 width=w,
# #                 height=h,
# #             )
# #
# #             self._frame_id += 1
# #             self.stats.produced += 1
# #             self.stats.last_frame_id = rec.frame_id
# #             self.stats.last_ts_host_ns = rec.ts_host_ns
# #             return rec
# #         finally:
# #             try:
# #                 grab.Release()
# #             except Exception:
# #                 pass
# #
# #     # -----------------------------
# #     # Node application
# #     # -----------------------------
# #     def _apply_userset(self, cam: "py.InstantCamera") -> None:
# #         us = self.cfg.acquisition.user_set
# #         if us.load:
# #             try:
# #                 cam.UserSetSelector.Value = us.selector  # standard: GenICam UserSetSelector (concept)
# #                 cam.UserSetLoad.Execute()  # standard: GenICam UserSetLoad (concept)
# #             except Exception:
# #                 pass
# #
# #     def _apply_acquisition(self, cam: "py.InstantCamera") -> None:
# #         acq = self.cfg.acquisition
# #
# #         # Exposure
# #         try:
# #             cam.ExposureAuto.SetValue("Off")  # standard: GenICam ExposureAuto (concept)
# #         except Exception:
# #             pass
# #         try:
# #             cam.ExposureTime.SetValue(float(acq.exposure_time_us))  # standard: GenICam ExposureTime (concept)
# #         except Exception:
# #             pass
# #
# #         # Gain (optional)
# #         if acq.gain_db is not None:
# #             try:
# #                 cam.GainAuto.SetValue("Off")  # standard: GenICam GainAuto (concept)
# #             except Exception:
# #                 pass
# #             try:
# #                 cam.Gain.SetValue(float(acq.gain_db))  # standard: GenICam Gain (concept)
# #             except Exception:
# #                 pass
# #
# #         # Gamma (optional)
# #         if acq.gamma is not None:
# #             try:
# #                 cam.GammaEnable.SetValue(True)  # standard: GenICam GammaEnable (concept)
# #             except Exception:
# #                 pass
# #             try:
# #                 cam.Gamma.SetValue(float(acq.gamma))  # standard: GenICam Gamma (concept)
# #             except Exception:
# #                 pass
# #
# #         # PixelFormat
# #         try:
# #             cam.PixelFormat.SetValue(str(acq.pixel_format))  # standard: GenICam PixelFormat (concept)
# #         except Exception:
# #             pass
# #
# #         # ROI (ordering: offsets -> size -> offsets)
# #         if acq.roi is not None:
# #             roi = acq.roi
# #             try:
# #                 cam.OffsetX.SetValue(0)  # standard: GenICam OffsetX (concept)
# #                 cam.OffsetY.SetValue(0)  # standard: GenICam OffsetY (concept)
# #             except Exception:
# #                 pass
# #
# #             try:
# #                 cam.Width.SetValue(int(roi.width))  # standard: GenICam Width (concept)
# #                 cam.Height.SetValue(int(roi.height))  # standard: GenICam Height (concept)
# #             except Exception:
# #                 pass
# #
# #             try:
# #                 cam.OffsetX.SetValue(int(roi.offset_x))  # standard: GenICam OffsetX (concept)
# #                 cam.OffsetY.SetValue(int(roi.offset_y))  # standard: GenICam OffsetY (concept)
# #             except Exception:
# #                 pass
# #
# #         # FPS
# #         if acq.acquisition_frame_rate_enable:
# #             try:
# #                 cam.AcquisitionFrameRateEnable.SetValue(True)  # standard: GenICam AcquisitionFrameRateEnable (concept)
# #             except Exception:
# #                 pass
# #             try:
# #                 cam.AcquisitionFrameRate.SetValue(float(acq.acquisition_fps))  # standard: GenICam AcquisitionFrameRate (concept)
# #             except Exception:
# #                 pass
