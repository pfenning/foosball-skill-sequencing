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
import time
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
            except Exception:
                # In a production system, log + stop.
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

    def _producer_loop(self) -> None:
        while not self._stop.is_set():
            try:
                frame = self._device.grab()
            except Exception as e:
                # NICHT schlucken: Fehler merken und stop setzen
                self._producer_exc = e
                self._producer_exc_str = repr(e)
                self._stop.set()
                break

            self.stats.frames_produced += 1
            self.stats.last_ts_host_s = frame.ts_host_s

            if self._drop_policy == "block":
                self._q.put(frame)
                continue

            if self._drop_policy == "drop_newest":
                if self._q.full():
                    self.stats.frames_dropped += 1
                    continue
                self._q.put(frame)
                continue

            # drop_oldest
            if self._q.full():
                try:
                    _ = self._q.get_nowait()
                    self.stats.frames_dropped += 1
                except queue.Empty:
                    pass
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                self.stats.frames_dropped += 1
                continue
