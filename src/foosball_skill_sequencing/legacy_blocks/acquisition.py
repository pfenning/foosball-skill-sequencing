"""Block 2: Acquisition (live camera or offline images)

This module isolates frame acquisition from the legacy monolith.
It supports:
- Offline datasets (folder of images)
- Live Basler cameras via pypylon (optional)

Primary API
-----------
- iter_frames_offline(folder) -> Iterator[Frame]
- PylonCameraSource.iter_frames() -> Iterator[Frame]

Datatypes
---------
- Frame.img: numpy.ndarray (OpenCV image, usually uint8)
- Frame.timestamp: float seconds (time.perf_counter basis)
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

try:
    import cv2
except Exception as e:  # pragma: no cover
    raise RuntimeError("OpenCV (cv2) is required for acquisition.py") from e


@dataclass(frozen=True)
class Frame:
    img: np.ndarray
    timestamp: float
    source_id: str = ""
    frame_id: Optional[int] = None


def iter_image_files(folder: Path) -> Iterable[Path]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in exts:
            yield p


def iter_frames_offline(folder: str | Path) -> Iterator[Frame]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(str(folder))

    for i, img_path in enumerate(iter_image_files(folder)):
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        yield Frame(img=img, timestamp=time.perf_counter(), source_id=str(img_path), frame_id=i)


class PylonCameraSource:
    """Basler pypylon source.

    This keeps the interface small and avoids deep coupling.
    Stop behavior: a background thread waits for Enter and requests stop.
    """

    def __init__(
        self,
        serial: Optional[str] = None,
        pixel_format: str = "Mono8",
        exposure_us: Optional[float] = None,
        gain: Optional[float] = None,
    ) -> None:
        self.serial = serial
        self.pixel_format = pixel_format
        self.exposure_us = exposure_us
        self.gain = gain

        try:
            from pypylon import pylon as py  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "pypylon is required for live acquisition. Install pypylon or use offline mode."
            ) from e

        self._py = py
        self._stop = threading.Event()
        self._cam = None

    def _open(self) -> None:
        py = self._py
        tl_factory = py.TlFactory.GetInstance()
        devices = tl_factory.EnumerateDevices()
        if not devices:
            raise RuntimeError("No Basler camera found")

        if self.serial is None:
            dev = devices[0]
        else:
            dev = None
            for d in devices:
                if getattr(d, "GetSerialNumber", lambda: "")() == self.serial:
                    dev = d
                    break
            if dev is None:
                raise RuntimeError(f"Camera with serial {self.serial} not found")

        cam = py.InstantCamera(tl_factory.CreateDevice(dev))
        cam.Open()

        # Basic configuration
        if hasattr(cam, "PixelFormat"):
            try:
                cam.PixelFormat.SetValue(self.pixel_format)
            except Exception:
                pass
        if self.exposure_us is not None and hasattr(cam, "ExposureTime"):
            try:
                cam.ExposureTime.SetValue(float(self.exposure_us))
            except Exception:
                pass
        if self.gain is not None and hasattr(cam, "Gain"):
            try:
                cam.Gain.SetValue(float(self.gain))
            except Exception:
                pass

        self._cam = cam

    def request_stop(self) -> None:
        self._stop.set()

    def _enter_stop_thread(self) -> None:
        try:
            _ = input("Enter to stop acquisition...\n")
        except Exception:
            pass
        self.request_stop()

    def iter_frames(self) -> Iterator[Frame]:
        py = self._py
        if self._cam is None:
            self._open()
        cam = self._cam
        assert cam is not None

        self._stop.clear()
        threading.Thread(target=self._enter_stop_thread, daemon=True).start()

        cam.StartGrabbing(py.GrabStrategy_LatestImageOnly)
        frame_id = 0
        try:
            while cam.IsGrabbing() and not self._stop.is_set():
                grab = cam.RetrieveResult(5000, py.TimeoutHandling_ThrowException)
                if not grab.GrabSucceeded():
                    grab.Release()
                    continue
                img = grab.Array  # numpy array
                ts = time.perf_counter()
                grab.Release()

                # Ensure contiguous
                img = np.ascontiguousarray(img)
                yield Frame(img=img, timestamp=ts, source_id="pylon", frame_id=frame_id)
                frame_id += 1
        finally:
            try:
                cam.StopGrabbing()
            except Exception:
                pass
            try:
                cam.Close()
            except Exception:
                pass


def _cli() -> None:
    ap = argparse.ArgumentParser(description="Quick acquisition test")
    ap.add_argument("--offline", type=str, default=None, help="Folder with images")
    ap.add_argument("--show", action="store_true", help="Display frames")
    args = ap.parse_args()

    if args.offline:
        it = iter_frames_offline(args.offline)
    else:
        it = PylonCameraSource().iter_frames()

    for f in it:
        if args.show:
            cv2.imshow("frame", f.img)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    _cli()