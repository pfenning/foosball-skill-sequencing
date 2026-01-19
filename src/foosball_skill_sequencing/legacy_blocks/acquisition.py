"""
Live-Pipeline Runner! (Capture -> Preprocess/Mapping -> CV -> Output)
laufender Acquisition- und Processing-Loop:
    > registriert den ImageHandler() als Callback
    > startet kontinuierliches Grabbing (LatestImages)
    > pollt das neue Bild (handler.new_image)
    > führt pro neuem Bild aus:
        - Timing/Debug-Logging?
        - Mapping (Undistor + Homography vie "map_combined)
        - optionales Speichern
        - CV-Auswertung "run_cv(img_mono, timestamp_img)"
        - optionales Zwischenspeichern in "img_list"
    > throttled auf fps (softwareseitig) mit "perf_sleep"
    > beendet korrekt (StopGrabbing + Deregister)
Input:
    > keine formellen inputs, aber globals:

    > implizite Abhängigkeit auf "stop_grabbing()"
Output:
    > Wert "0" (irrelevant)
    > side effects:
        - startet/stopt Kamera-Grabbing
        - schreibt ggf. Bilder auf Platte
        - füllt Debug-Listen ("t_diff_list", "img_timestamp_last", "sleep_time_list")
        - füllt "img_list"
        - setzt/liest "handler"-State
WICHTIG:
    - live:     verarbeitet fortlaufend neue frames
    - offline:  "read_img(Path) lädt gespeicherte Bilder und ruft für jedes Bild ebenfalls
"""


def BackGroundLoopSample():
    global frame, save_dir, t_last, t_diff_list, img_timestamp_list, sleep_time_list, img_counter
    if img_list_on:
        global img_list
    handler = camera_handler._ImageHandler()  # handler = ImageHandler()
    # register with the pylon loop
    cam.RegisterImageEventHandler(handler, py.RegistrationMode_ReplaceAll, py.Cleanup_None)
    # cam.StartGrabbingMax( 100, py.GrabStrategy_LatestImages, py.GrabLoop_ProvidedByInstantCamera) # fetch n images with background loop
    cam.StartGrabbing(py.GrabStrategy_LatestImages, py.GrabLoop_ProvidedByInstantCamera)  # startet grabbing bis abbruch
    threading.Thread(target=stop_grabbing, args=(cam,), daemon=True).start()  # thread um Messung über enter zu beenden
    try:
        while cam.IsGrabbing():
            start_time = time.perf_counter()
            with handler.lock:
                if handler.new_image:  # -------------- neues image pollen??
                    # Debug Timestamps
                    if debug_on:
                        t_now = time.perf_counter()
                        t_diff = t_now - t_last
                        t_last = t_now
                        t_diff_list.append(t_diff)

                    # ==== Grab image ====
                    img_mono_raw, timestamp = camera.pop_latest()
                    img_mono_raw = handler.img  # handler wird hier gelesen
                    timestamp_img = handler.timestamp
                    if debug_on:
                        img_timestamp_list.append(timestamp_img)

                    # ==== Mapping ====
                    # H neu bestimmen: TODO
                    # img_mono = cv2.remap(img_mono_raw, map1, map2, cv2.INTER_LINEAR)
                    # get_H(img_mono)
                    # Kombinierte Transformation Kamera-Kalibrierung + Homographie
                    if linear_interpolation_on:
                        img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
                    else:
                        img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)
                    # Bild direkt speichern
                    if save_img_in_loop:
                        img_rgb = cv2.cvtColor(img_mono_raw, cv2.COLOR_BAYER_RG2RGB)
                        if linear_interpolation_on:
                            img_rgb = cv2.remap(img_rgb, map1_combined, map2_combined, cv2.INTER_LINEAR)
                        else:
                            img_rgb = cv2.remap(img_rgb, map1_combined, map2_combined, cv2.INTER_NEAREST)

                        pfad = r"C:\Users\schwerdtfeger\Desktop"
                        name_img_sve = f"img_{img_counter}.png"
                        cv2.imwrite(os.path.join(pfad, name_img_sve), img_rgb)
                        img_counter += 1

                    # ==== CV für ein Bild ====
                    run_cv(img_mono, timestamp_img)
                    if img_list_on:
                        img_list.append(img_mono_raw)
                    handler.new_image = False  # hier wird handler.new image zurückgesetzt

                    # TODO ist das überhaupt nötig?? Reicht handler.new_image?
                    dif_time = time.perf_counter() - start_time
                    if dif_time < 1 / fps:
                        sleep_time = 1 / fps - dif_time
                        # time.sleep(dif_time)
                        # time.sleep(sleep_time)
                        perf_sleep(sleep_time)
                        sleep_time_list.append(sleep_time)
                    else:
                        sleep_time_list.append(0)
    finally:
        cam.StopGrabbing()
        cam.DeregisterImageEventHandler(handler)
    # return 0


# funktion zum beenden der Messung
def stop_grabbing(cam):
    input("Enter zum beenden")
    cam.StopGrabbing()

# statt live bilder der kamer werden hier gespeicherte bilder verwendet
def read_img(path):
    for datei in os.listdir(path):
        if datei.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
            bildpfad = os.path.join(path, datei)
            img_mono_raw = cv2.imread(bildpfad)
            img_mono_raw = cv2.cvtColor(img_mono_raw, cv2.COLOR_BGR2GRAY)
            if linear_interpolation_on:
                img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_LINEAR)
            else:
                img_mono = cv2.remap(img_mono_raw, map_combined, None, cv2.INTER_NEAREST)
            run_cv(img_mono, 0)

# von Janosch
def perf_sleep(seconds):
    clk = time.perf_counter()
    if seconds > 5e-3: # um aufrufe von perf_counter zu reduzieren: 1e-3
        time.sleep(seconds - 5e-3)
    while (time.perf_counter() - clk) < seconds:
        continue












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
#
# from __future__ import annotations
#
# import argparse
# import threading
# import time
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Iterable, Iterator, Optional
#
# import numpy as np
#
# try:
#     import cv2
# except Exception as e:  # pragma: no cover
#     raise RuntimeError("OpenCV (cv2) is required for acquisition.py") from e
#
#
# @dataclass(frozen=True)
# class Frame:
#     img: np.ndarray
#     timestamp: float
#     source_id: str = ""
#     frame_id: Optional[int] = None
#
#
# def iter_image_files(folder: Path) -> Iterable[Path]:
#     exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
#     for p in sorted(folder.rglob("*")):
#         if p.suffix.lower() in exts:
#             yield p
#
#
# def iter_frames_offline(folder: str | Path) -> Iterator[Frame]:
#     folder = Path(folder)
#     if not folder.exists():
#         raise FileNotFoundError(str(folder))
#
#     for i, img_path in enumerate(iter_image_files(folder)):
#         img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
#         if img is None:
#             continue
#         yield Frame(img=img, timestamp=time.perf_counter(), source_id=str(img_path), frame_id=i)
#
#
# class PylonCameraSource:
#     """Basler pypylon source.
#
#     This keeps the interface small and avoids deep coupling.
#     Stop behavior: a background thread waits for Enter and requests stop.
#     """
#
#     def __init__(
#         self,
#         serial: Optional[str] = None,
#         pixel_format: str = "Mono8",
#         exposure_us: Optional[float] = None,
#         gain: Optional[float] = None,
#     ) -> None:
#         self.serial = serial
#         self.pixel_format = pixel_format
#         self.exposure_us = exposure_us
#         self.gain = gain
#
#         try:
#             from pypylon import pylon as py  # type: ignore
#         except Exception as e:  # pragma: no cover
#             raise RuntimeError(
#                 "pypylon is required for live acquisition. Install pypylon or use offline mode."
#             ) from e
#
#         self._py = py
#         self._stop = threading.Event()
#         self._cam = None
#
#     def _open(self) -> None:
#         py = self._py
#         tl_factory = py.TlFactory.GetInstance()
#         devices = tl_factory.EnumerateDevices()
#         if not devices:
#             raise RuntimeError("No Basler camera found")
#
#         if self.serial is None:
#             dev = devices[0]
#         else:
#             dev = None
#             for d in devices:
#                 if getattr(d, "GetSerialNumber", lambda: "")() == self.serial:
#                     dev = d
#                     break
#             if dev is None:
#                 raise RuntimeError(f"Camera with serial {self.serial} not found")
#
#         cam = py.InstantCamera(tl_factory.CreateDevice(dev))
#         cam.Open()
#
#         # Basic configuration
#         if hasattr(cam, "PixelFormat"):
#             try:
#                 cam.PixelFormat.SetValue(self.pixel_format)
#             except Exception:
#                 pass
#         if self.exposure_us is not None and hasattr(cam, "ExposureTime"):
#             try:
#                 cam.ExposureTime.SetValue(float(self.exposure_us))
#             except Exception:
#                 pass
#         if self.gain is not None and hasattr(cam, "Gain"):
#             try:
#                 cam.Gain.SetValue(float(self.gain))
#             except Exception:
#                 pass
#
#         self._cam = cam
#
#     def request_stop(self) -> None:
#         self._stop.set()
#
#     def _enter_stop_thread(self) -> None:
#         try:
#             _ = input("Enter to stop acquisition...\n")
#         except Exception:
#             pass
#         self.request_stop()
#
#     def iter_frames(self) -> Iterator[Frame]:
#         py = self._py
#         if self._cam is None:
#             self._open()
#         cam = self._cam
#         assert cam is not None
#
#         self._stop.clear()
#         threading.Thread(target=self._enter_stop_thread, daemon=True).start()
#
#         cam.StartGrabbing(py.GrabStrategy_LatestImageOnly)
#         frame_id = 0
#         try:
#             while cam.IsGrabbing() and not self._stop.is_set():
#                 grab = cam.RetrieveResult(5000, py.TimeoutHandling_ThrowException)
#                 if not grab.GrabSucceeded():
#                     grab.Release()
#                     continue
#                 img = grab.Array  # numpy array
#                 ts = time.perf_counter()
#                 grab.Release()
#
#                 # Ensure contiguous
#                 img = np.ascontiguousarray(img)
#                 yield Frame(img=img, timestamp=ts, source_id="pylon", frame_id=frame_id)
#                 frame_id += 1
#         finally:
#             try:
#                 cam.StopGrabbing()
#             except Exception:
#                 pass
#             try:
#                 cam.Close()
#             except Exception:
#                 pass
#
#
# def _cli() -> None:
#     ap = argparse.ArgumentParser(description="Quick acquisition test")
#     ap.add_argument("--offline", type=str, default=None, help="Folder with images")
#     ap.add_argument("--show", action="store_true", help="Display frames")
#     args = ap.parse_args()
#
#     if args.offline:
#         it = iter_frames_offline(args.offline)
#     else:
#         it = PylonCameraSource().iter_frames()
#
#     for f in it:
#         if args.show:
#             cv2.imshow("frame", f.img)
#             if cv2.waitKey(1) & 0xFF == 27:
#                 break
#     cv2.destroyAllWindows()
#
#
# if __name__ == "__main__":
#     _cli()