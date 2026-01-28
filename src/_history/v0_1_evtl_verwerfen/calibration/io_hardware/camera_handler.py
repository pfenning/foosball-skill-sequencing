try:
    import pypylon.pylon as py
    PYLON_AVAILABLE = True
except ImportError:
    py = None
    PYLON_AVAILABLE = False

import threading
import time
import traceback




"""
ImageHandler als interne Hilfsklasse:
    BaslerPylonCamera
     ├─ open()
     ├─ start_grabbing()
     ├─ grab()        ← nutzt ImageHandler
     └─ close()
    der Rest des Systems darf diese Klasse nicht direkt sehen!

Pylon-Callback-Handler:
    > wird automatisch von der Basler-Pylon-API aufgerufen, jedes Mal, wenn ein neues Kamerabild verfügbar ist!
    > läuft in SEPARATEM Pylon-Thread
    > Aufgabe:
        - das aktuellste Bild thread-sicher zu puffern
        - signalisieren, dass neues, noch nicht verarbeitetes Bild vorliegt
        - timestamps übernehmen
Funktionstyp:
    Hardware-Callback / Event-Handling
JSON:
    NEIN
Inputs:
    camera:     Pylon-Kameraobjekt # WURDE HIER NICHT GENUTZT
    grabResult: Pylon-GrabResult-Objekt
        grabResult.Array -> NumPy-Array des Bildes
        grabResult.TimeStamp -> Hardware-Zeitstempel der Belichtung
"""
class _ImageHandler(py.ImageEventHandler):
    def __init__(self):
        super().__init__()
        self._lock = threading.Lock() #     self.lock
        self._latest_img = None #           self.img
        self._latest_timestamp = None #     NEU
        self._has_new = False #             NEU
        # self.new_image = False # wird true gesetzt sobald neues bild verfügbar ist
        # self.exposure_start = 0

    def OnImageGrabbed(self, camera, grabResult):
        """ we get called on every image
            !! this code is run in a pylon thread context
            always wrap your code in the try .. except to capture
            errors inside the grabbing as this can't be properly reported from
            the background thread to the foreground python code
        """
        # try:
        #     if grabResult.GrabSucceeded():
        #         with self.lock:
        #             exposure_start_now = grabResult.TimeStamp
        #             if exposure_start_now != self.exposure_start:
        #                 # check image contents
        #                 self.img = grabResult.Array
        #                 self.new_image = True
        #                 self.exposure_start = exposure_start_now
        #                 self.timestamp = grabResult.TimeStamp
        # except Exception as e:
        #     traceback.print_exc()
        try:
            if grabResult.GrabSucceeded():
                ts = grabResult.TimeStamp
                with self._lock:
                    if ts != self._latest_timestamp:
                        self._latest_img = grabResult.Array
                        self._latest_timestamp = ts
                        self._has_new = True
        except Exception:
            traceback.print_exc()

    # NEU:
    def pop_latest(self):
        with self._lock:
            if not self._has_new:
                return None, None
            self._has_new = False
            return self._latest_img, self._latest_timestamp





######################################################################
# PylonAdapter: open/read/close, Basler + ggf. später andere Quellen (über Factory)
"""
BaslerPylonCamera (oder PylonCamera) setzt Parameter aus camera.json.
Die Kamera bekommt eine camera_cfg-Dict-Struktur (aus camera.json), nicht einzelne Parameter.
io_hardware darf functions importieren (z. B. nur leichte Utilities), aber idealerweise nicht nötig

„Kamera verbinden“ (Pylon open + UserSet + Parameter setzen + ROI)
    (cam = py.InstantCamera(...)
"""
# def open():
#     print("open")
#
# def close():
#
# def grab() -> np.ndarray:
#
# timestamp = time.time()

##################################################################