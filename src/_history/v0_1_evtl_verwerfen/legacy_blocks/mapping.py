"""
Funktionen alle wieder raus, aber dafür die legacy ber import einbinden und dann hier einfach nur die Funktionen sinnvoll aufrufen!!
"""


# Funktion um H neu zu bestimmen
def get_H(img_mono):
    global cam_px_height, cam_px_width
    # Punkte als numpy-array float32
    points = pick_points(img_mono, 4)
    pts = np.array(points, dtype=np.float32)

    # Punkte sortieren
    sorted_y = pts[np.argsort(pts[:, 1])]
    top_pts = sorted_y[:2]
    bottom_pts = sorted_y[2:]
    pt_1, pt_2 = top_pts[np.argsort(top_pts[:, 0])]
    pt_3, pt_4 = bottom_pts[np.argsort(bottom_pts[:, 0])]

    pts = np.array([pt_1, pt_2, pt_3, pt_4], dtype=np.float32)

    # Breite
    width_unten = np.linalg.norm(pts[3] - pts[2])
    width_oben = np.linalg.norm(pts[1] - pts[0])
    maxWidth = int(max(width_unten, width_oben))

    # Höhe
    height_rechts = np.linalg.norm(pts[1] - pts[3])
    height_links = np.linalg.norm(pts[0] - pts[2])
    maxHeight = int(max(height_rechts, height_links))

    x0, y0 = pts[0]
    x1, y1 = pts[1]
    x2, y2 = pts[2]

    x = int(min(x0, x2))
    y = int(min(y0, y1))

    # Zielpunkte, auf die abgebildet werden soll
    dst = np.array(
        [[x + 0, y + 0], [x + maxWidth - 1, y + 0], [x + 0, y + maxHeight - 1], [x + maxWidth - 1, y + maxHeight - 1]],
        dtype=np.float32)

    H = cv2.getPerspectiveTransform(pts, dst)

    img_mono = cv2.warpPerspective(img_mono, H, (cam_px_width, cam_px_height))
    show_img(img_mono, "Mono_corrected")

    return H




def pick_points(img, n):
    """
    Zeigt das Bild auf 50% Größe und erlaubt dem Benutzer, n Punkte auszuwählen.
    Gibt eine Liste von (x, y)-Koordinaten im Originalbild zurück.
    """
    scale = 0.5
    h, w = img.shape[:2]
    img_small = cv2.resize(img, (int(w * scale), int(h * scale)))
    points = []

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n:
            orig_x = int(x / scale)
            orig_y = int(y / scale)
            points.append((orig_x, orig_y))
            cv2.circle(img_bright, (x, y), 5, (0, 0, 255), -1)
            cv2.imshow("Pick points", img_bright)

    gamma = 0.3  # <1 = heller, >1 = dunkler
    look_up = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
    img_bright = cv2.LUT(img_small, look_up)
    # 2
    cv2.imshow("Pick points", img_bright)
    cv2.setMouseCallback("Pick points", mouse_callback)

    while len(points) < n:
        cv2.waitKey(1)

    cv2.destroyAllWindows()
    return points

def show_img(img, name=" "):
    # global scale, \
    #     gamma
    h, w = img.shape[:2]
    img_scaled = cv2.resize(img, (int(w * setup.scale), int(h * setup.scale)))
    look_up = np.array([((i / 255.0) ** setup.gamma) * 255 for i in range(256)]).astype("uint8")
    img_bright = cv2.LUT(img_scaled, look_up)
    cv2.imshow(name, img_bright)


### Das eigentlich Mapping muss jetzt noch als Funktion beschrieben werden!!
# zB: ''' apply(img, calib) '''




"""
doppelte Funktion
"""
# n punkte in img wähle
# def pick_points(img, n):
#     pos = []
#     scale = 0.5
#
#     # Callback-Funktion für Mausklicks
#     def onclick(event, x, y, flags, param):
#         if event == cv2.EVENT_LBUTTONDOWN:
#             pos.append((x, y))
#             # punkte einzeichnen
#             cv2.circle(display_img, (x, y), radius=2, color=(0, 255, 0), thickness=2)
#             cv2.imshow("get_bitbreite_graycode", display_img)
#
#     display_img = cv2.resize(img.copy(), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
#     cv2.imshow("get_bitbreite_graycode", bright)
#     cv2.setMouseCallback("get_bitbreite_graycode", onclick)
#
#     # Warten, bis n Linien ausgewählt wurden
#     while len(pos) < n:
#         cv2.waitKey(1)  # kleine Pause, um Events zu verarbeiten
#
#     cv2.destroyAllWindows()
#
#     return pos



"""Block 1: Mapping (Undistortion + Homography)

This module isolates geometric image mapping from the legacy monolith.
It is intentionally minimal and can be used in two ways:
1) Imported: ImageMapper.apply(img)
2) Standalone CLI: map a single image or all images in a folder

Datatypes
---------
- Image: numpy.ndarray (H x W) or (H x W x 3) with dtype uint8 (typical OpenCV).
- mtx: 3x3 float array (camera intrinsic matrix)
- dist: 1xN float array (OpenCV distortion coefficients)
- H: 3x3 float array (homography)

Calibration JSON (minimal)
-------------------------
{
  "mtx": [[...],[...],[...]],
  "dist": [...],
  "H": [[...],[...],[...]],
  "output_size": [W, H]   // optional; if missing, input size is used
}

Notes
-----
- If you only want undistortion or only homography, set the other part to null.
# """
#
# from __future__ import annotations
#
# import argparse
# import json
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Optional, Tuple, Union, Iterable
#
# import numpy as np
#
# try:
#     import cv2
# except Exception as e:  # pragma: no cover
#     raise RuntimeError("OpenCV (cv2) is required for mapping.py") from e
#
#
# ArrayLike = Union[np.ndarray, list]
#
#
# def _as_float_array(x: Optional[ArrayLike]) -> Optional[np.ndarray]:
#     if x is None:
#         return None
#     a = np.asarray(x, dtype=np.float64)
#     return a
#
# def load_calibration_json(path: Union[str, Path]) -> dict:
#     path = Path(path)
#     with path.open("r", encoding="utf-8") as f:
#         return json.load(f)
#
#
# @dataclass
# class ImageMapper:
#     """Combine undistortion and homography warping."""
#
#     mtx: Optional[np.ndarray] = None
#     dist: Optional[np.ndarray] = None
#     H: Optional[np.ndarray] = None
#     output_size: Optional[Tuple[int, int]] = None  # (W, H)
#
#     def __post_init__(self) -> None:
#         self.mtx = _as_float_array(self.mtx)
#         self.dist = _as_float_array(self.dist)
#         self.H = _as_float_array(self.H)
#         if self.output_size is not None:
#             w, h = int(self.output_size[0]), int(self.output_size[1])
#             self.output_size = (w, h)
#
#         self._undist_map1 = None
#         self._undist_map2 = None
#         self._undist_size = None
#
#     @classmethod
#     def from_json(cls, path: Union[str, Path]) -> "ImageMapper":
#         d = load_calibration_json(path)
#         return cls(
#             mtx=d.get("mtx"),
#             dist=d.get("dist"),
#             H=d.get("H"),
#             output_size=tuple(d["output_size"]) if d.get("output_size") else None,
#         )
#
#     def _ensure_undist_maps(self, size_hw: Tuple[int, int]) -> None:
#         if self.mtx is None or self.dist is None:
#             return
#         h, w = size_hw
#         if self._undist_size == (h, w) and self._undist_map1 is not None:
#             return
#         newcameramtx, _roi = cv2.getOptimalNewCameraMatrix(self.mtx, self.dist, (w, h), 1, (w, h))
#         self._undist_map1, self._undist_map2 = cv2.initUndistortRectifyMap(
#             self.mtx, self.dist, None, newcameramtx, (w, h), cv2.CV_16SC2
#         )
#         self._undist_size = (h, w)
#
#     def apply(self, img: np.ndarray) -> np.ndarray:
#         """Apply undistortion and/or homography. Returns a new image."""
#         if img is None:
#             raise ValueError("img must not be None")
#
#         out = img
#
#         # Step 1: Undistortion
#         if self.mtx is not None and self.dist is not None:
#             h, w = out.shape[:2]
#             self._ensure_undist_maps((h, w))
#             if self._undist_map1 is None:
#                 raise RuntimeError("Failed to compute undistortion maps")
#             out = cv2.remap(out, self._undist_map1, self._undist_map2, interpolation=cv2.INTER_LINEAR)
#
#         # Step 2: Homography
#         if self.H is not None:
#             h, w = out.shape[:2]
#             if self.output_size is not None:
#                 W, Hh = self.output_size
#                 dsize = (W, Hh)
#             else:
#                 dsize = (w, h)
#             out = cv2.warpPerspective(out, self.H, dsize=dsize)
#
#         return out
#
#
# def iter_image_files(inp: Path) -> Iterable[Path]:
#     exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
#     if inp.is_file():
#         if inp.suffix.lower() in exts:
#             yield inp
#         return
#     for p in sorted(inp.rglob("*")):
#         if p.suffix.lower() in exts:
#             yield p
#
#
# def _cli() -> None:
#     ap = argparse.ArgumentParser(description="Apply undistortion and/or homography mapping")
#     ap.add_argument("--calib", required=True, help="Path to calibration JSON (mtx/dist/H)")
#     ap.add_argument("--in", dest="inp", required=True, help="Input image file OR folder")
#     ap.add_argument("--out", required=True, help="Output folder")
#     ap.add_argument("--suffix", default="_mapped", help="Suffix for output filenames")
#     args = ap.parse_args()
#
#     mapper = ImageMapper.from_json(args.calib)
#
#     inp = Path(args.inp)
#     out_dir = Path(args.out)
#     out_dir.mkdir(parents=True, exist_ok=True)
#
#     for img_path in iter_image_files(inp):
#         img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
#         if img is None:
#             continue
#         mapped = mapper.apply(img)
#         out_path = out_dir / f"{img_path.stem}{args.suffix}{img_path.suffix}"
#         cv2.imwrite(str(out_path), mapped)
#
#
# if __name__ == "__main__":
#     _cli()

###############################################################################################################
# Wie du es benutzt (praxisnah)
# 1) Mapping separat ausführen (wie gefordert)
#     python .\src\foosball_skill_sequencing\legacy_blocks\mapping.py --calib calib.json --in ./images --out ./mapped
#
# 2) Pipeline offline (ohne Kamera)
# Du brauchst:
# --legacy-dir = Ordner, in dem deine übergebene CV_statedetection.py liegt (plus cv_functions.py etc.)
# --calib = calib.json
# --offline = Bildordner
# --out = Output-Ordner
# --overrides = JSON mit mindestens stangen_namen_arr und x_lines (falls das nicht schon in der Legacy gesetzt ist)
#     Beispiel für overrides.json:
#         {
#           "stangen_namen_arr": ["rod1", "rod2", "rod3", "rod4", "rod5"],
#           "x_lines": [120, 240, 360, 480, 600],
#           "corr_on": true,
#           "use_corr_on": true,
#           "corr_interpolation_on": true
#         }
#
#     python main.py \
#       --legacy-dir ./legacy_leoni \
#       --calib ./calib.json \
#       --offline ./images \
#       --out ./out \
#       --overrides ./overrides.json
#
# 3) Pipeline live (Basler, pypylon)
#     python main.py \
#       --legacy-dir ./legacy_leoni \
#       --calib ./calib.json \
#       --out ./out \
#       --overrides ./overrides.json
#
#
# Stop: Enter