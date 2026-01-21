# Erklärung zu den einzelnen Dateien

## png's
### base_raw
"raw calibration input" -> das unveränderte Kamerabild, genauso wie es aus /camera/ geliefert wird
* keine Entzerrung
* keine Homographie
* keine Linien, Overlays, Zuschnitte
* 1:1 Sensor-/ROI-Zustand

### base_calibrated
einmalig kalibriertes "base_raw.png"
* entzerrt
* perspektivisch transformiert
* gleiche Geometrie wie später alle Live-Frames

* ``base_calibrated = cv2.remap(
    base_raw,
    combined_map,
    None,
    interpolation
)
``

``combined_map`` enthält Undistortion (intrinsics + dist), Homographie (H), gleiche Map wie später im Live-Loop

### preview_overlay
"base_calibrated.png" mit visuellen Overlays (rote vertikale Linien für x_lines)
* keine neuen Daten
* rein visuell
* NICHT ZUM WEITERVERARBEITEN