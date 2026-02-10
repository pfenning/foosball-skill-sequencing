# Acquisition

* braucht unbedingt eine SSD als direkt Speicherort, damit die 250 fps garantiert werden können!!
* falls notwendig: danach commiten ins Netzwerk



# Calibration

Was der Code macht:
1. undistorted Bild berechnen (``base_und``)
2. Aufforderung, die Points auszuwählen
   3. nutzt ``base_und``
   4. berechnet ``H``
3. saving images as overlay of points onto undistorted image
4. 


Reihenfolge für pick-points:
1. Top-Left = (0,0)
2. (w-1,0) = Top-Right
3. (0,h-1) = Bottom-Left 
4. (w-1,h-1) = Bottom-Right