* erstellung von robustem Kamera-Subsystem!
* CV soll NICHT neu implementiert werden
* Kontext
  * beliebig CV auf Frames anwenden können (egal ob neu oder legacy)
  * Kamera/Frame-Erfassung muss deterministisch, testbar und FDM-kompatibel sein

* types.py
  * einheitliches Datenobjekt ("Frame")
  * kann jede nachfolgende Stufe "konsumieren" (Kalibrierung, CV, Acquisition)
  * muss KEINE "Kamera-spezifischen" Details kennen!!

* frame_grabber.py
  * Loop-Fähigkeit (Background-Thread) 
  * Backpressure (Drop-Policy)
  
* simulation.py
  * liefert Mock-Kamera, damit man ohne Hardware testen kann
  
* camera_test.py
  * Smoke-Test: prüft, ob das System end-to-end Frames liefert