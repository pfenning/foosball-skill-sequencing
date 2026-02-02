# Protocol when acquiring the expert trajectories

1. create ``H`` before the acquisation-session of the trajectories that will be part of the base-data. If you leave the system unattended and come back later, please redo your camera calibration. 
2. ..


Ablauf der Trajektorienaufnahme:
Pro Session:
1. alle Raumbedingungen in eine config schreiben -> Metadaten
2. Experten-Daten protokollieren
3. Kalibrierung für Kamera durchführen -> liefert mind. ``H``

Pro Run:
IDEE: ein Dok erstellen, welchers immer erweitert wird mit run-id und den leeren Feldern...:
*   run-id:     ausgefüllt
  * run-index: muss selbstständig durchiterieren können!
  * nutzbar: True/False
  * Abbruch: True/False
    * Abbruchgrund: "str"
  * Marker-Zustand: "neu, ok, kritisch"
  * Spieler: "str" (Anonymisiert!! )
    * Level/Niveau: "str" (hier noch überlegen, wie ich das quantisiere)
  * Skill: 
    * Benennung
    * Beschreibung


B. Aufnahmeprotokoll (wissenschaftlich zentral)
* Muss enthalten:
* Vorbedingungen
  * Licht
  * Tisch-Setup
  * Marker-Check
* Kalibrierung
  * Wann?
  * Wie oft?
  * Wann wiederholen?
* Aufnahme
  * Startsignal
  * Dauer
  * Abbruchkriterien
* QC direkt nach Aufnahme
  * Welche Metriken?
  * Akzeptanz / Verwerfen
* Dokumentation
  * Wo werden Abweichungen notiert?

„Alle Daten wurden unter einem standardisierten, reproduzierbaren Aufnahmeprotokoll erhoben.“


## Sofortiger Qualitätscheck
* fps-Statistik
* maximaler Frame-Abstand
* Anzahl verlorener Frames
* Sichtbarkeit Marker/Ball
* Timestamp-Jitter



# TODO
* mindestens 3 runs