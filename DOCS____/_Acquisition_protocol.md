# Protocol when acquiring the expert trajectories

1. create ``H`` before the acquisation-session of the trajectories that will be part of the base-data. If you leave the system unattended and come back later, please redo your camera calibration. 
2. ..


Ablauf der Trajektorienaufnahme:
Einmalig:
1. intrinsische Kamerakalibrierung mit Schachbrettmuster (aus legacy übernommen)
2. Freiheitsgrade Stangen (prismatic joints for transation)
   1. Stangen bis auf Anschlag auf weiße Spielerseite -> Bild
   2. Stangen bis auf Anschlag auf schwarze Spielerseite -> Bild
   3. Freien Hub PRO Stange ausmessen 
3. Freiheitsgrade Ball (free playing space)
    1. viel Bilder: 
        * World: 
          * Durchmesser Ball bestimmen
          * Tischabmessungen minus Radius = freier Spielraum
        * Pixel: Ball in jede Ecke - pro Ecke ein Bild 

Pro Session:
1. alle Raumbedingungen in eine config schreiben -> Metadaten
   * Licht
   * Tisch-Setup
   * Marker-Check ("neu, ok, kritisch")
2. spezifische Experten-Daten protokollieren
3. Kalibrierung:
   1. ``H`` bestimmen
   2. ``x_lines`` bestimmen
   * Anweisung: Wann & Wie oft sollte das wiederholt werden?
4. Start- und Endzeitraum
5. VOR START
   1. Expert-Infos ausfüllen              # TODO: in welcher Form übergeben??


Pro Run:
IDEE: ein Dok erstellen, welchers immer erweitert wird mit run-id und den leeren Feldern...:
* run_specific_metadata.yaml öffnen 
  * Skills
    * Skill benennen
    * Skill evtl weiter beschreiben?
    * Skill-Variationen vorhanden?
  * Gegner                                 -> wie gehe ich damit um?
  * Qualitätskontrolle
  * Notizen


    




## Sofortiger Qualitätscheck
* fps-Statistik (target, achieved_mean, achieved_std (=JITTER?))
* maximaler Frame-Abstand
* Anzahl verlorener Frames
* Sichtbarkeit Marker/Ball  # TODO
* Timestamp-Jitter  #
* Rotation + Translation korrekt erkannt
  * Transl. in mm!


