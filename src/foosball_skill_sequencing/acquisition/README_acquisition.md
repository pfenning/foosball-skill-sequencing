# Acquisition

## ToDo für mich!!
### BIS 03.02.
* überlegen, wie ich die Metadaten versionierbar korrekt übergebe, bzw. eintrage?!
  * in configs stehen die nicht verönderbaren Werte drin
  * das heißt ich muss im Hintergrund ``yaml`` oä. erstellen und mit ``args`` die Parameter übergeben. Das kann aber eskalieren, also irgendwie ein extra-Protokoll schreiben?? Ein pydantic Modell liegt zu grunde und man füllt das nur aus. 

* Metadaten sammeln!! #### ACHTUNG: DIESE SIND GRUNDLAGE 6 FIX PRO RUN!! #### 
  * ``metadata_schema.yaml``
  * ``basler_config.py``
  * ``camera_config.py``
  * ``# TODO`` hier noch den Rest erstellen UND EINBINDEN (siehe config-Struktur)

* config-Struktur überarbeiten: => SIEHE MEINE EXCEL-TABELLE!!! ### VARIABEL ###
  * Acquisition-config wird grade in run_acquisition.py frisch geschrieben. diese liste muss logischerweise an die runs selber angepasst werden!! Aktuell fps, duration, stop_on_enter, run_id
  * Raumbedingung-config
  * Skill-config
    * skill-benennung als Argument (str) in ``run_acquisition.py``
  * AUFPASSEN: in ``raw_chunk_writer::dump_raw_chunks_and_metadata`` werden die configs gedumped!! 

* Kalibrierung: ``H`` erstellen -> was sonst noch?? 
  * run_calibration erstellen: args = Methoden, die benutzt werden, um die Kamera zu kalibrieren! 
  * darauf aufbauend pointer für Dateien erstellen, der den neuesten Kalibrierungsstand 
  * da entstehen dann ja artifacts! 
  * H wird aber in Metadaten pro run abgelegt, nicht pro frame dokumentiert
  
* was muss pro **frame** dokumentiert werden?
  * wird auch in Funktion übergeben!! header muss also angepasst werden oder in header hinzugefügt werden
    * ``raw_chunk_writer::dump_raw_chunks_and_metadata()`` (Inhalt pro frame)
    * ``commit::commit_run_with_png_conversion()`` (subfolder-namen)
  * ACHTUNG: MUSS 2x ANGEPASST WERDEN!! 
    * ``csv.DictWriter``
    * ``w.writerow``
    

* amn liebsten eine einheitliche Struktur pro run, die in dok immer ergänzt wird und wo ich dann nur noch Notizen hinzufügen muss.
* nicht MAX-duration pro run, sonder evtl auch min-duration??
* wo wird buf_frames erstellt? ist ein np.ndarray
* an welcher Stelle genau wird ``raw_chunk_writer`` ausgeführt??
* Regel festlegen: wann yaml und wann json
* warum pngs mit cv2 schreiben? was sind alternativen? WARUM UNBEDINGT pngs??
* warum werden return 0 benutzt?
* Ist kommentation zu Funktionen so richtig?
* woher kommt in ``commit::commit_run_with_png_conversion()`` der Wert für die png_compression?
* Hat Basler-cam eine fixe ode dynamische Seriennummer?
* sind die timestamps in gesamter Schleife alle so richtig gesetzt??
* kann man die aufgebaute queue/buffer der Kamera irgendwo auslesen? Daran könnte man auch sehen, ob der maxBuffer (=10) überschritten wird!!

### BIS 11.02.
* /types.py: chunk_size tunen 
* Metadaten-Standard Zuordnung erstellen

* in ``run_acquisiton`` die subfolder pro run benennen innerhalb von array
  * diesen array auch an ``commit::commit_run_with_png_conversion()`` übergeben
  * ``commit::commit_run_with_png_conversion()`` daraufhin anpassen

* in ``commit::commit_run_with_png_conversion()`` einen test einfügen
  * aus metadata die anzahl der generierten frames mit den ``total_frames`` abgleichen
    * ``if total_frames != cfg.frams:`` schon vorbereitet
  * dafür muss metadata vorher ausgelesen werden (also öffnen und nach Wort suchen)

### noch anpassen
* alle /configs/acquisition/ Dateien aktualisieren!!    
  * in code anpassen: ````
* ``x_lines`` wird erst bei der Auswertung mit Leonis CV-Methoden gebraucht. Ist also nicht relevant für die Aufnahme selbst




## raw_chunk_writer.py
### class ChunkWriteConfig:
usage:
* ``frame_grapper.py`` beim Ausführen von ``dump_raw_chunks_and_metadata()``
* ``dump_raw_chunks_and_metadata()`` beim Definieren der Übergabe-Parameter


### def rump_raw_chunks_and_metadata() -> None
usage: ``frame_grabber,py``


## commit.py
### def commit_run_with_png_conversion() -> Path
* Begründung für atomarer Transfer: Damit kein Ordner-Friedhof entsteht?!
* Zum Verständnis: am Anfang wird nur der Pfad für dst_final gegeben, nicht der Ordner selbst!! .mkdir passiert niemals! Dh. durch das Umbenennen des dst_tmp in dst_final entsteht der Ordner erst und besitzt eine directory!


## basler_config.py
* müssen hier nicht eher die configs gelesen werden oder setzt das die Einträge der configs für das Objekt? Also nur das erlaubt und sonst nichts?
* fps:
  * Optional[float] = 250.0 ???
  * fps-safety-check einbauen!! darf max nicht überschreiten


## basler_device.py
* Zum Verständnis:
  * camera = lokale Variable innerhalb der Methode open()
    * verschwindet also am Ende der Methode
  * _cam = Attribut des Objekts (self), das den geöffneten Kamera-Handle dauerhaft speichert.
    * speichert Kamer im Objektzustand
    * lebt so lange wie das BaslerDevice-Objekt
    * wird von anderen Methoden benutzt
    * ==> HARDWARE-HANDLE

## Unspecified
* ``*,`` forces keyword-arguments


# Wochenplan W2
* Mittwoch–Freitag (Woche 1 nach Meeting)
  * Ziel: „Bulletproof“-Status
* Pflicht
  * WELCHE SKILLS MÜSSEN AUFGENOMMEN WERDEN??
    * Mind-Map oder Ableitungsdiagramm erstellen!!
  * Sofortiger Qualitätscheck (automatisch!)
    * fps-Verteilung (Mean, Std, Max Gap)
    * Timestamp-Monotonie
    * H-Gültigkeit (Reprojektion Error oder Plausibilitätscheck)
  * CV-Quickcheck
    * Marker sichtbar?
    * Ball sichtbar?
    * Grobe Plausibilität (keine Sprünge > physikalisch möglich)
* Optional
  * 360°-Logik (nur wenn isoliert & stabil)

* Wochenende (leicht)
  * Aufnahmeprotokoll sprachlich finalisieren
  * Screenshots / Skizzen sammeln (für Thesis!)

* Montag–Dienstag (Woche 2)
  * Ziel: Generalprobe
    * Probetrajektorien aufnehmen
    * Daten einmal vollständig durch Pipeline laufen lassen
    * Check: Kannst du aus diesen Daten später ALLES erklären?
  
* Mittwoch: Expertentrajektorien
  * Keine Entwicklung mehr. Nur Durchführung nach Protokoll.