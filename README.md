# Foosball Skill Sequencing – Dataset Generation for Robotic Skill Learning



## Protokoll zur Aufzeichnung und Nachbereitung des Datensatzes


### Vorbereitung

1. ``paths_local.yaml`` anpassen.
   1. ``local_dataset_path: local_root``: Wird genutzt von ``run_acquisition.py`` als Zielpfad. Hier wird die Ordnerstruktur angelegt für die Datenaufnahmen und dann währenddessen mit allen Daten gefüllt.
   2. ``transfer: `` Genutzt von `safe_skill_transfer.py` für die parallele Übertragung des Datensatzes vom lokalen Zielpfad hin zu zwei externen Festplatten.  
      1. ``source_root``: Muss identisch sein zur ``local_root``, muss auf Ursprung des gerade entstehenden Datensatzes zeigen.
      2. ``hdd_root_1``: Backup-Festplatte eins, hier externe HDD. Zielpfad für Datensatzursprung
      3. ``hdd_root_2``: Backup-Festplatte zwei, hier externe HDD. Zielpfad für Datensatzursprung

### Kalibrierungen

#### 1) Kamera-Kalibrierung 
```bash
python .\scripts\calibration_runs\run_camera_calibration.py --make-active
```

1. Hierfür erst mit der App "Basler" die Kamera überm Tisch zentriert und begradigt ausrichten
2. Das Skript ausführen, dabei öffnen sich zwei Fenster:
   1. Fenster -- Kamera-Homographie-Bestimmung: Mit der Maus 4 Punkte auf dem sich öffnenden Fenster der Reihe nach ankilcken (dafür das Zentrierkreuz). Die Punkte müssen entlang symmetrischer Referenzpunkte anhand des physischen Tisches ausgewählt werden. Folgende Reihenfolge ist einzuhalten: oben-links, oben-rechts, unten-rechts, unten-links.
   2. Fenster -- Stangenposition: Insgesamt muss für die 5 Stangen, welche mit Markern versehen sind, die vertikale Achse entlang ihres Stangenmittelpunktes markiert werden. Dafür sollte die Symmetrieachse der 5 Stangen visuell abgeschätzt und angegklicht werden.

Gespeichert werden die Produkte unter: ``artifacts/calibrations/calib_<timestamp>_camera``

 

#### 2) Ball-Kalibrierung
````bash
python .\scripts\calibration_runs\run_ball_calibration.py --make-active
````
Es öffnet sich ein Fenster. Ählich wie bei der Kamera-Kalibrierung müssen hier insg. 4 Punkte ausgewählt werden. Da die physischen Referenzmarker in ``configs/calibration/calib_ball_config.yaml``hinterlegt sind, sind die zu wählenden Punkte festgelegt! Diese entsprechen den inneren Ecken des "Strafraumes" (quasi direkt unter der 3er-Stange). Siehe ``documentation/...`` als Referenz. # TODO

Gespeichert werden die Produkte unter: ``artifacts/calibrations/calib_<timestamp>_ball``



#### 3) Stangen-Kalibrierung
````bash
python .\scripts\calibration_runs\run_rod_calibration.py --make-active
````
Nach Ausführung des Skriptes stoppt der Prozess für die Ausrichtung der Stangen, sodass nach-und-nach 2 Bilder aufgenommen werden können. Folgende Platzierung müssen die Stangen hierfür aufweisen:
1. Alle menschlich bedienbaren Stangen in den Anschlag der menschlichen Seite bringen. Aus Kamerasicht entspricht das dem OBEREN Anschlag (Menschenseite). Pro Stange einen Würfel mit einer Spielfigur einklemmen. HILFESTELLUNG: Alle Stange sollten in EINE Rotationsrichtung ausgerichtet werden. Drücke ``ENTER`` zur Aufnahme des ersten Bildes.
2. Alle menschlich bedienbaren Stangen in den Anschlag der Motorseite bringen. Aus Kamerasicht entspricht das dem UNTEREN Anschlag (Autonome Seite). Pro Stange einen Würfel mit einer Spielfigur einklemmen, jetzt allerdings IN DIE ANDERE ROTATIONSRICHTUNG.  Drücke ``ENTER`` zur Aufnahme des zweiten Bildes.
WICHTIG: Die Würfel müssen pro Stange mal auf der einen, mal auf der Anderen seite eingeklemmt werden. Grund ist, dass eine zirkuläre Mittelpunktsberechnung die wahre vertikale Stellung der Figuren so berechnen kann. Dafür benötigt es allerdings beide Seiten. 

Gespeichert werden die Produkte unter: ``artifacts/calibrations/calib_<timestamp>_rods``




#### 4) Skalierungsfaktoren berechnen
````bash
python .\scripts\calibration_runs\run_world_scaling.py --make-active
````
Dieses Skript berechnet die Umrechnungsfaktoren für die Transformation von Pixel- in Welt-Koordinaten. Es nutzt die dafür vorher durchgeführten Kalibrierungen. Diese Faktoren werden dann von den Bilderkennungs-Skripten später von dort aus ausgelesen. 







### Durchführung der Aufnahme

#### START der Ausführung
````bash
python .\scripts\acquisition_run\run_acquisition.py --record --duration-s --new-skill --new-session 
````
Hier wird die gesamte Ordnerstruktur aufgestellt, die mit den Aufnahmen nach und nach befüllt wird. ``--new-skill`` fordert zudem eine Beschreibung des zu demonstrierenden Skills, die über das Terminal eingetragen werden muss und im Skill-Logging hinterlegt wird. 

...und danach in einem parallelen Terminal direkt daran angeschlossen:
````bash
python .\scripts\acquisition_run\safe_skill_transfer.py --paths .\configs\paths_local.yaml 
````
Dadurch wird der Datensatz bereits während der Aufzeichnung auf zwei externen Festplatten übertragen und gesichert. Dadurch dass der lokale Zielpfad auf eine SSD mit begrenzter Speicherkapazität zeigt, wird der Datensatz somit direkt übertragen und die lokale Festplatte erreicht nicht den max. zur Verfügung stehenden Speicherplatz.

Das Terminal muss während der gesamten Aufzeichnung parallel laufen und sollte erst nach Beenden der Aufzeichnung abgebrochen werden. Unbedingt darauf achten, dass keine aktiven Übertragungsprozesse mehr laufen!


#### WEITERFÜHRUNG der Aufnahme
Ab jetzt NICHT MEHR ``--new-session`` verwenden! 
Und auch ``--new-skill`` nur mitgeben, wenn ein neuer Skill demonstriert wird. Somit wird mit:
````bash
python .\scripts\acquisition_run\run_acquisition.py --record --duration-s
````
...ein weiterer Run zu dem zuletzt erstellten Skill hinzugefügt.







## External dependency: Robust_NDPs_IsaacSim

Parts of the processing pipeline depend on functionality from the external repository `Robust_NDPs_IsaacSim`.

The repository is **not included** in this repository and must be added manually under

```text
src/external/Robust_NDPs_IsaacSim/
```

The code developed for this thesis uses the branch

```text
Thesis-Pfenning
```

of the `Robust_NDPs_IsaacSim` repository.

The resulting directory structure must therefore be:

```text
src/
├── external/
│   └── Robust_NDPs_IsaacSim/
│       └── ...
│
└── foosball_skill_sequencing/
    └── ...
```

Clone the external repository into `src/external/` and switch to the required branch:

```bash
mkdir -p src/external
cd src/external

git clone <ROBUST_NDPS_REPOSITORY_URL> Robust_NDPs_IsaacSim
cd Robust_NDPs_IsaacSim

git switch Thesis-Pfenning
```

The `src/external/` directory is intentionally excluded from this repository via `.gitignore`.

The external repository is currently required, among other things, for functionality used in trajectory filtering and DMP-based trajectory representation. Consequently, the complete post-processing pipeline cannot be executed without this dependency.







## Hier gehts weiter...

Dieses Repository enthält die Software zur **Aufnahme, Kalibrierung, Qualitätskontrolle und nachgelagerten Verarbeitung menschlicher Expertendemonstrationen an einem teilautonomen Tischkicker**. Ziel ist die Erzeugung eines reproduzierbaren, provenance-fähigen Datensatzes für Robotic Skill Learning, insbesondere für die Ableitung und Untersuchung von Bewegungsrepräsentationen wie Dynamic Movement Primitives.

Der zentrale Grundsatz des Projekts lautet:

> **Rohdaten werden unverändert erhalten. Jede weitere Verarbeitung erzeugt eine neue, separat dokumentierte Datenebene.**

Dadurch können Kalibrierungen, Detektionsverfahren, Filterparameter oder Repräsentationen später geändert und erneut ausgeführt werden, ohne Demonstrationen neu aufnehmen zu müssen.

---

## 1. Projektüberblick

Die Pipeline bildet den vollständigen Datenlebenszyklus einer Demonstration ab:

```text
Kalibrierung
    ↓
RAW / Demonstration
    ↓
TRAJECTORY
    ↓
FILTERED
    ↓
SEGMENTED
    ↓
REPRESENTATION
```

### Zentrale Messgrößen

Für jeden Frame werden bzw. können rekonstruiert werden:

- Ballposition im Bild- und Weltkoordinatensystem,
- Translation der menschlich geführten Stangen,
- Rotation der menschlich geführten Stangen,
- Kamera-Zeitbasis und Frame-Zuordnung.

Die vier für die Skill-Aufnahme ausgewerteten Stangen werden im Datensatz als

- `bar_3_b` – Angriff,
- `bar_5_b` – Mittelfeld,
- `bar_2_b` – Abwehr,
- `bar_1_b` – Torwart

geführt.

---

## 2. Hardware- und Aufnahmeannahmen

Die produktive Datenaufnahme wurde für folgenden Aufbau entwickelt und getestet:

| Parameter | Sollwert / Annahme |
|---|---|
| Kamera | Basler acA1440-220uc |
| Sensor | Global Shutter |
| PixelFormat | `BayerRG8` |
| ROI | `1432 × 900 px` |
| Offset | `OffsetX=24`, `OffsetY=96` |
| Bildrate | `250 fps` |
| Belichtungszeit | `3500 µs` |
| Rohdatentyp | `uint8` |
| Chunk-Format | NumPy `.npy` |
| typische Chunk-Größe | `500` Frames |
| Kamera-Grab-Strategie | verlustarme sequenzielle Aufnahme / OneByOne |

**Wichtig:** `BayerRG8` ist das kanonische RAW-Eingabeformat. Bildverarbeitungsfunktionen müssen die erforderliche Graustufen- oder Farbkonvertierung intern durchführen. Die RAW-Chunks selbst werden nicht vorab demosaiced oder entzerrt.

Bei 250 fps beträgt die ideale Frameperiode etwa `4 ms`. Für die weitere Verarbeitung ist jedoch die tatsächlich geloggte Kamera-Zeitbasis (`delta_cam_ns`) maßgeblich und nicht ein hart kodiertes `1/250 s`.

---

## 3. Repository-Struktur

Die produktiven Komponenten liegen unter `src/foosball_skill_sequencing/`. Veraltete Implementierungen und externe Abhängigkeiten sind davon getrennt zu betrachten.

```text
repository/
├── artifacts/
│   └── registry/
│       └── active_calibration_pointer.json
│
├── configs/
│   ├── acquisition/
│   │   ├── active.yaml
│   │   ├── stream.yaml
│   │   └── basler_camera.yaml
│   ├── calibration/
│   ├── computer_vision/
│   └── paths_local.yaml
│
├── scripts/
│   ├── acquisition_run/
│   │   └── run_acquisition.py
│   ├── calibration_runs/
│   ├── batch_processes/
│   └── posthoc_processing/
│
├── src/
│   ├── external/
│   │   ├── legacy_leoni_schwerdtfeger/
│   │   └── Robust_NDPs_IsaacSim/
│   └── foosball_skill_sequencing/
│       ├── v2_dataset_acquisition/
│       ├── v2_in_session_qc/
│       ├── v2_meta_templates/
│       ├── calibration/
│       ├── posthoc_processing/
│       └── common/
│
└── README.md
```

### Produktiv vs. Legacy

Für neue Entwicklungen ist die V2-Struktur maßgeblich. Verzeichnisse wie `_history/`, ältere `acquisition/`-Varianten oder Legacy-Bridges dienen der Rückverfolgbarkeit bzw. der Nutzung bestehender Algorithmen, sind aber **keine bevorzugten Einstiegspunkte für neue Funktionalität**.

Die Stangen-Zustandserkennung basiert weiterhin auf der bestehenden/übernommenen Bildverarbeitungslogik. Insbesondere `algorithms_transl_rot.py` soll nicht unnötig verändert werden; neue Infrastruktur soll um diese Algorithmen herum gebaut werden.

---

## 4. Datensatzstruktur

Die kanonische Datenstruktur ist session-basiert.

```text
<data-root>/
├── project_identification.yaml
├── documentation/
│   ├── README.md
│   ├── dictionary.yaml
│   ├── schema.json
│   ├── skill_catalog.json
│   └── config_setup_hardware/
│
├── demonstration/
│   └── session-XX_YYYY-MM-DD/
│       ├── .run_counter.json
│       ├── in_session_logging/
│       │   ├── skill_001_logging_file.json
│       │   └── skill_001_rod_start_positions.csv
│       ├── invalid_skills/
│       │   └── skill_XXX/
│       │       └── <run-id>/
│       └── skill_XXX/
│           └── <run-id>/
│               ├── raw_chunks/
│               │   ├── chunk_0000.npy
│               │   ├── chunk_0001.npy
│               │   └── ...
│               ├── <run-id>_frames.csv
│               └── <run-id>_raw.meta.json
│
└── derived/
    └── session-XX_YYYY-MM-DD/
        ├── trajectory/
        │   └── skill_XXX/
        │       └── <run-id>/
        │           ├── <run-id>_trajectory.csv
        │           ├── <run-id>_trajectory.meta.json
        │           └── artifacts/
        │               ├── state_detection/
        │               └── in_session_qc/
        ├── filtered/
        │   └── skill_XXX/<run-id>/
        ├── segmented/
        │   └── skill_XXX/<run-id>/
        └── representation/
            └── skill_XXX/<run-id>/
```

### Namensschema

Aktuelles Schema:

```text
session-01_2026-08-24
skill_001
se-01_run_15-00-26
```

Ein Run-Name ist innerhalb einer Session eindeutig. Ungültige Runs behalten ihre erzeugte Run-ID; IDs werden **nicht wiederverwendet**.

### Gültige und ungültige Runs

- gültige Runs: `demonstration/<session>/<skill>/<run>/`
- ungültige Runs: `demonstration/<session>/invalid_skills/<skill>/<run>/`
- fachliche Bewertung: `in_session_logging/<skill>_logging_file.json`

Ungültige Aufnahmen werden nicht einfach gelöscht. Sie bleiben für Provenienz, Fehleranalyse und Qualitätsdokumentation nachvollziehbar.

---

## 5. Konfiguration

### Aufnahme

Die Aufnahmekonfiguration wird über

```text
configs/acquisition/active.yaml
```

aufgelöst. Diese Datei referenziert die aktiven Stream- und Kamerakonfigurationen, typischerweise:

```text
configs/acquisition/stream.yaml
configs/acquisition/basler_camera.yaml
```

CLI-Parameter wie `--fps`, `--duration-s`, `--basler-serial` oder `--chunk-size` sind optionale Overrides. Ohne Override gelten die YAML-Werte.

### Lokale Datenpfade

Maschinenspezifische Speicherorte werden über

```text
configs/paths_local.yaml
```

konfiguriert. Diese Datei muss vor der ersten Aufnahme auf dem jeweiligen Rechner geprüft werden.

**Keine absoluten lokalen Pfade in produktiven Python-Dateien hardcoden.**

### Kalibrierungen

Für Kalibrierungen werden zwei unterschiedliche Referenzmechanismen verwendet:

```text
active_calibration_pointer.json
calibration_timeline.json
```

Der **Active Pointer** beschreibt den aktuell vorgesehenen Kalibrierungsstand und ist insbesondere vor einer neuen Aufnahme bzw. für erhebungsnahe Verarbeitung zu prüfen. Er referenziert getrennte IDs für Kamera-/Bildkalibrierung, Stangenkalibrierung, Ballkalibrierung und World Scaling.

Die **Posthoc-Verarbeitung historischer Runs** darf dagegen nicht pauschal den heute aktiven Pointer verwenden. Der aktuelle V2-Workflow löst den für einen Run gültigen Kalibrierungsstand über `calibration_timeline.json` auf. Damit bleibt erhalten, welche Kalibrierung zum jeweiligen Aufnahmezeitpunkt gültig war.

Kalibrierungs-IDs dürfen bei der Nachbereitung nicht stillschweigend ersetzt werden. Jede abgeleitete Datei muss auf die tatsächlich verwendeten Kalibrierungen zurückführbar bleiben.

---

## 6. Datenaufnahme – Quick Start

Weiterführende technische Dokumentation:

- [`HOWTO_Datenaufnahme_und_Nachbereitung.md`](DOCS____/HOWTO_Datenaufnahme_und_Nachbereitung.md) – operative End-to-End-Anleitung
- [`ARCHITECTURE.md`](DOCS____/ARCHITECTURE.md) – Datenfluss, Modulgrenzen und Provenienz

### Neue Session starten

```bash
python scripts/acquisition_run/run_acquisition.py --record --new-session
```

Optional können Aufnahmeparameter überschrieben werden:

```bash
python scripts/acquisition_run/run_acquisition.py \
    --record \
    --new-session \
    --duration-s 5 \
    --fps 250 \
    --chunk-size 500
```

### Weiteren Run im aktiven Skill aufnehmen

```bash
python scripts/acquisition_run/run_acquisition.py --record
```

### Neuen Skill in der aktuellen Session starten

```bash
python scripts/acquisition_run/run_acquisition.py --record --new-skill
```

### Explizite Session verwenden

```bash
python scripts/acquisition_run/run_acquisition.py \
    --record \
    --session session-02_2026-08-25
```

`--session` und `--new-session` dürfen nicht gleichzeitig verwendet werden.

---

## 7. Ablauf eines Aufnahme-Runs

Der V2-Aufnahmeprozess folgt konzeptionell diesem Ablauf:

1. Session auswählen oder erzeugen.
2. Skill auswählen oder erzeugen.
3. Run-ID erzeugen.
4. aktive Aufnahmekonfiguration auflösen.
5. Kamera öffnen und angeforderte/applizierte Konfiguration protokollieren.
6. Frames aufnehmen.
7. RAW zunächst sicher speichern.
8. gespeicherte Chunks auf Integrität prüfen.
9. ggf. In-Session-QC durchführen.
10. Run manuell als gültig/ungültig bewerten.
11. Run an endgültigen Speicherort verschieben.
12. RAW-Metadaten schreiben.
13. QC-Artefakte abhängig von der Validität behandeln.
14. Skill-Logging aktualisieren.
15. Session-Counter aktualisieren.

Die Validitätsentscheidung erfolgt **nach** der Aufnahme. Rohdaten werden vor der fachlichen Bewertung bereits sicher persistiert, damit ein Fehler in der QC keinen Verlust der Aufnahme verursacht.

---

## 8. In-Session-Qualitätskontrolle

Die In-Session-QC dient ausschließlich der schnellen Entscheidung, ob eine Aufnahme wiederholt werden muss. Sie ersetzt nicht die finale Nachbereitung.

Geprüft werden insbesondere:

- technische Lesbarkeit der RAW-Chunks,
- Framezahl und Zeitstabilität,
- Marker-/Stangenerkennung,
- Plausibilität der rekonstruierten Stangenbewegung,
- bei vorgesehenen QC-Runs visuelle Diagnoseplots bzw. Beispielbilder.

Die QC wird nicht zwingend bei jedem Run ausgeführt. Der QC-Status wird daher pro Run im Skill-Logging dokumentiert.

**Wichtig:** Das Feld `qc_done` bzw. die entsprechende QC-Zusammenfassung im Logging ist die Quelle dafür, ob tatsächlich eine QC durchgeführt wurde. Das Vorhandensein einzelner Dateien darf nicht als Ersatz für diesen Status interpretiert werden.

---

## 9. Nachbereitungspipeline

### 9.1 TRAJECTORY

Aus den gültigen RAW-Daten werden die beobachtbaren Zustandsgrößen rekonstruiert. Dazu gehören:

- Frame-/Zeitinformationen aus `<run-id>_frames.csv`,
- Stangen-Translation und -Rotation,
- Ballposition,
- Skalierung von Pixel- in physikalische Koordinaten.

Ziel:

```text
derived/<session>/trajectory/<skill>/<run>/<run-id>_trajectory.csv
```

Die zugehörige Metadatei dokumentiert Provenienz, Kalibrierungen, Softwarestand, Detektionsparameter und Qualitätsmerkmale.

Persistente CV-Zwischenprodukte gehören ausschließlich in den `artifacts/`-Ordner dieser Ebene.

### 9.2 FILTERED

Die Trajektorien werden gefiltert, geglättet und zeitliche Ableitungen werden gebildet.

Verwendete Grundlogik im bisherigen Pipeline-Stand:

- Kalman-Filter für Zustandsgrößen,
- Savitzky-Golay-Glättung,
- Ableitungsbildung unter Verwendung der geloggten `delta_cam_ns`-Zeitbasis.

Die Filterung darf die TRAJECTORY-Datei nicht überschreiben.

Ziel:

```text
derived/<session>/filtered/<skill>/<run>/<run-id>_filtered.csv
```

### 9.3 SEGMENTED / TRIMMED

Aus dem vollständigen Run wird der skillrelevante Bewegungsabschnitt ausgeschnitten. Start- und Endframe müssen dokumentiert und reproduzierbar sein.

Im aktuellen Layout-Code heißt diese Ebene `segmented`; in der fachlichen Beschreibung der Thesis wird sie als `TRIMMED` bezeichnet.

### 9.4 REPRESENTATION / DMP

Aus den segmentierten Trajektorien werden Bewegungsrepräsentationen erzeugt. Im bisherigen Projekt ist dies insbesondere das Fitting von DMPs.

Die Repräsentation ist kein Ersatz für die zugrunde liegende Trajektorie; sie verweist auf das segmentierte Eingabedatenobjekt und dokumentiert ihre Parameter separat.

---

## 10. Posthoc-Pipeline ausführen

Der aktuelle zentrale V2-Runner ist:

```text
scripts/posthoc_processing/v2_run_posthoc_pipeline.py
```

Er verarbeitet die Derived-Stufen in der kanonischen Reihenfolge

```text
trajectory → filtered → segmented → representation
```

für die im Dataset vorhandenen gültigen Runs. Standardmäßig beginnt die Verarbeitung bei `trajectory`. Mit `--start-at` kann bei einer bereits vorhandenen Zwischenstufe fortgesetzt werden; `--cut-after` beendet die Pipeline gezielt nach einer Stufe.

Beispiele:

```bash
# vollständige Pipeline
python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>"

# nur die ersten beiden Stufen (TRAJECTORY + FILTERED)
python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --cut-after filtered

# FILTERED neu erzeugen, vorhandene TRAJECTORY vorausgesetzt
python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --start-at filtered --cut-after filtered

# ab SEGMENTED weiterarbeiten
python scripts/_posthoc_processing/run_posthoc_pipeline.py "<DATA_ROOT>" --start-at segmented
```

**Wichtig:** Für `trajectory` werden die zum Aufnahmezeitpunkt gültigen Kalibrierungen über `calibration_timeline.json` aufgelöst. Ein heute aktiver Calibration Pointer darf nicht rückwirkend auf ältere Runs angewendet werden.

---

## 11. Zeitbasis

Für alle zeitabhängigen Berechnungen gilt:

```text
Kamera-Timestamp → delta_cam_ns → dt [s]
```

Nicht einfach `dt = 1 / fps` voraussetzen, wenn reale Timestamps verfügbar sind.

Für 250-fps-Aufnahmen liegt `delta_cam_ns` typischerweise ungefähr bei `4.0e6 ns`, d. h. etwa `0.004 s`.

Numerische Ableitungen, Filter und spätere Simulationsschnittstellen sollen diese gemessene Zeitbasis verwenden.

---

## 12. Bildverarbeitung

### Stangen

Die Stangenerkennung basiert auf optischen Markern und der bestehenden Translation-/Rotationslogik. Die Legacy-Algorithmen wurden aus der Vorarbeit von Leoni Schwerdtfeger übernommen und im aktuellen Projekt in eine neue Daten- und Metadateninfrastruktur eingebettet.

Die eigentlichen Algorithmen zur Translation und Rotation sollen möglichst isoliert bleiben; Pfadauflösung, Dateischreiben, Metadaten und Batch-Verarbeitung gehören in die übergeordneten Module.

### Ball

Die Ballposition wird separat mit YOLO bestimmt. Die Ball-Detection bleibt eine eigene Detektionskomponente und soll nicht in die Legacy-Stangenalgorithmen eingebaut werden.

Aktuell relevante Konfiguration:

```text
configs/computer_vision/yolo_cfg.yaml
```

Das für die Datensatzverarbeitung verwendete Modell muss in der jeweiligen Metadatei referenziert werden.

---

## 13. Kalibrierungsabhängigkeiten

Die Reihenfolge ist relevant:

```text
1. Kamera-/Bildkalibrierung
2. Ballkalibrierung
3. Stangenkalibrierung
4. World-/Koordinatenskalierung
```

Eine Änderung an Kamera, Objektiv, Fokus, Kamerapose, ROI oder relevanter Mechanik kann nachgelagerte Kalibrierungen ungültig machen.

Vor jeder neuen Datenerhebung ist deshalb der aktuelle Calibration Pointer zu prüfen. Für die spätere Offline-Verarbeitung bereits aufgezeichneter Runs ist hingegen die historische Zuordnung aus `calibration_timeline.json` maßgeblich.

---

## 14. Metadaten und Provenienz

Jede Datenebene besitzt eine eigene `.meta.json`-Datei. Diese soll mindestens nachvollziehbar machen:

- welchem Dataset, welcher Session, welchem Skill und welchem Run das Objekt zugeordnet ist,
- welche Eingabedatei(en) verwendet wurden,
- welche Softwareversion bzw. welcher Git-Commit verwendet wurde,
- welche Parameter verwendet wurden,
- welche Kalibrierungen aktiv waren,
- wann die Verarbeitung durchgeführt wurde,
- welche Qualitätsinformationen verfügbar sind.

RAW-Metadaten enthalten zusätzlich die angeforderte und tatsächlich angewendete Kamerakonfiguration.

---

## 15. Forschungsdatenmanagement

Die Datenarchitektur ist bewusst auf Nachvollziehbarkeit und Nachnutzung ausgelegt:

- RAW-Daten bleiben unverändert.
- Verarbeitungsebenen werden getrennt gespeichert.
- offene Formate werden bevorzugt (`CSV`, `JSON`, `YAML`, `NPY`).
- Kalibrierungen werden versioniert und über IDs referenziert.
- Softwarestände werden über Git dokumentiert.
- Validitätsentscheidungen bleiben im Session-/Skill-Logging erhalten.
- menschliche Demonstratoren sollen nur über anonymisierte IDs referenziert werden.

---

## 16. Typische Fehlerquellen

### Kamera liefert nicht zuverlässig 250 fps

Prüfen:

- wird direkt auf eine schnelle lokale SSD geschrieben?
- stimmen ROI und PixelFormat?
- ist `BayerRG8` tatsächlich angewendet?
- ist die Belichtungszeit kleiner als die Frameperiode?
- steigen Host-/Kamerapuffer an?
- zeigen `delta_cam_ns` oder Frameindizes Lücken?

### Falsche Farben / falsches Bayer-Pattern

RAW ist `BayerRG8`. Für Graustufen-Pipelines nicht blind eine RGB-Konvertierung verwenden. Die im jeweiligen Detektionspfad vorgesehene Konvertierung muss verwendet werden.

### Stangenwinkel springen

Prüfen:

- korrekte aktive Stangenkalibrierung,
- korrekte Startpositionen/Referenzierung,
- Marker mechanisch fest,
- keine verdrehte oder verrutschte Markerhülse,
- Unwrapping nicht vor der Kalibrierung verfälscht.

### Ballkoordinaten sind systematisch verschoben

Prüfen:

- Ballkalibrierung,
- Kamera-Pose bzw. Homographie,
- richtige Höhe der verwendeten Referenzpunkte,
- keine Verwechslung zwischen Rod-Scaling und Ball-Scaling.

### Nachbearbeitung schreibt an falsche Stelle

Alle neuen Derived-Schritte müssen die gemeinsame Hierarchie verwenden:

```text
derived/<session>/<processing>/<skill>/<run>/
```

Neue Spezialpfade pro Verarbeitungsschritt sollen vermieden werden.

---

## 17. Entwicklungskonventionen

- Python 3.10 ist die Referenzumgebung der Thesis-Pipeline.
- produktive Pfade nicht hardcoden; über `configs/paths_local.yaml` bzw. Layout-Funktionen auflösen.
- keine abgeleitete Datei im RAW-Verzeichnis erzeugen.
- keine leeren CSV-Dateien durch reine Directory-Erstellung erzeugen.
- Dateien werden von dem Verarbeitungsschritt angelegt, der ihren Inhalt tatsächlich erzeugt.
- für jede neue Derived-Stufe `build_processing_level_paths(...)` bzw. die zentrale Layout-Abstraktion verwenden.
- Legacy-Algorithmen möglichst nicht mit Datenmanagementlogik vermischen.
- Git-Commit in Metadaten festhalten.
- Fehler nicht durch stilles Überschreiben vorhandener Runs beheben.

---

## 18. Bekannte Übergabepunkte / noch zu prüfen

Vor finaler Übergabe des Repositories sollten folgende Punkte einmal gegen den letzten produktiven Commit geprüft werden:

1. Session-Abschlusslogik `--close-session` prüfen/ergänzen, damit der letzte Skill einer Session explizit als transferbereit markiert werden kann.
2. sicherstellen, dass keine veralteten `raw/`-/`metadata/`-Layouts mehr von produktiven V2-Funktionen erzeugt werden.
3. `requirements.txt` oder `pyproject.toml` mit reproduzierbarer Umgebung ergänzen; im vorhandenen Übergabe-Export fehlt eine zentrale Dependency-Datei.
4. `_history/` und tote auskommentierte Codeblöcke vor Übergabe entweder entfernen oder deutlich als nicht produktiv kennzeichnen.
5. `active_calibration_pointer.json`, `calibration_timeline.json` und die Pfade in `configs/paths_local.yaml` auf dem Übergaberechner validieren.
6. den vollständigen Posthoc-Lauf `trajectory → filtered → segmented → representation` einmal mit dem finalen Commit als Regressionstest ausführen.

---

## 19. Weiterführende Dokumentation

Für die operative Nutzung siehe:

- [`HOWTO_Datenaufnahme_und_Nachbereitung.md`](DOCS____/HOWTO_Datenaufnahme_und_Nachbereitung.md)
- Datensatzdokumentation unter `documentation/`
- Skill-Katalog unter `documentation/skill_catalog.json`
- Kalibrierungsregistry (`active_calibration_pointer.json` und `calibration_timeline.json`) unter `artifacts/registry/`

Die wissenschaftliche Motivation, Systembeschreibung und Herleitung der Datenpipeline sind in der zugehörigen Masterarbeit „Erstellung eines Datensets für Robotic Skill Learning“ dokumentiert.















# Foosball-Skill-Sequencing


Einstieg in den Code:

1. ``configs/paths_local.yaml`` :
   1. ``dataset_root`` anpassen 
   2. ``network_root`` anpassen... TODO: muss ich das wirklich? wofür? 





===========================================================

Ausführungscode zugehörig zu dem Datensatz "foosball-skill-sequencing". 
Beinhaltet:
1. Kalibrierung des Aufnahmesystems
2. Aufnahmeprotokoll der Daten
3. Verarbeitung der Daten





## How-To Kamera-Setup

* welche Kamera? Welches Objektiv?
* welche Einstellungen gewählt?


## Anforderung an Ausführung
* braucht unbedingt eine SSD als direkt Speicherort, damit die 250 fps garantiert werden können!!



## How-To Kalibrierungen (calibration_runs)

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



## How-To Aufnahmesession (acquisiton_run)

* Voraussetzung:
  * paths_local an eigenes Projekt anpassen

1. paths aufsetzen (an // oder \\ denken..ersetzen!!)
2. unbedingt mit ```--record --new-skill --new-session``` anfangen!!!
3. für die runs danach KEIN ``--new-session`` mehr benutzen




## How-To Aufbereitung der aufgenommenen Daten (posthoc-processing)

* erster Aufbereitungsschritt ALLER aufgenommenen Skills -- Detektion der Rot+Transl+Ball
* manuelles Aussortieren der invaliden skills
  * Skill vollständig abgebildet in Video?
  * individuelles Skill-Ziel erreicht?
* manuelles Trimmen der valid skills

* Important note: es werden ROHdaten aufgenommen. Um die fps zu erreichen, werden die frames NICHT kalibriert beim Aufzeichnen, bzw abspeichern!


## How-To Verarbeitung der Daten für finalen Datensatz


## How-To Anwendung in Simulation


## How-To Anwendung an realem Tisch






















Aufgabe beschreiben, was genau ist die Rolle vom Repo/dem Code in der Aufgabe?
# Ordnerstruktur
# Ausführungsanweisungen (wie man neue Session startet)
     * Pfade erstetzen zB


## NICHT MEHR AKTUELL:

PROJECT_ROOT/
├─ pyproject.toml
├─ README.md
├─ LICENSE
├─ CITATION.cff
├─ .gitignore
│
├─ configs/
│  ├─ camera/
│  │  ├─ basler_default.yaml
│  │  └─ roi_1432x900.yaml
│  ├─ calibration/
│  │  ├─ intrinsics_template.yaml
│  │  └─ board_definition.yaml
│  ├─ cv/
│  │  ├─ rods_and_markers.yaml
│  │  ├─ graycode.yaml
│  │  └─ detection_yolo.yaml
│  ├─ acquisition/
│  │  ├─ run_template.yaml
│  │  └─ storage_policy.yaml
│  └─ paths_local.example.yaml
│
├─ data/
│  ├─ raw/                                      # unverändert, nur append-only
│  │    └─ <project>/<date>/<run_id>/
│  │        ├─ raw_frames/
│  │        │  ├─ frame_000001.png              # optional; oder chunked video/container
│  │        │  └─ ...
│  │        ├─ raw_stream/
│  │        │  ├─ camera_packets.bin             # optional (wenn du device-level sichern willst)
│  │        │  └─ ...
│  │        ├─ manifests/
│  │        │  ├─ checksums.sha256
│  │        │  └─ file_inventory.csv
│  │        └─ metadata/
│  │           ├─ run_metadata.json
│  │           ├─ config_snapshot.yaml          # exakt verwendete Config (frozen)
│  │            └─ environment.json             # python, pip freeze, git hash, hostname, os
│  ├─ interim/                                  # temporär / Zwischenergebnisse (optional)
│  ├─ processed/                                # bereinigte/kalibrierte Signale
│  └─ derived/                                  # Features, Trajektorien, Dataset-Splits, etc.
│       └─ <project>/<date>/<run_id>/
│           ├─ tables/
│           │  ├─ frames.parquet                # frame-level metadata (ts, exposure, dropped?)
│           │  ├─ rods.parquet                  # pro frame x rod: angle, translation, qc metrics
│           │  ├─ ball.parquet                  # ball detections
│           │  └─ events.parquet                # segmentation, actions, labels (später)
│           └─ metadata/
│              └─ schema_version.json
│
├─ artifacts/
│  ├─ calibrations/                             # H, map1/map2, mtx/dist, ROI, Checks
│  │    ├─ intrinsics_mtx.npy
│  │    ├─ dist.npy
│  │    ├─ homography_H.npy
│  │    ├─ undistort_map1.npy
│  │    ├─ undistort_map2.npy
│  │    └─ combined_map.npy
│  ├─ models/                                   # z.B. YOLO weights (oder nur pointer)
│  ├─ figures/                                  # Plots aus Runs
│  ├─ reports/                                  # automatisch generierte Run-Reports
│  └─ logs/                                     # Laufzeit-Logs, Profiling, Debug
│       ├─ pipeline.jsonl
│       └─ profiling.pstats
│  ├─ qc/
│       ├─ calibration_report.md
│       ├─ cv_qc_summary.json
│       ├─ pipeline.jsonl
│       └─ figures/
│  └─ previews/
│       ├─ annotated_video.mp4        # optional
│       ├─ pipeline.jsonl
│       └─ sample_frames/
│
├─ scripts/
│  ├─ run_camera_stream.py
│  ├─ run_calibration.py
│  ├─ run_cv_live.py
│  ├─ run_cv_offline.py
│  ├─ run_acquisition.py
│  └─ export_fdm_package.py
│
├─ docs/
│  ├─ data_management_plan.md
│  ├─ metadata_schema.md
│  └─ interface_specs.md
│
├─ notebooks/                    # optional, nie „Source of Truth“
│
└─ src/
   └─ foosball_skill_sequencing/
        ├─ __init__.py
        ├─ common/
        │  ├─ config_models.py           # Pydantic/Dataclasses für Config-Schemas
        │  ├─ io.py                      # einheitliche Reader/Writer (img, csv, parquet)
        │  ├─ timebase.py                # timestamps, sync, monotonic vs. device time
        │  ├─ logging.py                 # strukturierte Logs (jsonl)
        │  ├─ typing.py                  # gemeinsame Types (Frame, Observation, etc.)
        │  └─ provenance.py              # Run-ID, git hash, env capture
        ├─ camera/
        │  ├─ __init__.py
        │  ├─ basler_device.py           # Device-Adapter (pypylon)
        │  ├─ frame_grabber.py           # Loop + Backpressure + Drop-Policy
        │  ├─ triggers.py                # software/hardware trigger abstraction
        │  └─ simulation.py              # Mock-Kamera (für Tests/offline dev)
        ├─ calibration/
        │  ├─ __init__.py
        │  ├─ intrinsics.py              # mtx/dist Schätzung + QC
        │  ├─ homography.py              # H schätzen (z.B. 4 Punkte) + QC
        │  ├─ rectification.py           # map1/map2 + combined maps
        │  ├─ roi_and_axes.py            # x_lines / line_width / coordinate frames
        │  └─ artifacts.py               # Save/Load der Kalibrierartefakte
        ├─ computer_vision/
        │  ├─ __init__.py
        │  ├─ preprocessing.py           # gamma/scale/undistort/warp (pipeline)
        │  ├─ rods/
        │  │  ├─ translation.py          # cross-corr (ref_marker) / alternative methods
        │  │  ├─ rotation_graycode.py    # graycode + phase (DFT)
        │  │  └─ model.py                # RodObservation Schema + validity checks
        │  ├─ ball/
        │  │  ├─ yolo_detector.py        # optional; kapselt weights, classes, thresholds
        │  │  └─ model.py                # BallObservation
        │  ├─ cv_engine.py               # „run_cv“ als zustandsloser Service
        │  └─ qc.py                      # CV-Qualitätsmetriken (SNR, corr-peak, etc.)
        ├─ acquisition/
        │  ├─ __init__.py
        │  ├─ pipeline.py                # Orchestrierung: camera -> preprocess -> cv -> store
        │  ├─ dataset_writer.py          # raw_data + derived tables + manifests
        │  ├─ buffering.py               # Ringbuffer, chunking, batching
        │  ├─ schemas.py                 # Tabellenschemata (frames, rods, ball, events)
        │  └─ run_controller.py          # Start/Stop, keyboard, duration, fps targets
        ├─ data_management/
        │  ├─ __init__.py
        │  ├─ fdm_layout.py              # Pfadkonventionen, Run-Verzeichnisstruktur
        │  ├─ metadata.py                # metadata.json/yaml writer + validation
        │  ├─ rocrate.py                 # optional: RO-Crate Export (FDM best practice)
        │  └─ checksums.py               # sha256 manifests
        └─ tests/
           ├─ test_cv_offline.py
           ├─ test_calibration_io.py
           └─ test_dataset_writer.py
