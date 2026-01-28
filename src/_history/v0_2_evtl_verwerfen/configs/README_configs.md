# Config-Struktur

* camera
  * basler_default.yaml
  * roi_1432x900.yaml
* calibration
  * intrinsics_template.yaml
  * board_definition.yaml
* cv
  * rods_and_markers.yaml
  * graycode.yaml
  * detection_yolo.yaml
* acquisition
  * run_template.yaml
  * storage_policy.yaml
* paths_local.yaml




[//]: # ()
[//]: # (# ALTE VERSION 0.1 &#40;verwerfen wahrscheinlich&#41;)

[//]: # ()
[//]: # (/config/rdm/)

[//]: # (    index.json)

[//]: # (        "Index über alle durchgeführten/genutzten runs")

[//]: # (    meta_global.json)

[//]: # (        "run-UNspezifische Metadaten")

[//]: # (    meta_hardware.json)

[//]: # (        "Metadaten bzgl. Tisch, Kamera, Motoren, usw.")

[//]: # (    meta_software.json)

[//]: # (        "Metadaten bzgl. Programm-Versionen")

[//]: # (    vocabularies.json)

[//]: # (        "wörtliche Beschreibung aller verwendeten Metadaten &#40;Standard-Ontologien&#41;" -> evtl. nach Standards selbst sortieren??)

[//]: # ()
[//]: # (/config/camera_settings.json)

[//]: # (        "globale Variablen zum Code-Ausführen -> zB. Kamera-Kalibrierung")

[//]: # ()
[//]: # (/data/metadata)

[//]: # (    <run_id>.json)

[//]: # (        ==> "geerbter" Mirror &#40;bzw. angepasste&#41; configs)

[//]: # (        "Metadaten spezifisch für diesen run")