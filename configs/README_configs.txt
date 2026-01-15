/config/rdm/
    index.json
        "Index über alle durchgeführten/genutzten runs"
    meta_global.json
        "run-UNspezifische Metadaten"
    meta_hardware.json
        "Metadaten bzgl. Tisch, Kamera, Motoren, usw."
    meta_software.json
        "Metadaten bzgl. Programm-Versionen"
    vocabularies.json
        "wörtliche Beschreibung aller verwendeten Metadaten (Standard-Ontologien)" -> evtl. nach Standards selbst sortieren??

/config/camera_settings.json
        "globale Variablen zum Code-Ausführen -> zB. Kamera-Kalibrierung"

/data/metadata
    <run_id>.json
        ==> "geerbter" Mirror (bzw. angepasste) configs
        "Metadaten spezifisch für diesen run"