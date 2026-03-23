"""
foosball_skill_sequencing.acquisition.postrun_computer_vision

Post-Acquisition Quality Control (QC), ausgeführt **nach** dem Speichern der RAW-Chunks.

Fokus:
- Translation: Korrelationspeak des Translationsmarkers entlang der Stangenmittel-Linie
- Rotation: Graycode-Dekodierung + Phase der Hauptfrequenz (DFT) aus Marker-Ausschnitt

Entry-Point:
    from foosball_skill_sequencing.acquisition.postrun_computer_vision import run_posthoc_qc, LiveQcConfig
"""
#
# from .types import LiveQcConfig, LiveQcResult
# from .run_cv import run_posthoc_qc
#
# __all__ = ["LiveQcConfig", "LiveQcResult", "run_posthoc_qc"]
