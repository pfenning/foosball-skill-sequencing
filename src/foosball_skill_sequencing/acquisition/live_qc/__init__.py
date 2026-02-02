"""
foosball_skill_sequencing.acquisition.live_qc

Post-Acquisition Quality Control (QC), ausgeführt **nach** dem Speichern der RAW-Chunks.

Fokus:
- Translation: Korrelationspeak des Translationsmarkers entlang der Stangenmittel-Linie
- Rotation: Graycode-Dekodierung + Phase der Hauptfrequenz (DFT) aus Marker-Ausschnitt

Entry-Point:
    from foosball_skill_sequencing.acquisition.live_qc import run_posthoc_qc, LiveQcConfig
"""

from .types import LiveQcConfig, LiveQcResult
from .qc import run_posthoc_qc

__all__ = ["LiveQcConfig", "LiveQcResult", "run_posthoc_qc"]
