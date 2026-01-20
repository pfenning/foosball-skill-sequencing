import json
import os
import pandas as pd
from datetime import datetime

"""
    Zu jeder aufgenommenen .npy- / .csv-Trajektorie auf ein .json-File speichern
    .json:
        H-Matrix,
        Kamera-configs (Belichtungszeit: ExposureTime.Value))
        Modell-Versionen,
        Umgebungsparameter
"""
"""
    Logged bei jedem Programmlauf:
        Git-Commit-ID,
        aktuelle Konfiguration
"""


class RDMManager:
    def __init__(self, base_path="data/"):
        self.base_path = base_path
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(os.path.join(base_path, "raw"), exist_ok=True)
        os.makedirs(os.path.join(base_path, "metadata"), exist_ok=True)

    def save_trial(self, data_dict, metadata):
        """Speichert CSV und zugehörige JSON-Metadaten."""
        timestamp = datetime.now().strftime("%H%M%S_%f")
        filename = f"trial_{self.session_id}_{timestamp}"

        # Daten speichern
        df = pd.DataFrame(data_dict)
        df.to_csv(os.path.join(self.base_path, "raw", f"{filename}.csv"), index=False)

        # Metadaten speichern (Sidecar File)
        metadata.update({
            "timestamp": timestamp,
            "session_id": self.session_id,
            "file_link": f"{filename}.csv"
        })
        with open(os.path.join(self.base_path, "metadata", f"{filename}.json"), "w") as f:
            json.dump(metadata, f, indent=4)

        print(f"Daten gesichert: {filename}")