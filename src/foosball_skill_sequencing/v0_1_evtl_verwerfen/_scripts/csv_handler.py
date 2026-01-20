from pathlib import Path
import json
import csv
from datetime import datetime

### TEST TEST TEST
from json_handler import cfg

#### minimaler CSV-Test

data_root = Path(cfg["local_repo_image"]["data_root"])
runs_subdir = cfg["local_repo_image"].get("runs_subdir", "runs")
runs_dir = data_root / runs_subdir

# Sicherheit: data_root muss existieren
assert data_root.exists(), f"data_root does not exist: {data_root}"

# runs-Ordner anlegen (falls noch nicht da)
runs_dir.mkdir(exist_ok=True)

# --- PSEUDO-RUN ---
run_id = f"_test_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
run_dir = runs_dir / run_id
run_dir.mkdir(exist_ok=False)

# CSV schreiben
csv_path = run_dir / "test.csv"
with csv_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["message"])
    writer.writerow(["hallo"])

# Verifikation
print("CSV path:", csv_path)
print("CSV exists:", csv_path.exists())
print("CSV content:")
print(csv_path.read_text(encoding="utf-8"))