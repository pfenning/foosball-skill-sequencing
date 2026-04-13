# extract_isaac_paths.py
from omni.isaac.kit import SimulationApp
import sys
import os

print("Starting headless SimulationApp to load extensions...")
# Starting the app triggers Carbonite to load all extension paths into sys.path
simulation_app = SimulationApp({"headless": True})

# Filter out standard python paths, keep only the Isaac Sim specific ones
isaac_dir = "C:\\IsaacSim"
isaac_paths = [p for p in sys.path if isaac_dir.lower() in p.lower()]

# Define where you want the .pth file to go (pointing to your venv)
# Update 'your_project_name' to match your actual directory
venv_site_packages = os.path.abspath(".venv/Lib/site-packages")
pth_file_path = os.path.join(venv_site_packages, "isaac_sim_auto.pth")

print(f"\nFound {len(isaac_paths)} Isaac Sim paths.")
print(f"Writing to: {pth_file_path}")

with open(pth_file_path, "w") as f:
    for p in isaac_paths:
        f.write(p + "\n")

simulation_app.close()
print("Done! You can now restart PyCharm.")