import os
import sys
import glob
import json
from datetime import datetime

from foosball_skill_sequencing.modeling.DMPs.fit_dmp_single import fit_single_dmp


def run_all_dmps(input_root: str, output_root: str):
    """Run DMP fitting on all skill folders under input_root."""

    bar_map = {
        "skill_004": "bar_3_b",
        "skill_007": "bar_3_b",
        "skill_0024": "bar_3_b",
        "skill_024": "bar_3_b",
        "skill_025": "bar_3_b",
        "skill_027": "bar_3_b",
        "skill_009": "bar_5_b",
    }

    input_root = os.path.abspath(input_root)
    output_root = os.path.abspath(output_root)
    os.makedirs(output_root, exist_ok=True)

    summary = {}

    for skill_dir in sorted(glob.glob(os.path.join(input_root, "skill_*"))):
        skill_name = os.path.basename(skill_dir)
        if not os.path.isdir(skill_dir):
            continue

        bar_prefix = bar_map.get(skill_name, "bar_1_b")

        csv_files = sorted(glob.glob(os.path.join(skill_dir, "*.csv")))
        if not csv_files:
            print(f"[WARN] No CSVs found in {skill_dir}")
            continue

        print(f"[INFO] Using {bar_prefix} for {skill_name}")
        skill_summary = []

        for csv_path in csv_files:
            csv_name = os.path.splitext(os.path.basename(csv_path))[0]
            run_dir = os.path.join(output_root, skill_name, f"{csv_name}_run")
            os.makedirs(run_dir, exist_ok=True)

            try:
                meta, rollout_path = fit_single_dmp(csv_path, run_dir, bar_prefix)
                skill_summary.append(meta)
            except Exception as e:
                print(f"[ERROR] Failed {csv_path}: {e}")

        summary[skill_name] = skill_summary

    master_meta = {
        "timestamp": datetime.now().isoformat(),
        "input_root": input_root,
        "output_root": output_root,
        "n_skills": len(summary),
        "software": "Robust_NDPs_IsaacSim",
    }

    with open(os.path.join(output_root, "summary.json"), "w") as f:
        json.dump({"meta": master_meta, "details": summary}, f, indent=2)

    print("\nAll DMP fits completed.")
    print(f"Summary written to: {os.path.join(output_root, 'summary.json')}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python run_dmp_fit.py <input_root_folder> <output_root_folder>")
        sys.exit(1)

    input_folder = sys.argv[1]
    output_folder = sys.argv[2]
    run_all_dmps(input_folder, output_folder)
