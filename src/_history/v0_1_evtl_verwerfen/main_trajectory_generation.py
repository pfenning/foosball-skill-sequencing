from foosball_skill_sequencing.v0_1_evtl_verwerfen._scripts.json_handler import load_cfg_json
from foosball_skill_sequencing.v0_1_evtl_verwerfen.legacy_blocks.state_estimation import run_cv

from dotenv import load_dotenv
load_dotenv()

"""
1. config laden
    > configs/calib.json (für mapping)
    > optional configs/overrides.json (x_lines, stangen_namen_arr, flags)
2. quelle
    > wenn offline: for img, timestamp in read_img(path): ...
    > wenn live: BackGroundLoopSample() nutzt intern run_cv() pro Frame
3. Speichern/Plots
    > wenn save_img: save_images(img_list), ...)
    > wenn plot_on: plot_angle(...)
    > wenn save_messergebnisse: speichere_stangen_messwerte(...)
"""


def main():

    cfg = load_cfg_json("configs/run_config.json")

    # Bsp. offline:
    for img, timestamp in frames:
        run_cv(img, timestamp, cfg)


    # main_calibration.py
    if use_cam_on:
        # Liveaufnahmen
        # cProfile.run("BackGroundLoopSample()") # um Laufzeiten der funktionen zu messen
        BackGroundLoopSample() # ruft grabbing-loop auf
        cam.StopGrabbing()
    else:
        # bilder aus ordner laden
        read_img(r"C:\Users\schwerdtfeger\Desktop\Expertentrajektorien\img\img_20251215_164146") # TODO ordner in dem bilder gespeichert sind

    # bilder und messergebnisse speichern
    if save_img:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_sub_dir = os.path.join(save_dir, f"img_{timestamp}")
        os.makedirs(save_sub_dir, exist_ok=True)
        for i, img_i in enumerate(img_list):
            filename = os.path.join(save_sub_dir, f"frame_{i:04d}.png")
            cv2.imwrite(filename, img_i)
    if save_img_messpunkte:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_sub_dir = os.path.join(save_dir_messpunkte, f"img_messpunkte_{timestamp}")
        os.makedirs(save_sub_dir, exist_ok=True)
        for k, img_k in enumerate(img_messpunkte_list):
            filename = os.path.join(save_sub_dir, f"frame_{k:04d}.png")
            cv2.imwrite(filename, img_k)

    cam.Close()

    # Ergebnisse plotten
    if plot_on:
        for idx_stange, name_stange in enumerate(stangen_namen_arr):
            plot_angle(name_stange)
        plt.show()

    if save_messergebnisse and plot_on:
        speichere_stangen_messwerte("Keeper_W", messwerte_stangen, messwerte_namen_arr) # TODO für die angegebene stangen werden daten in csv datei gespeichert
    # "Keeper_B":1,
    #             "Defense_B":2,
    #             "Offense_W":3,
    #             "Mid_B":5,
    #             "Mid_W":5,
    #             "Offense_B":3,
    #             "Defense_W":2,
    #             "Keeper_W":1
    if debug_on:
        print("Zeit zwischen zwei Bildern in schleife gemessen [s]:") # zeit zwischen zwei durchläufen in grabbing loop gemessen
        print(t_diff_list)
        diffs = [img_timestamp_list[i + 1] - img_timestamp_list[i] for i in range(len(img_timestamp_list) - 1)]
        print("zeit zwischen startzeitpunkten exposure time [ns]")  # zeit zwischen begin exporsuretime zwischen zwei aufeinanderfolgendenen bildern (von kamera)
        print(diffs)
        print("Sleep Time [s]") # zeit die gewartet wurde
        print(sleep_time_list)












# """Main orchestrator: Block 1-4 wired together
#
# Goal
# ----
# - Keep the legacy handover as-is, but expose a clean structure for your thesis.
# - Only 4 extracted modules + this main.
#
# Execution modes
# ---------------
# 1) Offline: read images from folder
#    python main.py --legacy-dir <path_to_legacy> --calib <calib.json> --offline <img_folder> --out <out_dir>
# 2) Live (Basler pypylon):
#    python main.py --legacy-dir <path_to_legacy> --calib <calib.json> --out <out_dir>
#    Stop with Enter.
#
# Notes
# -----
# - The state estimation reuses legacy CV_statedetection.CV_stange(...) via adapter.
# - mapping.py is separately executable; here we only call ImageMapper.apply().
# """
#
# from __future__ import annotations
#
# import argparse
# import json
# import time
# from pathlib import Path
# from typing import Dict, Any
# import cv2
#
#
# import legacy_blocks.setup as setup
# from legacy_blocks import state_estimation
# import numpy as np
# from external.Robust_NDPs_IsaacSim.utilities.system_interfaces.state_estimation.object_detector import ObjectDetector
# detector = ObjectDetector(None, setup.object_detection, "cuda:0")
#
#
# # from legacy_blocks.mapping import ImageMapper
# # from legacy_blocks.acquisition import iter_frames_offline, PylonCameraSource
# # from legacy_blocks.state_estimation import LegacyStateEstimator
# # from legacy_blocks.output_logging import MeasurementStore
#
#
#
#
# #
# # if __name__ == "__main__":
# #     _cli()
#
#
# #
# #
# # def _load_overrides(path: str | None) -> Dict[str, Any]:
# #     if not path:
# #         return {}
# #     p = Path(path)
# #     with p.open("r", encoding="utf-8") as f:
# #         return json.load(f)
# #
# #
# # def run(
# #     legacy_dir: str | Path,
# #     calib_json: str | Path,
# #     out_dir: str | Path,
# #     offline_folder: str | None = None,
# #     overrides_json: str | None = None,
# #     max_frames: int | None = None,
# # ) -> None:
# #     out_dir = Path(out_dir)
# #     out_dir.mkdir(parents=True, exist_ok=True)
# #
# #     # Block 1
# #     mapper = ImageMapper.from_json(calib_json)
# #
# #     # Block 3 (legacy adapter)
# #     estimator = LegacyStateEstimator(legacy_dir=legacy_dir)
# #     estimator.load()
# #     overrides = _load_overrides(overrides_json)
# #     if overrides:
# #         estimator.configure(overrides)
# #
# #     # Block 4
# #     store = MeasurementStore()
# #
# #     # Block 2
# #     if offline_folder:
# #         frame_iter = iter_frames_offline(offline_folder)
# #     else:
# #         frame_iter = PylonCameraSource().iter_frames()
# #
# #     frame_count = 0
# #     t0 = time.perf_counter()
# #
# #     for frame in frame_iter:
# #         mapped = mapper.apply(frame.img)
# #         measurements = estimator.estimate_frame(mapped, frame.timestamp)
# #         store.add_frame(measurements)
# #
# #         frame_count += 1
# #         if max_frames is not None and frame_count >= max_frames:
# #             break
# #
# #     dt = time.perf_counter() - t0
# #
# #     csv_dir = out_dir / "csv"
# #     written = store.save_csv_per_rod(csv_dir)
# #
# #     meta = {
# #         "frames": frame_count,
# #         "duration_s": dt,
# #         "fps_effective": (frame_count / dt) if dt > 0 else None,
# #         "csv_files": {k: str(v) for k, v in written.items()},
# #     }
# #     with (out_dir / "run_summary.json").open("w", encoding="utf-8") as f:
# #         json.dump(meta, f, indent=2)
# #
# #
# # def _cli() -> None:
# #     ap = argparse.ArgumentParser(description="Run extracted 4-block pipeline using legacy state estimation")
# #     ap.add_argument("--legacy-dir", required=True, help="Folder that contains CV_statedetection.py (+ deps)")
# #     ap.add_argument("--calib", required=True, help="Calibration JSON for mapping (mtx/dist/H)")
# #     ap.add_argument("--out", required=True, help="Output directory")
# #     ap.add_argument("--offline", default=None, help="Offline folder with images (if omitted: live pypylon)")
# #     ap.add_argument(
# #         "--overrides",
# #         default=None,
# #         help="Optional JSON with legacy global overrides, e.g. {\"stangen_namen_arr\": [...], \"x_lines\": [...]}",
# #     )
# #     ap.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (debug)")
# #     args = ap.parse_args()
# #
# #     run(
# #         legacy_dir=args.legacy_dir,
# #         calib_json=args.calib,
# #         out_dir=args.out,
# #         offline_folder=args.offline,
# #         overrides_json=args.overrides,
# #         max_frames=args.max_frames,
# #     )
#
# '''
# ich möchte pro run:
# - eine run_id generieren
# - einen Ordner mit der run_id erstellen
# - subordner:
#     - images/
#     - measurements_raw/
#     - measurements_csv/
#     - metadata.json
#     - logs/, plots/, artifacts/ (Model-Outputs, etc)
# '''
#     # from __future__ import annotations
#     #
#     # import json
#     # import os
#     # import secrets
#     # from dataclasses import dataclass, asdict
#     # from datetime import datetime, timezone
#     # from pathlib import Path
#     # from typing import Any, Dict, Optional
#     #
#     # @dataclass(frozen=True)
#     # class RunPaths:
#     #     run_dir: Path
#     #     images_dir: Path
#     #     meas_raw_dir: Path
#     #     meas_csv_dir: Path
#     #     metadata_path: Path
#     #     logs_dir: Path
#     #
#     # def generate_run_id(prefix: str = "", tz_utc: bool = False) -> str:
#     #     tz = timezone.utc if tz_utc else None
#     #     ts = datetime.now(tz=tz).strftime("%Y-%m-%d_%H-%M-%S")
#     #     rnd = secrets.token_hex(4)  # 8 hex chars
#     #     if prefix:
#     #         return f"{prefix}{ts}__{rnd}"
#     #     return f"{ts}__{rnd}"
#     #
#     # def init_run(
#     #     data_root: Path = Path("data"),
#     #     runs_subdir: str = "runs",
#     #     run_id: Optional[str] = None,
#     #     metadata: Optional[Dict[str, Any]] = None,
#     # ) -> RunPaths:
#     #     """
#     #     Creates a new run directory under data/runs/<run_id>/ with standard subfolders
#     #     and writes metadata.json.
#     #
#     #     data_root is expected to be a symlink to external storage, but can also be a normal folder.
#     #     """
#     #     data_root = data_root.resolve() if data_root.exists() else data_root  # keep relative if not existing
#     #     if run_id is None:
#     #         run_id = generate_run_id()
#     #
#     #     base = Path("data") / runs_subdir  # keep it relative to repo for transparency
#     #     run_dir = (base / run_id)
#     #
#     #     # Safety: ensure we are not accidentally writing outside repo's logical data anchor
#     #     # (Symlink target will be external, but path begins with "data/...")
#     #     if run_dir.parts[0] != "data":
#     #         raise RuntimeError("Run directory must be under the logical 'data/' anchor.")
#     #
#     #     # Create directory tree
#     #     images_dir = run_dir / "images"
#     #     meas_raw_dir = run_dir / "measurements_raw"
#     #     meas_csv_dir = run_dir / "measurements_csv"
#     #     logs_dir = run_dir / "logs"
#     #     metadata_path = run_dir / "metadata.json"
#     #
#     #     for p in [images_dir, meas_raw_dir, meas_csv_dir, logs_dir]:
#     #         p.mkdir(parents=True, exist_ok=False)  # fail if collision
#     #
#     #     # Minimal metadata (extend as needed)
#     #     meta: Dict[str, Any] = {
#     #         "run_id": run_id,
#     #         "created_at": datetime.now(timezone.utc).isoformat(),
#     #         "host": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "unknown"),
#     #         "paths": {
#     #             "run_dir": str(run_dir),
#     #             "images_dir": str(images_dir),
#     #             "measurements_raw_dir": str(meas_raw_dir),
#     #             "measurements_csv_dir": str(meas_csv_dir),
#     #             "logs_dir": str(logs_dir),
#     #         },
#     #     }
#     #     if metadata:
#     #         # user-supplied metadata wins on conflicts
#     #         meta.update(metadata)
#     #
#     #     metadata_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
#     #     return RunPaths(
#     #         run_dir=run_dir,
#     #         images_dir=images_dir,
#     #         meas_raw_dir=meas_raw_dir,
#     #         meas_csv_dir=meas_csv_dir,
#     #         metadata_path=metadata_path,
#     #         logs_dir=logs_dir,
#     #     )
#     #
#     # # Example usage:
#     # # paths = init_run(metadata={"experiment": {"fps": 250, "exposure_us": 3500}})
#     # # print(paths.run_dir)
#
#
