import argparse
from datetime import datetime
from pathlib import Path
import yaml

# config-setups
from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
from foosball_skill_sequencing.acquisition.basler_camera.basler_config import BaslerConfig

# acquisition
from foosball_skill_sequencing.acquisition.basler_camera.basler_device import BaslerDevice
from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber

# commit
from foosball_skill_sequencing.acquisition.commit import commit_run_with_png_conversion

# offline CV
from foosball_skill_sequencing.acquisition.postrun_computer_vision.types import LiveQcConfig
from foosball_skill_sequencing.acquisition.postrun_computer_vision.run_cv import run_posthoc_qc


# -----------------------
#   Paths helpers
# -----------------------

def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
    data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
    network_root = Path(data["network_data_path"]["raw_data_root"])
    local_root = Path(data["intermediate_local_data_path"]["data_root"])
    return local_root, network_root


def make_local_run_dir(local_root: Path, run_id: str) -> Path:
    # akzeptiert sowohl <...>/raw als root als auch parent-root
    if local_root.name.lower() == "raw":
        return local_root / run_id
    return local_root / "raw" / run_id


def now_run_id() -> str:
    # robustes, dateisystemfreundliches Format
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


# -----------------------
#   Main
# -----------------------

def main() -> int:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")
    mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_ID",
                      help="Commit existing local run to network and convert chunks to PNG (existing logic)")

    ap.add_argument("--paths", default="configs/paths_local.yaml")

    # record options
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=250.0)
    ap.add_argument("--basler-serial", default=None)
    ap.add_argument("--chunk-size", type=int, default=500)

    # commit options
    ap.add_argument("--png-compression", type=int, default=3)

    # offline CV options
    ap.add_argument("--skip-cv", action="store_true", help="Skip offline CV after recording.")
    ap.add_argument("--no-plot", action="store_true", help="(reserved) Disable plots. CV still runs unless --skip-cv.")

    args = ap.parse_args()

    local_root, network_root = load_paths(Path(args.paths))

    # -----------------------
    #   RECORD
    # -----------------------
    if args.record:
        run_id = now_run_id()
        run_dir = make_local_run_dir(local_root, run_id)
        run_dir.mkdir(parents=True, exist_ok=False)

        acq_cfg = AcquisitionConfig(
            fps=float(args.fps),
            duration_s=float(args.duration_s),
            stop_on_enter=True,
            run_id=run_id,
        )

        basler_cfg = BaslerConfig(
            serial_number=args.basler_serial,
            fps=float(args.fps),
            exposure_time_micros=3500.0,
            pixel_format="Mono8",
            width=1432, height=900, offset_x=24, offset_y=96,
            retrieve_timeout_ms=5000,
        )

        dev = BaslerDevice(basler_cfg)
        dev.open()
        print(f"[ACQ] device opened={dev.is_open()}")

        try:
            grabber = FrameGrabber(dev, acq_cfg)
            stats = grabber.run(
                run_dir=run_dir,
                device_cfg_dump=dev.to_dict(),
                chunk_size=int(args.chunk_size),
            )
        finally:
            dev.close()

        print(f"[ACQ] run_id={run_id}")
        print(f"[ACQ] local_dir={run_dir}")
        print(
            f"[ACQ] frames_buffered={stats.frames_buffered} "
            f"max_frames={stats.max_frames} "
            f"shape_hw={stats.shape_hw}"
        )

        # -----------------------
        #   OFFLINE CV (NO LIVE)
        # -----------------------
        # TODO: LiveQcConfig anpassen -> ohne samples, sample_strategy auch nicht mehr nötig? Abgleichen mit run_cv.py
        if not args.skip_cv:
            qc_cfg = LiveQcConfig(
                artifacts_root=Path("artifacts"),
                registry_relpath=Path("registry/active_calibration_pointer.json"),
                # sampling wird in deiner neuen run_cv ohnehin nicht mehr benutzt,
                # aber types.py hat die Felder noch -> harmless.
                sample_n_frames=1,
                sample_strategy="uniform",
                write_json=True,
                write_csv=True,
                out_basename="qc_results",
            )

            print("[CV] starting offline CV pass on ALL frames ...")
            qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
            print("[CV] done.")
            print("[CV] per-rod summary:",
                  [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
            print("[CV] detailed log written to <repo-root>/data/raw/<run_id>/cv_logs.csv")

        else:
            print("[CV] skipped (--skip-cv)")

        return 0

    # -----------------------
    #   COMMIT
    # -----------------------
    if args.commit_raw_chunks:
        run_id = args.commit_raw_chunks
        local_run_dir = make_local_run_dir(local_root, run_id)

        dst = commit_run_with_png_conversion(
            local_run_dir=local_run_dir,
            network_root=network_root,
            png_compression=int(args.png_compression),
        )
        print(f"[COMMIT] run_id={run_id} -> {dst}")
        return 0

    print("[ERROR] invalid mode")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())



#
#
# # scripts/run_acquisition.py
# from __future__ import annotations
# import argparse
# from datetime import datetime
# from pathlib import Path
# import yaml
# import matplotlib.pyplot as plt
# import csv
# import json
# import numpy as np
#
# # config-setups
# from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
# from foosball_skill_sequencing.acquisition.basler_camera.basler_config import BaslerConfig
# # functions for acquisition itself
# from foosball_skill_sequencing.acquisition.basler_camera.basler_device import BaslerDevice
# from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber
# # functions for commiting run onto network
# from foosball_skill_sequencing.acquisition.commit import commit_run_with_png_conversion
#
# from foosball_skill_sequencing.acquisition.postrun_computer_vision.types import LiveQcConfig
# from foosball_skill_sequencing.acquisition.postrun_computer_vision.run_cv import run_posthoc_qc  #LiveQcConfig,
# from foosball_skill_sequencing.acquisition.postrun_computer_vision.io import load_x_lines_json
#
#
#
# def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
#     data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
#     network_root = Path(data["network_data_path"]["raw_data_root"])
#     local_root = Path(data["intermediate_local_data_path"]["data_root"])
#     return local_root, network_root
#
#
# def make_local_run_dir(local_root: Path, run_id: str) -> Path:
#     if local_root.name.lower() == "raw":
#         return local_root / run_id
#     return local_root / "raw" / run_id
#
#
# run_index = 1  # TODO: So funktioniert das nicht!! Indes muss irgendwo abgelegt werden!
#
# def main() -> int:
#
#     global run_index
#
#     ap = argparse.ArgumentParser()
#
#     mode = ap.add_mutually_exclusive_group(required=True)
#     ### RECORD AUF DEFAULT SETZEN?!?!
#     mode.add_argument("--record", action="store_true", help="Record a new run to intermediate SSD")
#     mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_ID",
#                       help="Commit existing local run to network and convert chunks to PNG")
#
#     ap.add_argument("--paths", default="configs/paths_local.yaml")
#     # record options
#     ap.add_argument("--duration-s", type=float, default=10.0)
#     ap.add_argument("--fps", type=float, default=250.0)
#     ap.add_argument("--basler-serial", default=None)
#     ap.add_argument("--chunk-size", type=int, default=500)
#     # commit options
#     # ap.add_argument("--commit-raw-data", action="store_true")
#     ap.add_argument("--png-compression", type=int, default=3)
#
#     ap.add_argument("--no-plot", action="store_true", help="Disable QC plots at the end (default: plotting enabled).")
#
#     # Wie genau hol ich dann aus meta_configs/ den richtigen Typ?
#     # ap.add_argument("expert-id", type=str, help="Expert ID.", default="expert_1")
#
#
#     args = ap.parse_args()
#
#     local_root, network_root = load_paths(Path(args.paths))
#
#
#
#     if args.record:
#
#
#         # ----------------
#         #   TODO: AM TAG, Hier werden Variablen für die Session, die runs gesetzt
#         # ----------------
#         new_session = True
#
#
#
#
#         # ----------------
#         #  Setzen sonst relevanter Variablen
#         # ----------------
#
#         run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#         run_dir = make_local_run_dir(local_root, run_id)
#
#         if new_session:
#             session_id = datetime.now().strftime("%Y-%m-%d_") + args.expert_id
#             run_index = 1  # TODO: Laufvariable: Pro gestartete Run +1, nach Loggen +1!!
#
#
#         acq_cfg = AcquisitionConfig(
#             fps=float(args.fps),
#             duration_s=float(args.duration_s),
#             # png_compression=int(args.png_compression),
#             stop_on_enter=True,
#             run_id=run_id,
#         )
#
#         basler_cfg = BaslerConfig(
#             serial_number=args.basler_serial,
#             fps=float(args.fps),
#             exposure_time_micros=3500.0,
#             pixel_format="Mono8",
#             width=1432, height=900, offset_x=24, offset_y=96,
#             retrieve_timeout_ms=5000,
#         )
#
#         # TODO: Später einkommentieren! Das sollen meine Ergebnis-Metadaten werden!
#         #
#         # ###
#         # # expert-id soll als arg übergeben werden
#         # expert = args.expert_id
#         # # TODO: hier brauch ich Fkt, die mir meinen Expert schon fertig ausstellt (übergibt args.expert_id)
#         #
#         # # werden hier nur Abweichungen zu den default-Angaben übergeben?
#         # # Bzw das sind ja die init-Argumente der Klasse!
#         # # TODO: Hier wird Expert beschrieben, pro Session I guess
#         # expert_cfg = ExpertDescriptionConfig(
#         #     instruction_given = "",
#         #     verbal_consent_given = True,
#         #     session_id = session_id, # TODO: session-id vorher ausfüllen
#         # )
#         #
#         # # VOR JEDEM RUN HÄNDISCH AUSFÜLLEN
#         # # TODO: installed_rods müssen vllt angepasst werden
#         # table_cfg = TableConfig(
#         # )
#         #
#         # # TODO: Hier müssen alle Skill-Angaben beschrieben werden
#         # skill_cfg = SkillDescription(
#         #     skill:
#         #     name: None  # str
#         #     mode:
#         #     single: True  # bool  # False if Double
#         #     skill_id: None  # str (für spätere Zuordnung sinnvoll, für Datensatz-Sammlung und Ableitungen daraus)
#         #     description: None  # str  #
#         #     variations:
#         #     starting_condition_ball: None  # str  # static, dynamic
#         #     opponent_setup: None  # str  # if opponents are installed: How are they aligned?
#         # )
#
#
#
#
#         dev = BaslerDevice(basler_cfg)
#         dev.open()
#         print(f"[DEBUG] device opened? {dev.is_open()}")
#         print(f"[ACQ] starting acquisition...")
#         try:
#             grabber = FrameGrabber(dev, acq_cfg)
#             stats = grabber.run(run_dir=run_dir, device_cfg_dump=dev.to_dict(), chunk_size=args.chunk_size)
#         finally:
#             dev.close()
#
#         print(f"[ACQ] run_id={run_id} local_dir={run_dir}")
#         print(
#             f"[ACQ] frames_buffered={stats.frames_buffered} "
#             f"max_frames={stats.max_frames} "
#             f"shape_hw={stats.shape_hw}"
#         )
#
#         # ------------
#         #   TODO: HIER WERDEN DIE CONFIGS BESCHRIEBEN
#         # ------------
#
#         # TODO
#         # run_cfg = RunSpecificMetadataConfig(
#         #
#         # )
#
#
#         qc_cfg = LiveQcConfig(
#             artifacts_root=Path("artifacts"),
#             registry_relpath=Path("registry/active_calibration_pointer.json"),  # <-- FIX
#             sample_n_frames=25,
#             sample_strategy="uniform",
#         )
#         local_run_dir = make_local_run_dir(local_root, run_id)  # TODO MEINS
#
#         # WICHTIG: run_dir NICHT aus run_id bauen, sondern den echten Pfad verwenden
#         qc_res = run_posthoc_qc(run_dir=local_run_dir, config=qc_cfg)
#         print("[QC] done. summary:",
#               [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
#
#         if not args.no_plot:
#             plot_qc_results_from_csv(local_run_dir, show=True, artifacts_root=Path("artifacts"))
#         else:
#             print("[PLOT] disabled (--no-plot).")
#
#         run_index += 1  # TODO: Position richtig?
#
#         return 0
#
#
#     elif args.commit_raw_chunks:
#         run_id = args.commit_raw_chunks
#         local_run_dir = make_local_run_dir(local_root, run_id)
#         dst = commit_run_with_png_conversion(
#             local_run_dir=local_run_dir,
#             network_root=network_root,
#             # png_compression=int(args.png_compression),
#         )
#         print(f"[COMMIT] run_id={run_id} -> {dst}")
#         return 0
#
#     else:
#         print(f"[ERROR] Choose: --record/--commit_raw_chunks")
#         return 0
#
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())
#
#
#
#
#
#
#
#
#
# # ------------------------
# #   PLOTTING ADDITON
# # ------------------------
# def unwrap_deg(a_deg: np.ndarray) -> np.ndarray:
#     a = np.asarray(a_deg, dtype=np.float32)
#     rad = np.deg2rad(a)
#     rad_u = np.unwrap(rad)
#     return np.rad2deg(rad_u).astype(np.float32)
#
# def wrap_deg_pm180(a_deg: np.ndarray) -> np.ndarray:
#     a = np.asarray(a_deg, dtype=np.float32)
#     return (a + 180.0) % 360.0 - 180.0
#
# def apply_homography(H: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
#     """
#     H: 3x3
#     x,y: arrays gleicher Länge (pixel)
#     returns: Xw, Yw (world, typ. mm)
#     """
#     H = np.asarray(H, dtype=np.float64)
#     pts = np.stack([x, y, np.ones_like(x)], axis=0).astype(np.float64)  # 3xN
#     w = H @ pts  # 3xN
#     Xw = w[0, :] / w[2, :]
#     Yw = w[1, :] / w[2, :]
#     return Xw.astype(np.float32), Yw.astype(np.float32)
#
# def load_active_calib_id(artifacts_root: Path) -> str:
#     p = Path(artifacts_root) / "registry" / "active_calibration_pointer.json"
#     obj = json.loads(p.read_text(encoding="utf-8"))
#     for k in ("active_calib_id", "calib_id"):
#         if k in obj and isinstance(obj[k], str) and obj[k].strip():
#             return obj[k].strip()
#     # fallback: wenn path/pointer drinsteht
#     for k in ("pointer", "path"):
#         if k in obj and isinstance(obj[k], str) and obj[k].strip():
#             val = obj[k].strip().rstrip("/\\")
#             parts = Path(val).parts
#             if "calibrations" in parts:
#                 idx = list(parts).index("calibrations")
#                 if idx + 1 < len(parts):
#                     return parts[idx + 1]
#             return Path(val).name
#     raise ValueError(f"Cannot parse calib id from {p}")
#
# def load_homography_H(artifacts_root: Path, calib_id: str) -> np.ndarray:
#     arrays_dir = Path(artifacts_root) / "calibrations" / calib_id / "arrays"
#     # unterstütze mehrere Namen
#     for name in ("homography_H.npy", "homography_H", "H.npy", "homography.npy"):
#         p = arrays_dir / name
#         if p.exists():
#             return np.load(p, allow_pickle=False)
#     raise FileNotFoundError(f"homography_H not found in {arrays_dir}")
#
#
# _LINESTYLES = ["-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1))]
# _MARKERS = ["o", "s", "^", "D", "v", "P"]
#
# def _style_for_rod(rod: int) -> dict:
#     return {
#         "linestyle": _LINESTYLES[rod % len(_LINESTYLES)],
#         "marker": _MARKERS[rod % len(_MARKERS)],
#         "markersize": 4,
#         "linewidth": 1.5,
#     }
#
# def _label_line_end(ax, x, y, text: str):
#     # Label direkt ans Ende setzen (farbenblind-robust)
#     ax.text(
#         float(x[-1]), float(y[-1]),
#         f" {text}",
#         fontsize=9,
#         va="center",
#         ha="left",
#     )
#
# ROD_LABELS = {
#     0: "W1",
#     1: "B3",
#     2: "B5",
#     3: "B2",
#     4: "B1",
# }
#
# def rod_label(rod: int) -> str:
#     return ROD_LABELS.get(int(rod), f"rod {rod}")
#
# def plot_qc_results_from_csv(
#     run_dir: Path,
#     *,
#     csv_name: str = "qc_results.csv",
#     show: bool = True,
#     artifacts_root: Path = Path("artifacts"),
# ) -> None:
#     run_dir = Path(run_dir)
#     meta_dir = run_dir / "metadata"
#     csv_path = meta_dir / csv_name
#
#     if not csv_path.exists():
#         print(f"[PLOT] QC CSV not found: {csv_path}")
#         return
#
#     # --- CSV lesen
#     with csv_path.open("r", encoding="utf-8", newline="") as f:
#         rows = list(csv.DictReader(f))
#     if not rows:
#         print(f"[PLOT] QC CSV empty: {csv_path}")
#         return
#
#     # --- gruppieren nach rod_index
#     by_rod = {}
#     for r in rows:
#         rod = int(r["rod_index"])
#         frame = int(r["frame_index_global"])
#         y_px = float(r["y_trans_px"])
#         a_deg = float(r["angle_combined_deg"])
#         by_rod.setdefault(rod, {"frame": [], "y_px": [], "a_deg": []})
#         by_rod[rod]["frame"].append(frame)
#         by_rod[rod]["y_px"].append(y_px)
#         by_rod[rod]["a_deg"].append(a_deg)
#
#     # --- x_lines laden (deine bestehende Funktion; falls sie in anderem Modul liegt, entsprechend importieren)
#     # Erwartung: liefert np.ndarray shape (n_rods,)
#     x_lines = load_x_lines_json(Path(artifacts_root), load_active_calib_id(Path(artifacts_root))).astype(np.float32)
#
#     # --- Homography laden und y in mm umrechnen
#     calib_id = load_active_calib_id(Path(artifacts_root))
#     H = load_homography_H(Path(artifacts_root), calib_id)
#
#     # Für jede Rod: world_y_mm aus (x_line, y_trans_px)
#     for rod, d in by_rod.items():
#         x = np.full(len(d["y_px"]), float(x_lines[rod]), dtype=np.float32)
#         y = np.array(d["y_px"], dtype=np.float32)
#         _, Yw = apply_homography(H, x, y)
#         d["y_mm"] = Yw  # mm (unter Annahme Pixel->World)
#
#     # ========== Plot 1: Translation in mm ==========
#     fig1, ax1 = plt.subplots()
#     for rod, d in sorted(by_rod.items()):
#         x = np.array(d["frame"], dtype=np.int32)
#         y = np.array(d["y_mm"], dtype=np.float32)
#         st = _style_for_rod(rod)
#         lbl = rod_label(rod)
#         ax1.plot(x, y, label=lbl, **st)
#         _label_line_end(ax1, x, y, lbl)
#         # lbl = rod_label(rod)
#         # ax.plot(..., label=lbl, **st)
#         # _label_line_end(ax, x, y, lbl)
#     ax1.set_xlabel("frame_index_global")
#     ax1.set_ylabel("translation (world_y) [mm]")
#     ax1.set_title("QC Translation per Rod (mm via homography_H)")
#     ax1.grid(True, which="both", linestyle=":", linewidth=0.7)
#     fig1.tight_layout()
#
#     out1 = meta_dir / "qc_plot_translation_mm.png"
#     fig1.savefig(out1, dpi=150)
#     print(f"[PLOT] saved: {out1}")
#
#     # ========== Plot 2a: Rotation wrapped (original) ==========
#     fig2, ax2 = plt.subplots()
#     for rod, d in sorted(by_rod.items()):
#         x = np.array(d["frame"], dtype=np.int32)
#         a = np.array(d["a_deg"], dtype=np.float32)
#         st = _style_for_rod(rod)
#         lbl = rod_label(rod)
#         ax2.plot(x, a, label=lbl, **st)
#         _label_line_end(ax2, x, a, lbl)
#         # lbl = rod_label(rod)
#         # ax.plot(..., label=lbl, **st)
#         # _label_line_end(ax, x, y, lbl)
#     ax2.set_xlabel("frame_index_global")
#     ax2.set_ylabel("angle_combined_deg [deg] (wrapped)")
#     ax2.set_title("QC Rotation per Rod (wrapped)")
#     ax2.grid(True, which="both", linestyle=":", linewidth=0.7)
#     fig2.tight_layout()
#
#     out2 = meta_dir / "qc_plot_rotation_wrapped.png"
#     fig2.savefig(out2, dpi=150)
#     print(f"[PLOT] saved: {out2}")
#
#     # ========== Plot 2b: Rotation unwrapped ==========
#     fig3, ax3 = plt.subplots()
#     for rod, d in sorted(by_rod.items()):
#         x = np.array(d["frame"], dtype=np.int32)
#         a = np.array(d["a_deg"], dtype=np.float32)
#         a_u = unwrap_deg(a)
#         st = _style_for_rod(rod)
#         lbl = rod_label(rod)
#         ax3.plot(x, a_u, label=lbl, **st)
#         _label_line_end(ax3, x, a_u, lbl)
#         # lbl = rod_label(rod)
#         # ax.plot(..., label=lbl, **st)
#         # _label_line_end(ax, x, y, lbl)
#     ax3.set_xlabel("frame_index_global")
#     ax3.set_ylabel("angle_combined_deg [deg] (unwrapped)")
#     ax3.set_title("QC Rotation per Rod (unwrapped)")
#     ax3.grid(True, which="both", linestyle=":", linewidth=0.7)
#     fig3.tight_layout()
#
#     out3 = meta_dir / "qc_plot_rotation_unwrapped.png"
#     fig3.savefig(out3, dpi=150)
#     print(f"[PLOT] saved: {out3}")
#
#
#     if show:
#         plt.show()
#     else:
#         plt.close("all")