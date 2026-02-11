import argparse
from datetime import datetime, date
from pathlib import Path
import yaml
import os
import matplotlib
import subprocess
import sys

# Verhindert externe Fenster in allen Fällen
matplotlib.use("Agg", force=True)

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

# plotting (du hast das bereits so vorgesehen)
from foosball_skill_sequencing.acquisition.plotting.qc_results_plotting import (
    plot_qc_results_like_legacy,
    LegacyPlotConfig,
)

from foosball_skill_sequencing.common.data_layout import (
    ensure_session_skeleton,
    select_skill_id,
    build_run_layout,
    infer_layout_from_run_dir,
)


# -----------------------
#   Paths helpers
# -----------------------

def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
    data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
    network_root = Path(data["network_data_path"]["raw_data_root"])
    local_root = Path(data["intermediate_local_data_path"]["data_root"])
    return local_root, network_root


def default_session_id() -> str:
    return f"session_{date.today().isoformat()}"


def now_run_id() -> str:
    # robustes, dateisystemfreundliches Format
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def resolve_run_dir_from_user_path(p: Path) -> Path:
    """
    Akzeptiert:
      - run_dir (enthält raw_chunks/ oder raw_frames_png/)
      - raw_chunks/ (direkt)
      - raw_frames_png/ (direkt)
    Gibt immer run_dir zurück.

    Validiert minimal die erwartete Struktur für offline CV.
    """
    p = p.expanduser().resolve()

    if not p.exists():
        raise FileNotFoundError(f"--process-existing path does not exist: {p}")

    # Fall A: User zeigt direkt auf raw_chunks/
    if p.is_dir() and p.name == "raw_chunks":
        run_dir = p.parent
    # Fall B: User zeigt direkt auf raw_frames_png/
    elif p.is_dir() and p.name == "raw_frames_png":
        run_dir = p.parent
    # Fall C: User zeigt auf run_dir
    else:
        run_dir = p

    # Wenn User auf derived/.../<run-id> zeigt: mappe zurück auf raw/.../<run-id>
    try:
        layout = infer_layout_from_run_dir(run_dir)
        # Heuristik: wenn Pfad unter derived liegt, liefert infer_layout_from_run_dir
        # trotzdem ein Layout (data_root/...) – wir nehmen dann raw.run_dir.
        candidate_raw = layout.raw.run_dir
        if candidate_raw != run_dir and (candidate_raw / "raw_chunks").exists():
            run_dir = candidate_raw
    except Exception:
        pass

    # Minimal-Checks: offline CV erwartet raw_chunks
    raw_chunks_dir = run_dir / "raw_chunks"
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(
            "Could not find raw_chunks in resolved run_dir.\n"
            f"  given: {p}\n"
            f"  resolved run_dir: {run_dir}\n"
            f"  expected: {raw_chunks_dir}"
        )

    return run_dir


def open_file(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        return

    if sys.platform.startswith("win"):
        os.startfile(str(path))        # Windows
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)

# -----------------------
#   Main
# -----------------------

def main() -> int:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")
    mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_REF",
                      help="Commit a local run to network and convert chunks to PNG. RUN_REF may be a run_dir path or a run-id.")
    mode.add_argument("--process-existing", type=str, metavar="PATH",
                      help="Run offline CV + plotting on an existing run. PATH may point to run_dir, raw_chunks/, or raw_frames_png/.")

    ap.add_argument("--paths", default="configs/paths_local.yaml")

    # session/skill options (neues Layout)
    ap.add_argument("--session", default=default_session_id(),
                    help="Session-ID, z.B. session_2026-02-12 oder 2026-02-12")
    ap.add_argument("--skill-id", default=None,
                    help="Explizite Skill-ID (überschreibt aktiven Skill).")
    ap.add_argument("--new-skill", action="store_true",
                    help="Erzeugt einen neuen Skill-Ordner in der aktuellen Session und setzt ihn als aktiv.")

    # record options
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--fps", type=float, default=250.0)
    ap.add_argument("--basler-serial", default=None)
    ap.add_argument("--chunk-size", type=int, default=500)

    # commit options
    ap.add_argument("--png-compression", type=int, default=3)

    # offline CV options
    ap.add_argument("--skip-cv", action="store_true", help="Skip offline CV.")
    ap.add_argument("--no-plot", action="store_true", help="Disable plots (plotting only). CV still runs unless --skip-cv.")
    ap.add_argument("--show-plots", action="store_true", help="Display plots inline in PyCharm SciView (no external windows).")
    ap.add_argument("--open-pdf", action="store_true", help="Open generated QC PDF after plotting.")

    args = ap.parse_args()

    local_root, network_root = load_paths(Path(args.paths))

    show = bool(args.show_plots)


    # -----------------------
    #   RECORD
    # -----------------------
    if args.record:
        data_root = Path(local_root)

        session_id = ensure_session_skeleton(data_root, args.session)
        skill_id = select_skill_id(
            data_root=data_root,
            session_id=session_id,
            new_skill=bool(args.new_skill),
            explicit_skill_id=args.skill_id,
        )

        run_id = now_run_id()
        layout = build_run_layout(
            data_root=data_root,
            session_id=session_id,
            skill_id=skill_id,
            run_id=run_id,
            create=True,
        )
        run_dir = layout.raw.run_dir

        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Run directory already exists and is not empty: {run_dir}")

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
        print(f"[ACQ] session_id={session_id} skill_id={skill_id}")
        print(
            f"[ACQ] frames_buffered={stats.frames_buffered} "
            f"max_frames={stats.max_frames} "
            f"shape_hw={stats.shape_hw}"
        )

        # -----------------------
        #   OFFLINE CV + PLOTTING
        # -----------------------
        if not args.skip_cv:
            qc_cfg = LiveQcConfig(
                artifacts_root=Path("artifacts"),
                registry_relpath=Path("registry/active_calibration_pointer.json"),
                sample_n_frames=1,
                sample_strategy="uniform",
                write_json=False,
                write_csv=True,
                out_basename="qc_results_for_plotting",  # wichtig: dein neuer Name
            )

            print("[CV] starting offline CV pass on ALL frames ...")
            qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
            print("[CV] done.")
            print("[CV] per-rod summary:",
                  [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
            print("[CV] detailed log written to data/derived/.../<run-id>/rod_cv_logs/rodXX_cv_log.csv")
        else:
            print("[CV] skipped (--skip-cv)")

        if not args.no_plot:
            written = plot_qc_results_like_legacy(
                run_dir=Path(run_dir),
                config=LegacyPlotConfig(
                    csv_basename="qc_results_for_plotting",
                    show=show,
                    show_in_pycharm_sciview=show,
                    save_png=True,
                    save_pdf_multipage=True,
                ),
                rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
            )
            if args.open_pdf:
                for p in written:
                    if p.suffix.lower() == ".pdf":
                        open_file(p)

        return 0

    # -----------------------
    #   PROCESS EXISTING
    # -----------------------
    if args.process_existing:
        run_dir = resolve_run_dir_from_user_path(Path(args.process_existing))
        print(f"[PROCESS] resolved run_dir={run_dir}")

        if not args.skip_cv:
            qc_cfg = LiveQcConfig(
                artifacts_root=Path("artifacts"),
                registry_relpath=Path("registry/active_calibration_pointer.json"),
                sample_n_frames=1,
                sample_strategy="uniform",
                write_json=False,
                write_csv=True,
                out_basename="qc_results_for_plotting",
            )
            print("[CV] starting offline CV pass on ALL frames ...")
            qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
            print("[CV] done.")
            print("[CV] per-rod summary:",
                  [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
        else:
            print("[CV] skipped (--skip-cv)")

        if not args.no_plot:
            written = plot_qc_results_like_legacy(
                run_dir=Path(run_dir),
                config=LegacyPlotConfig(
                    csv_basename="qc_results_for_plotting",
                    show=show,
                    show_in_pycharm_sciview=show,
                    save_png=True,
                    save_pdf_multipage=True,
                ),
                rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
            )
            if args.open_pdf:
                for p in written:
                    if p.suffix.lower() == ".pdf":
                        open_file(p)
        else:
            print("[PLOT] skipped (--no-plot)")

        return 0

    # -----------------------
    #   COMMIT
    # -----------------------
    if args.commit_raw_chunks:
        run_ref = args.commit_raw_chunks

        # 1) If RUN_REF is a path, resolve directly
        p = Path(run_ref)
        if p.exists():
            local_run_dir = resolve_run_dir_from_user_path(p)
        else:
            # 2) Otherwise interpret as run_id in current session/active skill
            data_root = Path(local_root)
            session_id = ensure_session_skeleton(data_root, args.session)
            skill_id = select_skill_id(
                data_root=data_root,
                session_id=session_id,
                new_skill=False,
                explicit_skill_id=args.skill_id,
            )
            local_run_dir = build_run_layout(
                data_root=data_root,
                session_id=session_id,
                skill_id=skill_id,
                run_id=str(run_ref),
                create=False,
            ).raw.run_dir

        dst = commit_run_with_png_conversion(
            local_run_dir=local_run_dir,
            network_root=network_root,
            png_compression=int(args.png_compression),
        )
        print(f"[COMMIT] src={local_run_dir} -> {dst}")
        return 0

    print("[ERROR] invalid mode")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())



"""
    HAT SUPER FUNKTIONIERT AM 11.02.
        ALSO NICHT LÖSCHEN!!!

"""
# import argparse
# from datetime import datetime
# from pathlib import Path
# import yaml
# import os
# import matplotlib
# import subprocess
# import sys
#
# # Verhindert externe Fenster in allen Fällen
# matplotlib.use("Agg", force=True)
#
# # config-setups
# from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
# from foosball_skill_sequencing.acquisition.basler_camera.basler_config import BaslerConfig
#
# # acquisition
# from foosball_skill_sequencing.acquisition.basler_camera.basler_device import BaslerDevice
# from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber
#
# # commit
# from foosball_skill_sequencing.acquisition.commit import commit_run_with_png_conversion
#
# # offline CV
# from foosball_skill_sequencing.acquisition.postrun_computer_vision.types import LiveQcConfig
# from foosball_skill_sequencing.acquisition.postrun_computer_vision.run_cv import run_posthoc_qc
#
# # plotting (du hast das bereits so vorgesehen)
# from foosball_skill_sequencing.acquisition.plotting.qc_results_plotting import (
#     plot_qc_results_like_legacy,
#     LegacyPlotConfig,
# )
#
#
# # -----------------------
# #   Paths helpers
# # -----------------------
#
# def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
#     data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
#     network_root = Path(data["network_data_path"]["raw_data_root"])
#     local_root = Path(data["intermediate_local_data_path"]["data_root"])
#     return local_root, network_root
#
#
# def make_local_run_dir(local_root: Path, run_id: str) -> Path:
#     # akzeptiert sowohl <...>/raw als root als auch parent-root
#     if local_root.name.lower() == "raw":
#         return local_root / run_id
#     return local_root / "raw" / run_id
#
#
# def now_run_id() -> str:
#     # robustes, dateisystemfreundliches Format
#     return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
#
#
# def resolve_run_dir_from_user_path(p: Path) -> Path:
#     """
#     Akzeptiert:
#       - run_dir (enthält raw_chunks/ oder raw_frames_png/)
#       - raw_chunks/ (direkt)
#       - raw_frames_png/ (direkt)
#     Gibt immer run_dir zurück.
#
#     Validiert minimal die erwartete Struktur für offline CV.
#     """
#     p = p.expanduser().resolve()
#
#     if not p.exists():
#         raise FileNotFoundError(f"--process-existing path does not exist: {p}")
#
#     # Fall A: User zeigt direkt auf raw_chunks/
#     if p.is_dir() and p.name == "raw_chunks":
#         run_dir = p.parent
#     # Fall B: User zeigt direkt auf raw_frames_png/
#     elif p.is_dir() and p.name == "raw_frames_png":
#         run_dir = p.parent
#     # Fall C: User zeigt auf run_dir
#     else:
#         run_dir = p
#
#     # Minimal-Checks: offline CV erwartet raw_chunks (dein run_posthoc_qc läuft darauf)
#     raw_chunks_dir = run_dir / "raw_chunks"
#     if not raw_chunks_dir.exists():
#         raise FileNotFoundError(
#             "Could not find raw_chunks in resolved run_dir.\n"
#             f"  given: {p}\n"
#             f"  resolved run_dir: {run_dir}\n"
#             f"  expected: {raw_chunks_dir}"
#         )
#
#     return run_dir
#
#
# def open_file(path: Path) -> None:
#     path = Path(path)
#     if not path.exists():
#         return
#
#     if sys.platform.startswith("win"):
#         os.startfile(str(path))        # Windows
#     elif sys.platform == "darwin":
#         subprocess.run(["open", str(path)], check=False)
#     else:
#         subprocess.run(["xdg-open", str(path)], check=False)
#
# # -----------------------
# #   Main
# # -----------------------
#
# def main() -> int:
#     ap = argparse.ArgumentParser()
#
#     mode = ap.add_mutually_exclusive_group(required=True)
#     mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")
#     mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_ID",
#                       help="Commit existing local run to network and convert chunks to PNG (existing logic)")
#     mode.add_argument("--process-existing", type=str, metavar="PATH",
#                       help="Run offline CV + plotting on an existing run. PATH may point to run_dir, raw_chunks/, or raw_frames_png/.")
#
#     ap.add_argument("--paths", default="configs/paths_local.yaml")
#
#     # record options
#     ap.add_argument("--duration-s", type=float, default=30.0)
#     ap.add_argument("--fps", type=float, default=250.0)
#     ap.add_argument("--basler-serial", default=None)
#     ap.add_argument("--chunk-size", type=int, default=500)
#
#     # commit options
#     ap.add_argument("--png-compression", type=int, default=3)
#
#     # offline CV options
#     ap.add_argument("--skip-cv", action="store_true", help="Skip offline CV.")
#     ap.add_argument("--no-plot", action="store_true", help="Disable plots (plotting only). CV still runs unless --skip-cv.")
#     ap.add_argument("--show-plots", action="store_true", help="Display plots inline in PyCharm SciView (no external windows).")
#     ap.add_argument("--open-pdf", action="store_true", help="Open generated QC PDF after plotting.")
#
#     args = ap.parse_args()
#
#     local_root, network_root = load_paths(Path(args.paths))
#
#     show = bool(args.show_plots)
#
#
#     # -----------------------
#     #   RECORD
#     # -----------------------
#     if args.record:
#         run_id = now_run_id()
#         run_dir = make_local_run_dir(local_root, run_id)
#         run_dir.mkdir(parents=True, exist_ok=False)
#
#         acq_cfg = AcquisitionConfig(
#             fps=float(args.fps),
#             duration_s=float(args.duration_s),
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
#         dev = BaslerDevice(basler_cfg)
#         dev.open()
#         print(f"[ACQ] device opened={dev.is_open()}")
#
#         try:
#             grabber = FrameGrabber(dev, acq_cfg)
#             stats = grabber.run(
#                 run_dir=run_dir,
#                 device_cfg_dump=dev.to_dict(),
#                 chunk_size=int(args.chunk_size),
#             )
#         finally:
#             dev.close()
#
#         print(f"[ACQ] run_id={run_id}")
#         print(f"[ACQ] local_dir={run_dir}")
#         print(
#             f"[ACQ] frames_buffered={stats.frames_buffered} "
#             f"max_frames={stats.max_frames} "
#             f"shape_hw={stats.shape_hw}"
#         )
#
#         # -----------------------
#         #   OFFLINE CV + PLOTTING
#         # -----------------------
#         if not args.skip_cv:
#             qc_cfg = LiveQcConfig(
#                 artifacts_root=Path("artifacts"),
#                 registry_relpath=Path("registry/active_calibration_pointer.json"),
#                 sample_n_frames=1,
#                 sample_strategy="uniform",
#                 write_json=True,
#                 write_csv=True,
#                 out_basename="qc_results_for_plotting",  # wichtig: dein neuer Name
#             )
#
#             print("[CV] starting offline CV pass on ALL frames ...")
#             qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
#             print("[CV] done.")
#             print("[CV] per-rod summary:",
#                   [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
#             print("[CV] detailed log written to <repo-root>/data/raw/<run_id>/cv_logs.csv")
#         else:
#             print("[CV] skipped (--skip-cv)")
#
#         if not args.no_plot:
#             written = plot_qc_results_like_legacy(
#                 run_dir=Path(run_dir),
#                 config=LegacyPlotConfig(
#                     csv_basename="qc_results_for_plotting",
#                     show=show,
#                     show_in_pycharm_sciview=show,
#                     save_png=True,
#                     save_pdf_multipage=True,
#                 ),
#                 rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
#             )
#             if args.open_pdf:
#                 for p in written:
#                     if p.suffix.lower() == ".pdf":
#                         open_file(p)
#
#         return 0
#
#     # -----------------------
#     #   PROCESS EXISTING
#     # -----------------------
#     if args.process_existing:
#         run_dir = resolve_run_dir_from_user_path(Path(args.process_existing))
#         print(f"[PROCESS] resolved run_dir={run_dir}")
#
#         if not args.skip_cv:
#             qc_cfg = LiveQcConfig(
#                 artifacts_root=Path("artifacts"),
#                 registry_relpath=Path("registry/active_calibration_pointer.json"),
#                 sample_n_frames=1,
#                 sample_strategy="uniform",
#                 write_json=True,
#                 write_csv=True,
#                 out_basename="qc_results_for_plotting",
#             )
#             print("[CV] starting offline CV pass on ALL frames ...")
#             qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
#             print("[CV] done.")
#             print("[CV] per-rod summary:",
#                   [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
#         else:
#             print("[CV] skipped (--skip-cv)")
#
#         if not args.no_plot:
#             written = plot_qc_results_like_legacy(
#                 run_dir=Path(run_dir),
#                 config=LegacyPlotConfig(
#                     csv_basename="qc_results_for_plotting",
#                     show=show,
#                     show_in_pycharm_sciview=show,
#                     save_png=True,
#                     save_pdf_multipage=True,
#                 ),
#                 rod_names={0: "W1", 1: "B3", 2: "B5", 3: "B2", 4: "B1"},
#             )
#             if args.open_pdf:
#                 for p in written:
#                     if p.suffix.lower() == ".pdf":
#                         open_file(p)
#         else:
#             print("[PLOT] skipped (--no-plot)")
#
#         return 0
#
#     # -----------------------
#     #   COMMIT
#     # -----------------------
#     if args.commit_raw_chunks:
#         run_id = args.commit_raw_chunks
#         local_run_dir = make_local_run_dir(local_root, run_id)
#
#         dst = commit_run_with_png_conversion(
#             local_run_dir=local_run_dir,
#             network_root=network_root,
#             png_compression=int(args.png_compression),
#         )
#         print(f"[COMMIT] run_id={run_id} -> {dst}")
#         return 0
#
#     print("[ERROR] invalid mode")
#     return 2
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())
