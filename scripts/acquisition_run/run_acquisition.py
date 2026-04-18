# """
# python .\scripts\run_acquisition.py
#
#     Erste Aufnahme in neuer Session (Skill wird automatisch `skill_001`)
#          --record --session session_2026-02-12
#     Neuen Skill starten (ab jetzt gehen neue Runs in den neuen Skill)
#          --record --session session_2026-02-12 --new-skill
#      Explizit Skill setzen (überschreibt „active skill“)
#         --record --session session_2026-02-12 --skill-id <dein_skill_id>
#

# IMMER ZUSÄTZLICH
#     --show-plots --open-pdf --duration-s 5
#
# Sonst noch nötig vielleicht:
#     --show-plots --open-pdf --process-existing "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-02_09-46-28"


# python .\scripts\run_acquisition.py  --record --session session_2026-02-12 --show-plots --open-pdf

# """

import argparse
from datetime import datetime, date
from pathlib import Path
import os
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import matplotlib
import yaml

# Verhindert externe Fenster in allen Fällen
matplotlib.use("Agg", force=True)

# config-setups
from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
from foosball_skill_sequencing.acquisition.basler_camera.basler_config import BaslerConfig

# acquisition
from foosball_skill_sequencing.acquisition.basler_camera.basler_device import BaslerDevice
from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber

# commit
from foosball_skill_sequencing.posthoc_processing.commit_to_network import commit_run_with_png_conversion

# offline CV
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.qc_types import LiveQcConfig
from foosball_skill_sequencing.posthoc_processing.postrun_computer_vision.run_cv_legacy import run_posthoc_qc

# plotting
from foosball_skill_sequencing.posthoc_processing.plotting import (
    plot_qc_results_like_legacy,
    LegacyPlotConfig,
)

# layout + counters
from foosball_skill_sequencing.common.data_layout import (
    ensure_session_skeleton,
    select_skill_context,
    build_run_layout,
    infer_layout_from_run_dir,
    bump_counter_on_new_skill,
    bump_counter_on_new_run,
    load_run_counter,
)

# metadata templates
from foosball_skill_sequencing._metadata import (
    deploy_global_metadata_templates,
    deploy_session_metadata_template,
    deploy_skill_metadata_template,
    deploy_run_metadata_template,
)
from foosball_skill_sequencing._metadata.writers import find_repo_root


# -----------------------
#   Helpers
# -----------------------

_TZ = ZoneInfo("Europe/Berlin")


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


def open_file(path: Path) -> None:
    path = Path(path)
    if not path.exists():
        return

    if sys.platform.startswith("win"):
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.run(["open", str(path)], check=False)
    else:
        subprocess.run(["xdg-open", str(path)], check=False)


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

    if p.is_dir() and p.name == "raw_chunks":
        run_dir = p.parent
    elif p.is_dir() and p.name == "raw_frames_png":
        run_dir = p.parent
    else:
        run_dir = p

    # Wenn User auf derived/.../<run-id> zeigt: mappe zurück auf raw/.../<run-id>
    try:
        layout = infer_layout_from_run_dir(run_dir)
        candidate_raw = layout.raw.run_dir
        if candidate_raw != run_dir and (candidate_raw / "raw_chunks").exists():
            run_dir = candidate_raw
    except Exception:
        pass

    raw_chunks_dir = run_dir / "raw_chunks"
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(
            "Could not find raw_chunks in resolved run_dir.\n"
            f"  given: {p}\n"
            f"  resolved run_dir: {run_dir}\n"
            f"  expected: {raw_chunks_dir}"
        )
    return run_dir


def _yaml_load(path: Path) -> dict:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _yaml_dump(path: Path, payload: dict) -> None:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _set_if_missing(d: dict, key: str, value) -> None:
    if key not in d or d[key] in ("", None):
        d[key] = value

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ("true", "1", "yes", "y"):
        return True
    if v.lower() in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")

def update_skill_metadata_once(
    *,
    skill_meta_path: Path,
    session_id: str,
    skill_id: str,
    skill_index: int,
    skill_duration: int,
) -> None:
    """
    Ergänzt nur machine-written Header in der Skill-Metadaten-Datei.
    Wird idealerweise nur beim Anlegen eines neuen Skills aufgerufen.
    Überschreibt keine manuellen Felder.
    """
    skill_dict = _yaml_load(skill_meta_path)

    skill_dict.setdefault("session", {})
    _set_if_missing(skill_dict["session"], "session_id", session_id)

    skill_dict.setdefault("skill", {})
    _set_if_missing(skill_dict["skill"], "skill_id", skill_id)
    _set_if_missing(skill_dict["skill"], "skill_index", int(skill_index))
    _set_if_missing(skill_dict["skill"], "created_at", datetime.now(_TZ).isoformat())
    _set_if_missing(skill_dict["skill"], "duration-s", skill_duration)

    _yaml_dump(skill_meta_path, skill_dict)


def update_run_metadata_header(
    *,
    run_meta_path: Path,
    session_id: str,
    skill_id: str,
    skill_index: int,
    run_id: str,
    run_index_session: int,
    run_index_within_skill: int,
) -> dict:
    """
    Ergänzt run-level Header (session/skill/run). Manuelle Notizen bleiben unangetastet.
    Gibt das geladene+aktualisierte dict zurück (für spätere Erweiterungen wie posthoc_cv).
    """
    meta = _yaml_load(run_meta_path)

    meta.setdefault("session", {})
    _set_if_missing(meta["session"], "session_id", session_id)

    meta.setdefault("skill", {})
    _set_if_missing(meta["skill"], "skill_id", skill_id)
    _set_if_missing(meta["skill"], "skill_index", int(skill_index))

    meta.setdefault("run", {})
    _set_if_missing(meta["run"], "run_id", run_id)
    _set_if_missing(meta["run"], "run_index_session", int(run_index_session))
    _set_if_missing(meta["run"], "run_index_within_skill", int(run_index_within_skill))

    _yaml_dump(run_meta_path, meta)
    return meta


def write_posthoc_cv_block(
    *,
    run_meta_path: Path,
    meta_dict: dict,
    cv_total_runtime_s: float,
    n_frames_processed: int,
    started_at_iso: str,
    finished_at_iso: str,
) -> None:
    """
    Schreibt/aktualisiert den posthoc_cv Block. Das ist explizit auto-generated und darf überschrieben werden.
    """
    meta_dict["posthoc_cv"] = {
        "total_runtime_s": float(round(cv_total_runtime_s, 6)),
        "n_frames_processed": int(n_frames_processed),
        "mean_time_per_frame_s": float(round(cv_total_runtime_s / max(int(n_frames_processed), 1), 9)),
        "started_at": started_at_iso,
        "finished_at": finished_at_iso,
    }
    _yaml_dump(run_meta_path, meta_dict)


# -----------------------
#   Main
# -----------------------

def main() -> int:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record a new run to local intermediate storage")
    mode.add_argument(
        "--commit-raw-chunks",
        type=str,
        metavar="RUN_REF",
        help="Commit a local run to network and convert chunks to PNG. RUN_REF may be a run_dir path or a run-id.",
    )
    mode.add_argument(
        "--process-existing",
        type=str,
        metavar="PATH",
        help="Run offline CV + plotting on an existing run. PATH may point to run_dir, raw_chunks/, or raw_frames_png/.",
    )

    ap.add_argument("--paths", default="configs/paths_local.yaml")

    # session/skill options
    ap.add_argument("--session", default=default_session_id(), help="Session-ID, z.B. session_2026-02-12")
    ap.add_argument("--skill-id", default=None, help="Explizite Skill-ID (überschreibt aktiven Skill).")
    ap.add_argument("--new-skill", action="store_true", help="Erzeugt einen neuen Skill-Ordner und setzt ihn aktiv.")

    # record options
    ap.add_argument("--duration-s", type=float, default=30.0)
    ap.add_argument("--fps", type=float, default=250.0)
    ap.add_argument("--basler-serial", default=None)
    ap.add_argument("--chunk-size", type=int, default=500)

    # commit options
    ap.add_argument("--png-compression", type=int, default=3)

    # offline CV options
    ap.add_argument("--skip-cv", action="store_true", help="Skip offline CV.")
    # ap.add_argument("--no-plot", action="store_true", help="Disable plots (plotting only).")
    ap.add_argument("--no-plot", type=str2bool, nargs="?", const=True, default=True, help="Disable plotting.")
    ap.add_argument("--show-plots", action="store_true", help="Display plots inline in PyCharm SciView.")
    ap.add_argument("--open-pdf", action="store_true", help="Open generated QC PDF after plotting.")

    ap.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optionaler Zielordner für posthoc CV/Plot-Outputs bei --process-existing.",
    )

    args = ap.parse_args()

    local_root, network_root = load_paths(Path(args.paths))
    show = bool(args.show_plots)

    # Hard rule: no CV => no plots (because no qc CSV / cv logs)
    if args.skip_cv:
        args.no_plot = True

    # -----------------------
    #   RECORD
    # -----------------------
    if args.record:
        data_root = Path(local_root)
        session_id = str(args.session)

        # Ensure session skeleton exists (return value is ignored by design)
        ensure_session_skeleton(data_root, session_id)

        # Select/possibly create active skill
        skill_id, created_new_skill = select_skill_context(
            data_root=data_root,
            session_id=session_id,
            new_skill=bool(args.new_skill),
            explicit_skill_id=args.skill_id,
        )

        # Counters: bump on new skill creation
        if created_new_skill:
            bump_counter_on_new_skill(data_root, session_id)

        # Templates deployment
        repo_root = find_repo_root(Path.cwd())
        deploy_global_metadata_templates(repo_root=repo_root, data_root=data_root)

        deploy_session_metadata_template(
            repo_root=repo_root,
            session_meta_yaml=(data_root / "metadata" / session_id / "session_metadata.yaml"),
        )

        run_id = now_run_id()
        layout = build_run_layout(
            data_root=data_root,
            session_id=session_id,
            skill_id=skill_id,
            run_id=run_id,
            create=False,
        )
        run_dir = layout.raw.run_dir

        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"Run directory already exists and is not empty: {run_dir}")

        # Create directories (raw/derived/metadata)
        layout.ensure_dirs()

        # Always deploy templates (copy-if-missing)
        deploy_skill_metadata_template(repo_root=repo_root, skill_meta_yaml=layout.metadata.skill_yaml)
        deploy_run_metadata_template(repo_root=repo_root, run_meta_yaml=layout.metadata.run_yaml)

        # Bump run counter once per run (now indices are current for this run)
        bump_counter_on_new_run(data_root, session_id)
        counter = load_run_counter(data_root, session_id)

        # Acquisition configs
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
            width=1432,
            height=900,
            offset_x=24,
            offset_y=96,
            retrieve_timeout_ms=5000,
        )

        # Acquire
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

        # ---- Always print IDs/counters/frame stats (independent of CV)
        print("[IDs]")
        print(f"  session_id={session_id}")
        print(f"  skill_id={skill_id}")
        print(f"  run_id={run_id}")

        print("[COUNTER]")
        print(f"  Runs INSGESAMT       = {counter.session_run_count}")
        print(f"  Runs in diesem Skill = {counter.skill_run_count}")
        print(f"  Skill index          = {counter.skill_count_total}")

        print("[Frame-stats]")
        print(f"  frames_buffered={stats.frames_buffered}")
        print(f"  max_frames={stats.max_frames}")
        print(f"  shape_hw={stats.shape_hw}")

        # ---- Always write/complete run-metadata header (even if skip_cv)
        meta_dict = update_run_metadata_header(
            run_meta_path=layout.metadata.run_yaml,
            session_id=session_id,
            skill_id=skill_id,
            skill_index=counter.skill_count_total,
            run_id=run_id,
            run_index_session=counter.session_run_count,
            run_index_within_skill=counter.skill_run_count,
        )

        # ---- Write/complete skill-metadata header only once when a new skill was created
        if created_new_skill:
            update_skill_metadata_once(
                skill_meta_path=layout.metadata.skill_yaml,
                session_id=session_id,
                skill_id=skill_id,
                skill_index=counter.skill_count_total,
                skill_duration=args.duration_s,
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
                write_csv=not args.no_plot,
                out_basename="qc_results_for_plotting",
            )

            cv_started_at = datetime.now(_TZ)
            t0 = time.perf_counter()

            qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)

            cv_finished_at = datetime.now(_TZ)
            cv_total_runtime_s = time.perf_counter() - t0

            n_frames = int(getattr(stats, "frames_buffered", 0))

            # Update posthoc_cv block in the SAME run metadata yaml
            meta_dict = _yaml_load(layout.metadata.run_yaml)  # reload to preserve any manual edits since header write
            write_posthoc_cv_block(
                run_meta_path=layout.metadata.run_yaml,
                meta_dict=meta_dict,
                cv_total_runtime_s=cv_total_runtime_s,
                n_frames_processed=n_frames,
                started_at_iso=cv_started_at.isoformat(),
                finished_at_iso=cv_finished_at.isoformat(),
            )

            print("[CV]")
            print(f"  total_duration_s={cv_total_runtime_s:.3f}")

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

        if args.skip_cv:
            print("[CV] skipped (--skip-cv)")
            print("[PLOT] skipped (because --skip-cv implies --no-plot)")
            return 0

        qc_cfg = LiveQcConfig(
            artifacts_root=Path("artifacts"),
            registry_relpath=Path("registry/active_calibration_pointer.json"),
            sample_n_frames=1,
            sample_strategy="uniform",
            write_json=False,
            write_csv=not args.no_plot,
            out_basename="qc_results_for_plotting",
        )

        print("[CV] starting offline CV pass on ALL frames ...")
        # qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
        qc_output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
        qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg, output_dir=qc_output_dir)

        print("[CV] done.")


        # TODO: ACHTUNG: output_dir fehlt hier noch!! habe ich "missachtet" Stand 26-04-05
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

        p = Path(run_ref)
        if p.exists():
            local_run_dir = resolve_run_dir_from_user_path(p)
        else:
            data_root = Path(local_root)
            session_id = str(args.session)
            ensure_session_skeleton(data_root, session_id)

            skill_id, _created = select_skill_context(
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
















#
# import argparse
# from datetime import datetime, date
# from pathlib import Path
# import yaml
# import os
# import time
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
# from foosball_skill_sequencing.common.data_layout import (
#     ensure_session_skeleton,
#     select_skill_context,
#     build_run_layout,
#     infer_layout_from_run_dir,
#     bump_counter_on_new_skill,
#     bump_counter_on_new_run,
#     load_run_counter,
# )
#
# from foosball_skill_sequencing.metadata import (
#     deploy_global_metadata_templates,
#     deploy_session_metadata_template,
#     deploy_skill_metadata_template,
#     deploy_run_metadata_template,
# )
# from foosball_skill_sequencing.metadata.writers import find_repo_root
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
# def default_session_id() -> str:
#     return f"session_{date.today().isoformat()}"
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
#     # Wenn User auf derived/.../<run-id> zeigt: mappe zurück auf raw/.../<run-id>
#     try:
#         layout = infer_layout_from_run_dir(run_dir)
#         # Heuristik: wenn Pfad unter derived liegt, liefert infer_layout_from_run_dir
#         # trotzdem ein Layout (data_root/...) – wir nehmen dann raw.run_dir.
#         candidate_raw = layout.raw.run_dir
#         if candidate_raw != run_dir and (candidate_raw / "raw_chunks").exists():
#             run_dir = candidate_raw
#     except Exception:
#         pass
#
#     # Minimal-Checks: offline CV erwartet raw_chunks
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
#
#
#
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
#     mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_REF",
#                       help="Commit a local run to network and convert chunks to PNG. RUN_REF may be a run_dir path or a run-id.")
#     mode.add_argument("--process-existing", type=str, metavar="PATH",
#                       help="Run offline CV + plotting on an existing run. PATH may point to run_dir, raw_chunks/, or raw_frames_png/.")
#
#     ap.add_argument("--paths", default="configs/paths_local.yaml")
#
#     # session/skill options (neues Layout)
#     ap.add_argument("--session", default=default_session_id(),
#                     help="Session-ID, z.B. session_2026-02-12 oder 2026-02-12")
#     ap.add_argument("--skill-id", default=None,
#                     help="Explizite Skill-ID (überschreibt aktiven Skill).")
#     ap.add_argument("--new-skill", action="store_true",
#                     help="Erzeugt einen neuen Skill-Ordner in der aktuellen Session und setzt ihn als aktiv.")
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
#     if args.skip_cv:
#         args.no_plot = True
#
#     # -----------------------
#     #   RECORD
#     # -----------------------
#     if args.record:
#         data_root = Path(local_root)
#
#         # args.session ist die Session-ID als String
#         session_id = str(args.session)
#
#         # Ordnerstruktur anlegen (Returnwert NICHT als session_id verwenden!)
#         ensure_session_skeleton(data_root, session_id)
#
#         skill_id, created_new_skill = select_skill_context(
#             data_root=data_root,
#             session_id=session_id,
#             new_skill=bool(args.new_skill),
#             explicit_skill_id=args.skill_id,
#         )
#
#         # --------- internal counters (run/skill counting) ---------
#         # nur dann als "neuer Skill" zählen, wenn wirklich ein neuer Skill-ID erzeugt wurde
#         if created_new_skill:
#             bump_counter_on_new_skill(data_root, session_id)
#
#         # --------- metadata templates deployment ---------
#         repo_root = find_repo_root(Path.cwd())
#         deploy_global_metadata_templates(repo_root=repo_root, data_root=data_root)
#
#         # Session-Metadaten einmalig pro Session
#         # (wird nur kopiert, wenn sie noch nicht existiert)
#         deploy_session_metadata_template(
#             repo_root=repo_root,
#             session_meta_yaml=(data_root / "metadata" / session_id / "session_metadata.yaml"),
#         )
#
#         run_id = now_run_id()
#         layout = build_run_layout(
#             data_root=data_root,
#             session_id=session_id,
#             skill_id=skill_id,
#             run_id=run_id,
#             create=False,  # WICHTIG: NICHT sofort Ordner erzeugen
#         )
#
#         run_dir = layout.raw.run_dir  # oder layout.raw_run_dir
#
#         if run_dir.exists() and any(run_dir.iterdir()):
#             raise FileExistsError(f"Run directory already exists and is not empty: {run_dir}")
#
#         # jetzt erst erzeugen
#         layout.ensure_dirs()
#
#         # Skill-/Run-Metadaten zur richtigen Zeit erzeugen:
#         # - Skill: nur beim erstmaligen Anlegen (created_new_skill) sinnvoll, aber "copy_if_missing" ist idempotent.
#         deploy_skill_metadata_template(repo_root=repo_root, skill_meta_yaml=layout.metadata.skill_yaml)
#         if created_new_skill:
#             deploy_run_metadata_template(repo_root=repo_root, run_meta_yaml=layout.metadata.run_yaml)
#
#         # Run-Zähler fortschreiben (pro Run genau einmal)
#         bump_counter_on_new_run(data_root, session_id)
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
#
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
#                 write_json=False,
#                 write_csv=True,
#                 out_basename="qc_results_for_plotting",  # wichtig: dein neuer Name
#             )
#
#             # print("[CV] starting offline CV pass on ALL frames ...")
#             # t0 = time.perf_counter()
#             #
#             # qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
#             # t1 = time.perf_counter()
#             # cv_duration_s = t1 - t0
#
#             from zoneinfo import ZoneInfo
#             counter = load_run_counter(data_root, session_id)
#
#             tz = ZoneInfo("Europe/Berlin")
#             cv_started_at = datetime.now(tz)
#             t0 = time.perf_counter()
#
#             qc_res = run_posthoc_qc(run_dir=run_dir, config=qc_cfg)
#
#             cv_finished_at = datetime.now(tz)
#             cv_total_runtime_s = time.perf_counter() - t0
#
#             meta_path = layout.metadata.run_yaml
#
#             # -----------------------
#             #   Metadata per skill writer
#             # -----------------------
#
#             # YAML laden (falls leer → {})
#             meta_dict = {}
#             if meta_path.exists():
#                 meta_dict = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
#             # --- Session / Skill / Run ergänzen ---
#             meta_dict.setdefault("session", {})
#             meta_dict["session"]["session_id"] = session_id
#             meta_dict.setdefault("skill", {})
#             meta_dict["skill"]["skill_id"] = skill_id
#             meta_dict["skill"]["skill_index"] = counter.skill_count_total
#             meta_dict.setdefault("run", {})
#             meta_dict["run"]["run_id"] = run_id
#             # run_index optional aus RunCounter holen
#             counter = load_run_counter(data_root, session_id)
#             meta_dict["run"]["run_index"] = counter.session_run_count
#
#             # -----------------------
#             #   Metadata per skill writer
#             # -----------------------
#             if created_new_skill:
#                 skill_meta_path = layout.metadata.skill_yaml
#                 skill_dict = {}
#                 if skill_meta_path.exists():
#                     skill_dict = yaml.safe_load(skill_meta_path.read_text(encoding="utf-8")) or {}
#                 # Nur ergänzen, nicht überschreiben
#                 skill_dict.setdefault("session", {})
#                 skill_dict["session"]["session_id"] = session_id
#
#                 skill_dict.setdefault("skill", {})
#                 skill_dict["skill"]["skill_id"] = skill_id
#                 meta_dict["skill"]["skill_index"] = counter.skill_count_total
#                 # created_at nur setzen, wenn noch nicht vorhanden
#                 skill_dict["skill"].setdefault("created_at", datetime.now(tz).isoformat())
#                 skill_meta_path.write_text(
#                     yaml.safe_dump(skill_dict, sort_keys=False),
#                     encoding="utf-8",
#                 )
#
#
#             # -----------------------
#             #   posthoc CV block
#             # -----------------------
#
#             n_frames = int(getattr(stats, "frames_buffered", 0))
#
#             meta_dict["posthoc_cv"] = {
#                 "total_runtime_s": float(round(cv_total_runtime_s, 6)),
#                 "n_frames_processed": n_frames,
#                 "mean_time_per_frame_s": float(round(cv_total_runtime_s / max(n_frames, 1), 9)),
#                 "started_at": cv_started_at.isoformat(),
#                 "finished_at": cv_finished_at.isoformat(),
#             }
#
#             # YAML zurückschreiben
#             meta_path.write_text(
#                 yaml.safe_dump(meta_dict, sort_keys=False),
#                 encoding="utf-8",
#             )
#
#             print(f"[IDs]")
#             # print(f"[ACQ] local_dir={run_dir}")
#             if args.session:
#                 print(f"  session_id={session_id}")
#             print(f"  skill_id={skill_id}")
#             print(f"  run_id={run_id}")
#             print("[COUNTER]")
#             print(f"  Runs INSGESAMT              = {counter.session_run_count}")
#             print(f"  Runs in diesem Skill        = {counter.skill_run_count}")
#             print(f"  Skill index                 = {counter.skill_count_total}")
#             print(f"[Frame-stats]")
#             print(f"  frames_buffered={stats.frames_buffered} ")
#             # print(f"  max_frames={stats.max_frames} ")
#             print(f"  shape_hw={stats.shape_hw}")
#             # print("[CV-stats]")
#             # print(f"  total_duration_s = {cv_total_runtime_s:.3f}")
#             # print("[CV] per-rod summary:",
#             #       [(s.rod_index, s.y_trans_median_px, s.angle_median_deg) for s in qc_res.per_rod_summary])
#             # print("[CV] detailed log written to data/derived/.../<run-id>/rod_cv_logs/rodXX_cv_log.csv")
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
#                 write_json=False,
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
#         run_ref = args.commit_raw_chunks
#
#         # 1) If RUN_REF is a path, resolve directly
#         p = Path(run_ref)
#         if p.exists():
#             local_run_dir = resolve_run_dir_from_user_path(p)
#         else:
#             # 2) Otherwise interpret as run_id in current session/active skill
#             data_root = Path(local_root)
#             session_id = ensure_session_skeleton(data_root, args.session)
#             skill_id, _created = select_skill_context(
#                 data_root=data_root,
#                 session_id=session_id,
#                 new_skill=False,
#                 explicit_skill_id=args.skill_id,
#             )
#             local_run_dir = build_run_layout(
#                 data_root=data_root,
#                 session_id=session_id,
#                 skill_id=skill_id,
#                 run_id=str(run_ref),
#                 create=False,
#             ).raw.run_dir
#
#         dst = commit_run_with_png_conversion(
#             local_run_dir=local_run_dir,
#             network_root=network_root,
#             png_compression=int(args.png_compression),
#         )
#         print(f"[COMMIT] src={local_run_dir} -> {dst}")
#         return 0
#
#     print("[ERROR] invalid mode")
#     return 2
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())
#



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
