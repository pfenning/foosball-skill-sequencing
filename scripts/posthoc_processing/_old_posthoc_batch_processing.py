# """
#     Ganze Pipeline ab CV_Acquisition
#         python .\scripts\posthoc_processing\batch_posthoc_processing.py `
#         "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter" `
#         --output-root "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter_out" `
#         --start-at cv_acquisition
#     Ab Ball-Detection:
#         python .\scripts\posthoc_processing\batch_posthoc_processing.py `
#         "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter" `
#         --output-root "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter_out" `
#         --start-at ball_detection
#     Ab State-Space-Creatio:
#         python .\scripts\posthoc_processing\batch_posthoc_processing.py `
#         "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter" `
#         --output-root "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter" `
#         --start-at state_space_creation `
#         --no-show
#     Ab Filtering:
#         python .\scripts\posthoc_processing\batch_posthoc_processing.py `
#         "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter" `
#         --output-root "C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\tests_26-04-10_filter_out" `
#         --start-at filtering `
#         --no-show
# """




import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

for p in (REPO_ROOT, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_helpers import (
    PIPELINE_ORDER,
    find_run_dirs,
    _resolve_target_run_dir,
    _get_steps_to_run,
)
from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_cv_acquisition import (
    run_cv_acquisition_for_run,
)
from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_ball_detection import (
    run_ball_detection_for_run,
)
from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_state_space_creation import (
    create_extended_unfiltered_state_space_for_run,
)
from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_filter_kf_savgol import (
    # filter_state_space_csv,
    # plot_filter_results,
    run_filtering_for_run,
)


def _default_repo_root_from_file() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Wasserfall-Batch für Posthoc-Processing.\n"
            "Startet an einer gewählten Stufe und führt alle fachlich "
            "nachgelagerten Stufen automatisch ebenfalls aus."
        )
    )

    parser.add_argument(
        "root",
        type=Path,
        help=r'Pfad zur Session oder direkt zu einem Run, z. B. "D:\data\session_2026-02-12"',
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help=r'Zielordner für die Ergebnisse, z. B. "D:\tests\posthoc_out"',
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_default_repo_root_from_file(),
        help="Root des Repositories foosball-skill-sequencing.",
    )
    parser.add_argument(
        "--cv-acquisition-script",
        type=Path,
        default=Path("scripts/acquisition_run/run_acquisition.py"),
        help="Pfad zu run_acquisition.py relativ zum Repo oder absolut.",
    )
    parser.add_argument(
        "--start-at",
        type=str,
        choices=PIPELINE_ORDER,
        default="cv_acquisition",  # cv_acquisition, ball_detection, state_space_creation, filtering
        help=(
            "Startstufe des Wasserfallmodells. "
            "Alle nachgelagerten Schritte werden automatisch ebenfalls ausgeführt."
        ),
    )
    parser.add_argument(
        "--ball-csv-name",
        type=str,
        default="ball_detection.csv",
        help="Basisname der separaten Ball-CSV. Tatsächlicher Dateiname wird <run-id>_<ball-csv-name>.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="YOLO-Device, z. B. cuda:0 oder cpu.",
    )
    parser.add_argument(
        "--no-cv-plots",
        action="store_true",
        help="Beim CV-Acquisition-Aufruf zusätzlich --no-plot setzen.",
    )
    parser.add_argument(
        "--kalman-eta",
        type=float,
        default=10000.0,
        help="Kalman eta für den Filter-Schritt.",
    )
    parser.add_argument(
        "--kalman-var",
        type=float,
        default=0.01,
        help="Kalman var für den Filter-Schritt.",
    )
    parser.add_argument(
        "--savgol-window-length",
        type=int,
        default=21,
        help="Savitzky-Golay window length.",
    )
    parser.add_argument(
        "--savgol-polyorder",
        type=int,
        default=3,
        help="Savitzky-Golay polyorder.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=False,
        help="Plots interaktiv anzeigen",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Bei erstem Fehler abbrechen.",
    )

    args = parser.parse_args()

    input_root = args.root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    repo_root = args.repo_root.expanduser().resolve()

    cv_acquisition_script = args.cv_acquisition_script
    if not cv_acquisition_script.is_absolute():
        cv_acquisition_script = (repo_root / cv_acquisition_script).resolve()

    if not repo_root.exists():
        print(f"ERROR: repo_root not found: {repo_root}", file=sys.stderr, flush=True)
        return 1

    steps_to_run = _get_steps_to_run(args.start_at)

    try:
        run_dirs = find_run_dirs(input_root)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr, flush=True)
        return 1

    if not run_dirs:
        print(f"No run directories found under: {input_root}", flush=True)
        return 0

    print(f"Found {len(run_dirs)} run directories under: {input_root}", flush=True)
    print(f"Pipeline start: {args.start_at}", flush=True)
    print(f"Steps to run  : {steps_to_run}\n", flush=True)

    failed_runs: list[Path] = []

    for idx, run_dir in enumerate(run_dirs, start=1):
        target_run_dir = _resolve_target_run_dir(
            input_root=input_root,
            output_root=output_root,
            run_dir=run_dir,
        )

        rel_display = run_dir if input_root == run_dir else run_dir.relative_to(input_root)

        print("\n" + "=" * 100, flush=True)
        print(f"[RUN {idx}/{len(run_dirs)}] {rel_display}", flush=True)
        print(f"Input : {run_dir}", flush=True)
        print(f"Output: {target_run_dir}", flush=True)
        print("=" * 100, flush=True)

        try:
            target_run_dir.mkdir(parents=True, exist_ok=True)

            # 1) CV acquisition
            if "cv_acquisition" in steps_to_run:
                print("  -> starte CV acquisition", flush=True)
                run_cv_acquisition_for_run(
                    repo_root=repo_root,
                    run_dir=run_dir,
                    target_run_dir=target_run_dir,
                    run_script=cv_acquisition_script,
                    no_plots=bool(args.no_cv_plots),
                )
                print("  -> CV acquisition abgeschlossen", flush=True)

            # 2) Ball detection
            if "ball_detection" in steps_to_run:
                ball_csv_path = target_run_dir / f"{run_dir.name}_{args.ball_csv_name}"
                run_ball_detection_for_run(
                    repo_root=repo_root,
                    run_dir=run_dir,
                    output_csv=ball_csv_path,
                    device=str(args.device),
                )

            # 3) State space creation
            if "state_space_creation" in steps_to_run:
                extended_csv = create_extended_unfiltered_state_space_for_run(
                    repo_root=repo_root,
                    run_dir=run_dir,
                    ball_csv_name=args.ball_csv_name,
                    output_dir=target_run_dir,
                )
                print(f"  -> EXTENDED state-space CSV erstellt: {extended_csv}", flush=True)
            else:
                extended_csv = target_run_dir / f"{run_dir.name}_state_space_EXTENDED_UNFILTERED.csv"

            # 4) Filtering
            if "filtering" in steps_to_run:
                if not extended_csv.exists():
                    raise FileNotFoundError(
                        f"EXTENDED state-space CSV not found for filtering: {extended_csv}"
                    )

                filtered_csv, plot_paths = run_filtering_for_run(
                    input_csv=extended_csv,
                    kalman_eta=float(args.kalman_eta),
                    kalman_var=float(args.kalman_var),
                    savgol_window_length=int(args.savgol_window_length),
                    savgol_polyorder=int(args.savgol_polyorder),
                    no_show=not bool(args.show),
                )
                print(f"  -> FILTERED state-space CSV erstellt: {filtered_csv}", flush=True)
                for p in plot_paths:
                    print(f"  -> Plot gespeichert: {p}", flush=True)

            print(f"[DONE {idx}/{len(run_dirs)}] {rel_display}", flush=True)

        except Exception as e:
            failed_runs.append(run_dir)
            print(f"\n[FAIL {idx}/{len(run_dirs)}] {rel_display}", file=sys.stderr, flush=True)
            print(f"ERROR while processing {run_dir}: {e}\n", file=sys.stderr, flush=True)
            if args.stop_on_error:
                break

    print("\n" + "=" * 100, flush=True)
    print("SUMMARY", flush=True)
    print("=" * 100, flush=True)
    print(f"Total runs found:   {len(run_dirs)}", flush=True)
    print(f"Failed runs:        {len(failed_runs)}", flush=True)
    print(f"Succeeded runs:     {len(run_dirs) - len(failed_runs)}", flush=True)

    if failed_runs:
        print("\nFailed:", flush=True)
        for p in failed_runs:
            print(f"  - {p}", flush=True)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())



# """
# 1. "batch_process_runs_transl-rot_RUN_ACQUISITION.py" ausführen, also CV-legacy und YOLO ausführen
# 2. state_space_creation.py ausführen
#     from scripts.posthoc_processing.create_extended_unfiltered_state_space_for_batch import (
#     create_extended_unfiltered_state_space_for_run,
# )
#
#
# HIER ALLES GESCHLOSSEN AUSFÜHREN!!
# """
#
# import argparse
# import subprocess
# import sys
# import cv2  # type: ignore
# from pathlib import Path
#
# REPO_ROOT = Path(__file__).resolve().parents[2]
# SRC_ROOT = REPO_ROOT / "src"
#
# for p in (REPO_ROOT, SRC_ROOT):
#     if str(p) not in sys.path:
#         sys.path.insert(0, str(p))
#
# from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_ball_detection import (
#     run_ball_detection_for_run,
# )
# from scripts.posthoc_processing.subcat_batch_processes.run_posthoc_state_space_creation import (
#     create_extended_unfiltered_state_space_for_run,
# )
#
# # ----------------------------------------------------------------------
# # Generic helpers
# # -----------------------------------------------------------------------------
# def find_run_dirs(root: Path) -> list[Path]:
#     """
#     Erwartete Eingabestruktur:
#
#         <root>/
#             skill_001/
#                 <run_id>/
#             skill_002/
#                 <run_id>/
#             ...
#
#     Alle direkten Unterordner der skill_* Ordner werden als Runs interpretiert.
#     """
#     run_dirs: list[Path] = []
#
#     if not root.exists():
#         raise FileNotFoundError(f"Root path does not exist: {root}")
#     if not root.is_dir():
#         raise NotADirectoryError(f"Root path is not a directory: {root}")
#
#     for skill_dir in sorted(root.glob("skill_*")):
#         if not skill_dir.is_dir():
#             continue
#         skill_run_dirs = sorted(p for p in skill_dir.iterdir() if p.is_dir())
#         run_dirs.extend(skill_run_dirs)
#
#     return run_dirs
#
# # ----------------------------------------------------------------------
# # MAIN
# # -----------------------------------------------------------------------------
#
# def main() -> int:
#     parser = argparse.ArgumentParser(
#         description=(
#             "Batch: bestehendes Legacy-CV weiterverwenden, zusätzlich separate YOLO-Ball-CSV pro Run schreiben "
#             "und Ergebnisse in frei wählbaren Zielordner spiegeln."
#         )
#     )
#     parser.add_argument(
#         "root",
#         type=Path,
#         # required=True,
#         help=r'Pfad zur Session, z.B. "D:\data-backup\raw\session_2026-02-12"',
#     )
#     parser.add_argument(
#         "--output-root",
#         type=Path,
#         required=True,
#         help=r'Zielordner für die exportierten Ergebnisse, z.B. "D:\tests\cv_results"',
#     )
#     parser.add_argument(
#         "--repo-root",
#         type=Path,
#         default=REPO_ROOT,
#         help="Root des Repositories foosball-skill-sequencing.",
#     )
#     parser.add_argument(
#         "--run-script",
#         type=Path,
#         default=Path("scripts/acquisition_run/run_acquisition.py"),
#         help="Pfad zu run_acquisition.py relativ zum Repo oder absolut.",
#     )
#     parser.add_argument(
#         "--legacy-source-root",
#         type=Path,
#         default=None,
#         help=(
#             "Optional: expliziter Ordner, in dem der bestehende Legacy-CV seine derived-Ergebnisse ablegt. "
#             "Wenn gesetzt, wird pro Run <legacy-source-root>/<skill>/<run> nach output-root kopiert."
#         ),
#     )
#     parser.add_argument(
#         "--ball-csv-name",
#         type=str,
#         default="ball_detection.csv",
#         help="Dateiname der separaten Ball-CSV im Zielordner.",
#     )
#     parser.add_argument(
#         "--device",
#         type=str,
#         default="cuda:0",
#         help="YOLO-Device, z.B. cuda:0 oder cpu.",
#     )
#     parser.add_argument(
#         "--skip-legacy",
#         action="store_true",
#         help="Legacy-CV nicht erneut ausführen; nur Ball-CSV ergänzen und ggf. vorhandene Legacy-Ergebnisse kopieren.",
#     )
#     parser.add_argument(
#         "--no-legacy-plots",
#         action="store_true",
#         help="Beim Legacy-Aufruf zusätzlich --no-plot setzen.",
#     )
#     parser.add_argument(
#         "--stop-on-error",
#         action="store_true",
#         help="Bei erstem Fehler abbrechen.",
#     )
#     args = parser.parse_args()
#
#     input_root = args.root.expanduser().resolve()
#     output_root = args.output_root.expanduser().resolve()
#     repo_root = args.repo_root.expanduser().resolve()
#
#     run_script = args.run_script
#     if not run_script.is_absolute():
#         run_script = (repo_root / run_script).resolve()
#
#     legacy_source_root = args.legacy_source_root.expanduser().resolve() if args.legacy_source_root is not None else None
#
#     if not repo_root.exists():
#         print(f"ERROR: repo_root not found: {repo_root}", file=sys.stderr, flush=True)
#         return 1
#     if not run_script.exists():
#         print(f"ERROR: run script not found: {run_script}", file=sys.stderr, flush=True)
#         return 1
#
#     try:
#         run_dirs = find_run_dirs(input_root)
#     except Exception as e:
#         print(f"ERROR: {e}", file=sys.stderr, flush=True)
#         return 1
#
#     if not run_dirs:
#         print(f"No run directories found under: {input_root}", flush=True)
#         return 0
#
#     print(f"Found {len(run_dirs)} run directories under: {input_root}\n", flush=True)
#
#     failed_runs: list[Path] = []
#
#     for idx, run_dir in enumerate(run_dirs, start=1):
#         rel = run_dir.relative_to(input_root)
#         target_run_dir = output_root / rel
#
#         print("\n" + "=" * 100, flush=True)
#         print(f"[RUN {idx}/{len(run_dirs)}] {rel}", flush=True)
#         print(f"Input : {run_dir}", flush=True)
#         print(f"Output: {target_run_dir}", flush=True)
#         print("=" * 100, flush=True)
#
#         try:
#             # 1) Legacy-CV direkt in target_run_dir schreiben
#             if not args.skip_legacy:
#                 print("  -> starte Legacy-CV", flush=True)
#                 cmd = [
#                     sys.executable,
#                     str(run_script),
#                     "--process-existing",
#                     str(run_dir),
#                     "--output-dir",
#                     str(target_run_dir),
#                 ]
#                 if args.no_legacy_plots:
#                     cmd.append("--no-plot")
#
#                 result = subprocess.run(cmd, cwd=str(repo_root))
#                 if result.returncode != 0:
#                     raise RuntimeError(f"Legacy processing failed with return code {result.returncode}")
#                 print("  -> Legacy-CV abgeschlossen", flush=True)
#             else:
#                 print("  -> Legacy-CV übersprungen (--skip-legacy)", flush=True)
#
#             # 2) Separate Ball-CSV zusätzlich in denselben Zielordner schreiben
#             ball_csv_path = target_run_dir / f"{run_dir.name}_{args.ball_csv_name}"
#             run_ball_detection_for_run(
#                 repo_root=repo_root,
#                 run_dir=run_dir,
#                 output_csv=ball_csv_path,
#                 device=str(args.device),
#             )
#
#             # 3) EXTENDED state-space erzeugen
#             extended_csv = create_extended_unfiltered_state_space_for_run(
#                 repo_root=repo_root,
#                 run_dir=run_dir,
#                 ball_csv_name=args.ball_csv_name,
#                 output_dir=target_run_dir,
#             )
#             print(f"  -> EXTENDED state-space CSV erstellt: {extended_csv}", flush=True)
#
#             print(f"[DONE {idx}/{len(run_dirs)}] {rel}", flush=True)
#
#         except Exception as e:
#             failed_runs.append(run_dir)
#             print(f"\n[FAIL {idx}/{len(run_dirs)}] {rel}", file=sys.stderr, flush=True)
#             print(f"ERROR while processing {run_dir}: {e}\n", file=sys.stderr, flush=True)
#             if args.stop_on_error:
#                 break
#
#     print("\n" + "=" * 100, flush=True)
#     print("SUMMARY", flush=True)
#     print("=" * 100, flush=True)
#     print(f"Total runs found:   {len(run_dirs)}", flush=True)
#     print(f"Failed runs:        {len(failed_runs)}", flush=True)
#     print(f"Succeeded runs:     {len(run_dirs) - len(failed_runs)}", flush=True)
#
#     if failed_runs:
#         print("\nFailed:", flush=True)
#         for p in failed_runs:
#             print(f"  - {p}", flush=True)
#         return 1
#
#     return 0
#
#
# if __name__ == "__main__":
#     raise SystemExit(main())
