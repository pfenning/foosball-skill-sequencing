import argparse
import subprocess
import sys
from pathlib import Path


def find_run_dirs(root: Path) -> list[Path]:
    """
    Erwartete Struktur, aber mit variabler Anzahl an Runs pro Skill:

        <root>/
            skill_001/
                2026-02-12_16-56-59/
                2026-02-12_17-10-11/
            skill_002/
                2026-02-12_18-00-00/
            ...

    Es werden alle direkten Unterordner jedes skill_* Ordners als Run-Ordner behandelt.
    """
    run_dirs: list[Path] = []

    if not root.exists():
        raise FileNotFoundError(f"Root path does not exist: {root}")

    if not root.is_dir():
        raise NotADirectoryError(f"Root path is not a directory: {root}")

    for skill_dir in sorted(root.glob("skill_*")):
        if not skill_dir.is_dir():
            continue

        skill_run_dirs = sorted(p for p in skill_dir.iterdir() if p.is_dir())
        run_dirs.extend(skill_run_dirs)

    return run_dirs


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch process all run directories below a given session root."
    )
    parser.add_argument(
        "root",
        type=Path,
        help=r'Path to the session directory, e.g. "D:\data-backup_Kopie\raw\session_2026-02-12"',
    )
    parser.add_argument(
        "--run-script",
        type=Path,
        default=Path(r".\scripts\run_acquisition.py"),
        help=r'Path to run_acquisition.py (default: .\scripts\run_acquisition.py)',
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if one run fails.",
    )
    args = parser.parse_args()

    root = args.root.resolve()
    run_script = args.run_script.resolve()

    if not run_script.exists():
        print(f"ERROR: run script not found: {run_script}", file=sys.stderr)
        return 1

    try:
        run_dirs = find_run_dirs(root)
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if not run_dirs:
        print(f"No run directories found under: {root}")
        return 0

    print(f"Found {len(run_dirs)} run directories under: {root}\n")

    failed_runs: list[Path] = []

    for idx, run_dir in enumerate(run_dirs, start=1):
        rel = run_dir.relative_to(root)

        print("=" * 90)
        print(f"[{idx}/{len(run_dirs)}] Processing: {rel}")
        print("=" * 90)

        cmd = [
            sys.executable,
            str(run_script),
            "--process-existing",
            str(run_dir),
        ]

        result = subprocess.run(cmd)

        if result.returncode != 0:
            failed_runs.append(run_dir)
            print(f"\nERROR: processing failed for {run_dir}\n")
            if args.stop_on_error:
                break

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    print(f"Total runs found:   {len(run_dirs)}")
    print(f"Failed runs:        {len(failed_runs)}")
    print(f"Succeeded runs:     {len(run_dirs) - len(failed_runs)}")

    if failed_runs:
        print("\nFailed:")
        for p in failed_runs:
            print(f"  - {p}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())