from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import pandas as pd
import yaml



def load_yaml_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config nicht gefunden: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(f"Unerwartete Struktur in Config: {config_path}")

    return data


def _normalize_bound(value: Any) -> float | int | None:
    """
    Konvertiert YAML-Werte robust:
    - int/float bleiben erhalten
    - 'nan', 'NaN', None -> None
    """
    if value is None:
        return None

    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return int(value)

    if isinstance(value, str):
        value_str = value.strip().lower()
        if value_str in {"nan", "none", ""}:
            return None
        return int(float(value_str))

    raise ValueError(f"Ungültiger Grenzwert in trimming config: {value!r}")

def parse_trim_range(range_value: Any) -> tuple[int, int | None]:
    """
    Erlaubte Formate pro Run:
        [START]
        [START, END]
    wobei END optional fehlen oder null/nan sein darf.
    """
    if not isinstance(range_value, (list, tuple)):
        raise ValueError(
            f"Ungültiges trim range Format: {range_value!r}. "
            "Erwartet wird [START_frame_idx] oder [START_frame_idx, END_frame_idx]."
        )

    if len(range_value) == 1:
        start = _normalize_bound(range_value[0])
        end = None
    elif len(range_value) == 2:
        start = _normalize_bound(range_value[0])
        end = _normalize_bound(range_value[1])
    else:
        raise ValueError(
            f"Ungültiges trim range Format: {range_value!r}. "
            "Erwartet wird [START_frame_idx] oder [START_frame_idx, END_frame_idx]."
        )

    if start is None:
        raise ValueError(f"START_frame_idx darf nicht None/nan sein: {range_value!r}")

    if end is not None and end < start:
        raise ValueError(
            f"END_frame_idx ({end}) ist kleiner als START_frame_idx ({start})."
        )

    return start, end

def trim_dataframe(df: pd.DataFrame, start_frame_idx: int, end_frame_idx: int | None) -> pd.DataFrame:
    if "frame_idx" not in df.columns:
        raise KeyError("Die Eingabe-CSV enthält keine Spalte 'frame_idx'.")

    mask = df["frame_idx"] >= start_frame_idx
    if end_frame_idx is not None:
        mask &= df["frame_idx"] <= end_frame_idx

    trimmed_df = df.loc[mask].copy()
    return trimmed_df


def process_run(
    skill_dir: Path,
    output_skill_dir: Path,
    run_id: str,
    trim_range: Any,
) -> None:
    start_frame_idx, end_frame_idx = parse_trim_range(trim_range)

    input_csv = skill_dir / run_id / f"{run_id}_state_space_FILTERED.csv"
    if not input_csv.exists():
        raise FileNotFoundError(f"Eingabe-CSV nicht gefunden: {input_csv}")

    df = pd.read_csv(input_csv)
    trimmed_df = trim_dataframe(df=df, start_frame_idx=start_frame_idx, end_frame_idx=end_frame_idx)

    if trimmed_df.empty:
        raise ValueError(
            f"Trim-Ergebnis ist leer für run_id='{run_id}' "
            f"mit Bereich [{start_frame_idx}, {end_frame_idx}]."
        )

    output_skill_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_skill_dir / f"{run_id}_trimmed.csv"
    trimmed_df.to_csv(output_csv, index=False)

    print(
        f"[OK] {skill_dir.name} / {run_id}: "
        f"{len(df)} -> {len(trimmed_df)} Zeilen "
        f"-> {output_csv}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Trimmt pro Skill und Run die *_state_space_FILTERED.csv anhand der "
            "Frame-Bereiche aus configs/posthoc_processing/trimming.yaml."
        )
    )
    parser.add_argument(
        "input_root",
        type=Path,
        help="Pfad zu dem Ordner, in dem die verarbeiteten Skill-Ordner liegen.",
    )
    parser.add_argument(
        "output_root",
        type=Path,
        help="Pfad zu dem Ordner, in dem die getrimmten CSVs abgelegt werden sollen.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Optionaler Pfad zur trimming.yaml. "
            "Default: <repo-root>/configs/posthoc_processing/trimming.yaml"
        ),
    )
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    config_path = args.config.resolve() if args.config is not None else Path(__file__).resolve().parents[2] / "configs" / "posthoc_processing" / "trimming.yaml"

    if not input_root.exists():
        raise FileNotFoundError(f"Input-Root nicht gefunden: {input_root}")

    trim_config = load_yaml_config(config_path)

    for skill_id, runs in trim_config.items():
        if not isinstance(runs, dict):
            raise ValueError(
                f"Ungültige Struktur für skill '{skill_id}' in {config_path}. "
                "Erwartet wird ein Dict aus run_id -> [start, end]."
            )

        skill_dir = input_root / skill_id
        if not skill_dir.exists():
            print(f"[WARN] Skill-Ordner nicht gefunden, übersprungen: {skill_dir}")
            continue

        output_skill_dir = output_root / skill_id

        for run_id, trim_range in runs.items():
            try:
                process_run(
                    skill_dir=skill_dir,
                    output_skill_dir=output_skill_dir,
                    run_id=run_id,
                    trim_range=trim_range,
                )
            except Exception as exc:
                print(f"[ERROR] {skill_id} / {run_id}: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())