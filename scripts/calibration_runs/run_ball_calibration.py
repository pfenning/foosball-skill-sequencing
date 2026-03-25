from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import pandas as pd
import yaml


DEFAULT_CONFIG_PATH = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\configs\calibration\calib_ball_config.yaml")


def _load_ball_calibration_points(config_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Lädt vier Referenzpunkte aus der YAML und gibt Bild- und Weltpunkte zurück.

    Erwartete Reihenfolge der Eckpunkte:
    top_left, top_right, bottom_right, bottom_left

    Unterstützt sowohl `y:` als auch versehentliches `y_px:` auf Top-Level.
    """
    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    corner_order = ["top_left", "top_right", "bottom_right", "bottom_left"]

    image_points = []
    world_points = []

    for corner in corner_order:
        if corner not in cfg:
            raise KeyError(f"Kalibrierungspunkt '{corner}' fehlt in {config_path}.")

        entry = cfg[corner]
        x_entry = entry.get("x")
        y_entry = entry.get("y") or entry.get("y_px")

        if x_entry is None or y_entry is None:
            raise KeyError(
                f"Für '{corner}' müssen sowohl 'x' als auch 'y' (oder 'y_px') vorhanden sein."
            )

        try:
            x_px = float(x_entry["px"])
            x_world = float(x_entry["world"])
            y_px = float(y_entry["px"])
            y_world = float(y_entry["world"])
        except KeyError as exc:
            raise KeyError(
                f"Fehlender Schlüssel in Kalibrierungspunkt '{corner}': {exc}"
            ) from exc

        image_points.append([x_px, y_px])
        world_points.append([x_world, y_world])

    return np.asarray(image_points, dtype=np.float32), np.asarray(world_points, dtype=np.float32)


"""
    FALSCH
        unbedingt neu schreiben und vorhandene H benutzen!!
        - pointer und vorhandene Daten nutzen!
"""
def load_ball_homography(config_path: Path | str = DEFAULT_CONFIG_PATH) -> np.ndarray:
    """Berechnet die Homographiematrix H aus der YAML-Kalibrierung."""
    image_points, world_points = _load_ball_calibration_points(Path(config_path))
    H = cv2.getPerspectiveTransform(image_points, world_points)
    return H

# """
#     FALSCH
#         soll ja nicht über H direkt berechnet werden, sondern über die Abmessungen und der config extra dafür
# """
# def convert_ball_px_to_mm(
#     ball_x_px: float,
#     ball_y_px: float,
#     config_path: Path | str = DEFAULT_CONFIG_PATH,
#     H: np.ndarray | None = None,
# ) -> Tuple[float, float]:
#     """Rechnet eine einzelne Ballposition von Pixel in Weltkoordinaten [mm] um."""
#     if H is None:
#         H = load_ball_homography(config_path)
#
#     point_px = np.array([[[float(ball_x_px), float(ball_y_px)]]], dtype=np.float32)
#     point_mm = cv2.perspectiveTransform(point_px, H)
#     ball_x_mm, ball_y_mm = point_mm[0, 0]
#     return float(ball_x_mm), float(ball_y_mm)


def create_ball_mm_dataframe(
    input_csv: Path | str,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    sep: str = ",",
    decimal: str = ".",
) -> pd.DataFrame:
    """Lädt die Eingabe-CSV, rechnet den Ball in mm um und gibt die Ziel-CSV-Struktur zurück.

    Erwartete Pflichtspalten in der Eingabe:
    frame_idx, ts, n_ball, n_marker, ball_x_c, ball_y_c, ball_w, ball_h, ball_conf, ball_class_name
    """
    input_csv = Path(input_csv)
    df = pd.read_csv(input_csv, sep=sep, decimal=decimal)

    required_columns = [
        "frame_idx",
        "ts",
        "n_ball",
        "n_marker",
        "ball_x_c",
        "ball_y_c",
        "ball_w",
        "ball_h",
        "ball_conf",
        "ball_class_name",
    ]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Pflichtspalten fehlen in {input_csv}: {missing}")

    # TODO: HIER UNBEDINGT ÄNDERN!
    H = load_ball_homography(config_path)

    # Nur dort transformieren, wo beide Ballkoordinaten vorhanden sind.
    mask = df["ball_x_c"].notna() & df["ball_y_c"].notna()

    ball_x_mm = np.full(len(df), np.nan, dtype=float)
    ball_y_mm = np.full(len(df), np.nan, dtype=float)

    if mask.any():
        points_px = (
            df.loc[mask, ["ball_x_c", "ball_y_c"]]
            .astype(float)
            .to_numpy(dtype=np.float32)
            .reshape(-1, 1, 2)
        )
        points_mm = cv2.perspectiveTransform(points_px, H).reshape(-1, 2)
        ball_x_mm[mask.to_numpy()] = points_mm[:, 0]
        ball_y_mm[mask.to_numpy()] = points_mm[:, 1]

    df_out = pd.DataFrame(
        {
            "frame_idx": df["frame_idx"],
            "ts": df["ts"],
            "n_ball": df["n_ball"],
            "n_marker": df["n_marker"],
            "ball_x_c": df["ball_x_c"],
            "ball_x_mm": ball_x_mm,
            "ball_y_c": df["ball_y_c"],
            "ball_y_mm": ball_y_mm,
            "ball_w": df["ball_w"],
            "ball_h": df["ball_h"],
            "ball_conf": df["ball_conf"],
            "ball_class_name": df["ball_class_name"],
        }
    )

    return df_out


def save_ball_mm_csv(
    input_csv: Path | str,
    output_csv: Path | str,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    sep: str = ",",
    decimal: str = ".",
) -> Path:
    """Erzeugt die Ziel-CSV mit Ballkoordinaten in Pixel und mm und speichert sie ab."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    df_out = create_ball_mm_dataframe(
        input_csv=input_csv,
        config_path=config_path,
        sep=sep,
        decimal=decimal,
    )
    df_out.to_csv(output_csv, index=False, sep=sep, decimal=decimal)
    return output_csv


if __name__ == "__main__":
    # Beispielaufruf:
    # python scripts/run_ball_calibration.py input.csv output.csv
    import argparse

    parser = argparse.ArgumentParser(
        description="Rechnet Ballpositionen aus einer CSV von Pixel in Weltkoordinaten [mm] um."
    )
    parser.add_argument("input_csv", type=Path, help="Pfad zur Eingabe-CSV")
    parser.add_argument("output_csv", type=Path, help="Pfad zur Ausgabe-CSV")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Pfad zur calib_ball_config.yaml",
    )
    parser.add_argument("--sep", type=str, default=",", help="CSV-Trennzeichen")
    parser.add_argument("--decimal", type=str, default=".", help="Dezimaltrennzeichen")

    args = parser.parse_args()

    out_path = save_ball_mm_csv(
        input_csv=args.input_csv,
        output_csv=args.output_csv,
        config_path=args.config,
        sep=args.sep,
        decimal=args.decimal,
    )
    print(f"Kalibrierte CSV gespeichert unter: {out_path}")
