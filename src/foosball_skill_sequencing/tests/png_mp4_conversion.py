from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


# ============================================================
# KONFIGURATION
# ============================================================
# ROOT = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen")   # z. B. data/video_gen
ROOT = Path(r"D:\data-backup_Kopie\raw\session_2026-02-12")   # z. B. data/video_gen
# SKILLS = ["skill_004", "skill_007", "skill_009", "skill_024", "skill_025", "skill_027"]
SKILLS = ["skill_001", "skill_002", "skill_005", "skill_006", "skill_010", "skill_018", "skill_019", "skill_021", "skill_023", "skill_026"] #, "skill_025", "skill_027"]

# Name des Unterordners, in dem die .npy-Chunks pro Run liegen
# Beispiel: .../skill_006/<run_id>/raw_frames_npy
NPY_CHUNK_DIRNAME = "raw_chunks"

# Ausgabeordner für PNGs und MP4
PNG_DIRNAME = "png_frames"
VIDEO_DIRNAME = "videos"
VIDEO_OUTPUT_ROOT = Path(r"D:\data-backup_Kopie\videos")

FPS = 250
VIDEO_CODEC = "mp4v"   # alternativ z. B. "avc1"

# Falls die Bilder aus Mono-Daten bestehen:
IS_GRAYSCALE = True

# PNG-Dateinamen
PNG_NAME_TEMPLATE = "{skill}_{run_id}_frame_{frame_idx:06d}.png"


# ============================================================
# HILFSFUNKTIONEN
# ============================================================
def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    """
    Bringt ein Array robust in uint8-Format.
    Erwartet typischerweise bereits uint8-Daten, kann aber auch
    float/int-Daten sinnvoll normieren.
    """
    if arr.dtype == np.uint8:
        return arr

    arr = np.asarray(arr)

    if np.issubdtype(arr.dtype, np.floating):
        arr_min = np.nanmin(arr)
        arr_max = np.nanmax(arr)
        if arr_max <= 1.0 and arr_min >= 0.0:
            arr = arr * 255.0
        else:
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min) * 255.0
            else:
                arr = np.zeros_like(arr)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def extract_frames_from_chunk(chunk: np.ndarray) -> np.ndarray:
    """
    Vereinheitlicht mögliche Chunk-Formate.

    Erwartete typische Formen:
    - (N, H, W)            -> Graustufen-Frames
    - (N, H, W, 3)         -> RGB/BGR-Frames
    - (H, W)               -> einzelnes Frame
    - (H, W, 3)            -> einzelnes Farbbild

    Rückgabe immer als:
    - (N, H, W) oder
    - (N, H, W, 3)
    """
    chunk = np.asarray(chunk)

    if chunk.ndim == 2:
        return chunk[None, ...]  # einzelnes Graubild

    if chunk.ndim == 3:
        # Entweder (N,H,W) oder (H,W,C)
        if chunk.shape[-1] in (3, 4):
            return chunk[None, ...]  # einzelnes Farbbild
        return chunk  # (N,H,W)

    if chunk.ndim == 4:
        return chunk  # (N,H,W,C)

    raise ValueError(f"Unerwartete Chunk-Form: {chunk.shape}")


def iter_npy_files_sorted(folder: Path) -> Iterable[Path]:
    """
    Sortiert .npy-Dateien numerisch/lexikografisch.
    """
    return sorted(folder.glob("*.npy"))


def save_png_frames_from_chunks(
    npy_dir: Path,
    png_dir: Path,
    skill: str,
    run_id: str,
) -> list[Path]:
    """
    Liest alle .npy-Chunks eines Runs, extrahiert Frames und speichert sie als PNG.
    Gibt die Liste der erzeugten PNG-Pfade zurück.
    """
    png_dir.mkdir(parents=True, exist_ok=True)

    png_paths: list[Path] = []
    frame_counter = 0

    npy_files = list(iter_npy_files_sorted(npy_dir))
    if not npy_files:
        print(f"[WARN] Keine .npy-Dateien gefunden in: {npy_dir}")
        return png_paths

    for npy_file in npy_files:
        chunk = np.load(npy_file, allow_pickle=False)
        frames = extract_frames_from_chunk(chunk)

        for frame in frames:
            frame_u8 = normalize_to_uint8(frame)

            if frame_u8.ndim == 2:
                out_frame = frame_u8
            elif frame_u8.ndim == 3:
                if frame_u8.shape[-1] == 4:
                    out_frame = frame_u8[:, :, :3]
                else:
                    out_frame = frame_u8
            else:
                raise ValueError(f"Unerwartete Frame-Form: {frame_u8.shape}")

            png_name = PNG_NAME_TEMPLATE.format(
                skill=skill,
                run_id=run_id,
                frame_idx=frame_counter,
            )
            png_path = png_dir / png_name

            success = cv2.imwrite(str(png_path), out_frame)
            if not success:
                raise RuntimeError(f"PNG konnte nicht geschrieben werden: {png_path}")

            png_paths.append(png_path)
            frame_counter += 1

    return png_paths


def create_mp4_from_pngs(
    png_paths: list[Path],
    video_path: Path,
    fps: int = 250,
    grayscale: bool = True,
) -> None:
    """
    Baut aus einer Liste von PNGs ein MP4.
    """
    if not png_paths:
        print(f"[WARN] Keine PNGs für Video vorhanden: {video_path}")
        return

    first = cv2.imread(
        str(png_paths[0]),
        cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    )
    if first is None:
        raise RuntimeError(f"Erstes PNG konnte nicht gelesen werden: {png_paths[0]}")

    height, width = first.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        fps,
        (width, height),
        isColor=not grayscale
    )

    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter konnte nicht geöffnet werden: {video_path}")

    try:
        for png_path in png_paths:
            frame = cv2.imread(
                str(png_path),
                cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
            )
            if frame is None:
                print(f"[WARN] PNG übersprungen (nicht lesbar): {png_path}")
                continue

            if grayscale:
                writer.write(frame)
            else:
                writer.write(frame)
    finally:
        writer.release()

def create_mp4_directly_from_chunks(
    npy_dir: Path,
    video_path: Path,
    fps: int = 250,
    grayscale: bool = True,
) -> int:
    """
    Liest alle .npy-Chunks eines Runs und schreibt die Frames direkt in ein MP4,
    ohne PNG-Zwischenspeicherung.

    Rückgabe:
        Anzahl der geschriebenen Frames
    """
    npy_files = list(iter_npy_files_sorted(npy_dir))
    if not npy_files:
        print(f"[WARN] Keine .npy-Dateien gefunden in: {npy_dir}")
        return 0

    writer = None
    written_frames = 0

    try:
        for npy_file in npy_files:
            chunk = np.load(npy_file, allow_pickle=False)
            frames = extract_frames_from_chunk(chunk)

            for frame in frames:
                frame_u8 = normalize_to_uint8(frame)

                if frame_u8.ndim == 2:
                    out_frame = frame_u8

                elif frame_u8.ndim == 3:
                    if frame_u8.shape[-1] == 4:
                        out_frame = frame_u8[:, :, :3]
                    else:
                        out_frame = frame_u8
                else:
                    raise ValueError(f"Unerwartete Frame-Form: {frame_u8.shape}")

                if writer is None:
                    height, width = out_frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
                    writer = cv2.VideoWriter(
                        str(video_path),
                        fourcc,
                        fps,
                        (width, height),
                        isColor=not grayscale,
                    )

                    if not writer.isOpened():
                        raise RuntimeError(f"VideoWriter konnte nicht geöffnet werden: {video_path}")

                # OpenCV erwartet bei isColor=False ein 2D-Array
                # und bei isColor=True ein 3D-Array mit 3 Kanälen.
                if grayscale:
                    if out_frame.ndim == 3:
                        out_frame = cv2.cvtColor(out_frame, cv2.COLOR_BGR2GRAY)
                else:
                    if out_frame.ndim == 2:
                        out_frame = cv2.cvtColor(out_frame, cv2.COLOR_GRAY2BGR)

                writer.write(out_frame)
                written_frames += 1

    finally:
        if writer is not None:
            writer.release()

    return written_frames

# ============================================================
# HAUPTLOGIK
# ============================================================
def main() -> None:
    VIDEO_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for skill in SKILLS:
        skill_dir = ROOT / skill

        if not skill_dir.exists():
            print(f"[WARN] Skill-Ordner nicht gefunden: {skill_dir}")
            continue

        run_dirs = sorted([p for p in skill_dir.iterdir() if p.is_dir()])

        if not run_dirs:
            print(f"[WARN] Keine Run-Ordner gefunden in: {skill_dir}")
            continue

        for run_dir in run_dirs:
            run_id = run_dir.name
            npy_dir = run_dir / NPY_CHUNK_DIRNAME

            if not npy_dir.exists():
                print(f"[WARN] NPY-Chunk-Ordner fehlt: {npy_dir}")
                continue

            video_path = VIDEO_OUTPUT_ROOT / f"{skill}_{run_id}.mp4"

            print(f"\n[INFO] Verarbeite {skill} / {run_id}")

            num_frames = create_mp4_directly_from_chunks(
                npy_dir=npy_dir,
                video_path=video_path,
                fps=FPS,
                grayscale=IS_GRAYSCALE,
            )

            print(f"[INFO] {num_frames} Frames direkt ins Video geschrieben")
            print(f"[INFO] Video geschrieben: {video_path}")

    print("\nFertig.")

#
#
# def main() -> None:
#     for skill in SKILLS:
#         skill_dir = ROOT / skill
#
#         if not skill_dir.exists():
#             print(f"[WARN] Skill-Ordner nicht gefunden: {skill_dir}")
#             continue
#
#         run_dirs = sorted([p for p in skill_dir.iterdir() if p.is_dir()])
#
#         if not run_dirs:
#             print(f"[WARN] Keine Run-Ordner gefunden in: {skill_dir}")
#             continue
#
#         for run_dir in run_dirs:
#             run_id = run_dir.name
#             npy_dir = run_dir / NPY_CHUNK_DIRNAME
#
#             if not npy_dir.exists():
#                 print(f"[WARN] NPY-Chunk-Ordner fehlt: {npy_dir}")
#                 continue
#
#             # png_dir = run_dir / PNG_DIRNAME
#             # video_dir = run_dir / VIDEO_DIRNAME
#             # video_dir.mkdir(parents=True, exist_ok=True)
#             #
#             # video_path = video_dir / f"{skill}_{run_id}.mp4"
#
#             skill_video_dir = VIDEO_OUTPUT_ROOT / skill
#             skill_video_dir.mkdir(parents=True, exist_ok=True)
#             video_path = skill_video_dir / f"{skill}_{run_id}.mp4"
#
#             print(f"\n[INFO] Verarbeite {skill} / {run_id}")
#
#             # video_dir = run_dir / VIDEO_DIRNAME
#             # video_dir.mkdir(parents=True, exist_ok=True)
#             #
#             # video_path = video_dir / f"{skill}_{run_id}.mp4"
#             VIDEO_OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
#             video_path = VIDEO_OUTPUT_ROOT / f"{skill}_{run_id}.mp4"
#
#             print(f"\n[INFO] Verarbeite {skill} / {run_id}")
#
#             num_frames = create_mp4_directly_from_chunks(
#                 npy_dir=npy_dir,
#                 video_path=video_path,
#                 fps=FPS,
#                 grayscale=IS_GRAYSCALE,
#             )
#
#             print(f"[INFO] {num_frames} Frames direkt ins Video geschrieben")
#             print(f"[INFO] Video geschrieben: {video_path}")
#
#             # png_paths = save_png_frames_from_chunks(
#             #     npy_dir=npy_dir,
#             #     png_dir=png_dir,
#             #     skill=skill,
#             #     run_id=run_id,
#             # )
#             #
#             # print(f"[INFO] {len(png_paths)} PNGs geschrieben nach: {png_dir}")
#             #
#             # create_mp4_from_pngs(
#             #     png_paths=png_paths,
#             #     video_path=video_path,
#             #     fps=FPS,
#             #     grayscale=IS_GRAYSCALE,
#             # )
#             #
#             # print(f"[INFO] Video geschrieben: {video_path}")
#
#     print("\nFertig.")
#

if __name__ == "__main__":
    main()