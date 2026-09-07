from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np


# =============================================================================
# Defaults
# =============================================================================

DEFAULT_FPS = 250.0

SKILL_IDS = [
    "skill_005",
    "skill_006",
    "skill_007",
    "skill_008",
    "skill_009",
    "skill_010",
    "skill_011",
    "skill_012",
    "skill_013",
    "skill_015",
]


# =============================================================================
# Helpers
# =============================================================================


# =============================================================================
# Multiple skill conversion
# =============================================================================


def convert_skills(
    source_root: Path,
    target_root: Path,
    skill_ids: list[str],
    fps: float,
    mode: str,
    overwrite: bool,
) -> None:
    """
    Convert several skills automatically.

    Expected source structure:

        source_root/
            skill_001/
            skill_002/
            skill_003/
            ...

    Output structure:

        target_root/
            skill_001/
                se-01_run_....mp4
                ...
            skill_002/
                ...
    """

    print()
    print("=" * 80)
    print("STARTE VIDEOERSTELLUNG")
    print(f"Source root: {source_root}")
    print(f"Target root: {target_root}")
    print(f"Skills:      {skill_ids}")
    print("=" * 80)

    successful = []
    failed = []

    for skill_index, skill_id in enumerate(
        skill_ids,
        start=1,
    ):

        print()
        print("#" * 80)
        print(
            f"SKILL [{skill_index}/{len(skill_ids)}]: "
            f"{skill_id}"
        )
        print("#" * 80)

        skill_path = (
            source_root
            / skill_id
        )

        target_path = (
            target_root
            / skill_id
        )

        try:

            convert_skill(
                skill_path=
                    skill_path,

                target_path=
                    target_path,

                fps=
                    fps,

                mode=
                    mode,

                overwrite=
                    overwrite,
            )

            successful.append(
                skill_id
            )

        except Exception as exc:

            print()
            print(
                f"FEHLER bei {skill_id}:"
            )
            print(
                exc
            )

            failed.append(
                skill_id
            )

            # Nicht komplett abbrechen:
            # nächster Skill wird weiter verarbeitet.
            continue

    print()
    print("=" * 80)
    print("GESAMTAUSWERTUNG")
    print("=" * 80)

    print(
        f"Erfolgreich: {len(successful)}"
    )

    for skill_id in successful:
        print(
            f"  ✓ {skill_id}"
        )

    print(
        f"Fehler:      {len(failed)}"
    )

    for skill_id in failed:
        print(
            f"  ✗ {skill_id}"
        )

    print("=" * 80)

def natural_sort_key(path: Path) -> list:
    """
    Sort paths numerically.

    Example:
        chunk_0002.npy
        chunk_0010.npy
    """

    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(
            r"(\d+)",
            path.name,
        )
    ]


def find_run_directories(
    skill_path: Path,
) -> list[Path]:
    """
    Return all run directories inside one skill directory.

    Expected structure:

        skill_001/
            se-02_run_12-00-00/
                raw_chunks/
            se-02_run_12-01-00/
                raw_chunks/
    """

    runs = []

    for candidate in skill_path.iterdir():

        if not candidate.is_dir():
            continue

        raw_chunks_dir = (
            candidate
            / "raw_chunks"
        )

        if not raw_chunks_dir.is_dir():
            continue

        runs.append(
            candidate
        )

    return sorted(
        runs,
        key=natural_sort_key,
    )


def find_chunks(
    run_path: Path,
) -> list[Path]:

    raw_chunks_dir = (
        run_path
        / "raw_chunks"
    )

    chunks = sorted(
        raw_chunks_dir.glob(
            "chunk_*.npy"
        ),
        key=natural_sort_key,
    )

    if not chunks:

        raise RuntimeError(
            f"Keine chunk_*.npy gefunden in:\n"
            f"{raw_chunks_dir}"
        )

    return chunks


# =============================================================================
# Frame conversion
# =============================================================================


def frame_to_bgr(
    frame: np.ndarray,
    mode: str,
) -> np.ndarray:
    """
    Convert one acquisition frame into BGR for MP4 encoding.

    mode="bayer":
        BayerRG8 acquisition. Uses the Bayer conversion
        currently suitable for the camera data.

    mode="gray":
        Interpret uint8 frame as grayscale and convert
        to 3-channel BGR for VideoWriter.
    """

    if frame.ndim != 2:

        raise ValueError(
            "Expected 2-D uint8 acquisition frame, "
            f"got shape {frame.shape}"
        )

    if frame.dtype != np.uint8:

        raise ValueError(
            "Expected uint8 frame, "
            f"got dtype {frame.dtype}"
        )

    if mode == "bayer":

        # For the current Basler BayerRG8 acquisition.
        #
        # OpenCV's Bayer naming depends on the first
        # pixel interpretation. This is the conversion
        # used for the current dataset.
        return cv2.cvtColor(
            frame,
            cv2.COLOR_BAYER_BG2BGR,
        )

    if mode == "gray":

        return cv2.cvtColor(
            frame,
            cv2.COLOR_GRAY2BGR,
        )

    raise ValueError(
        f"Unknown mode: {mode}"
    )


# =============================================================================
# Run conversion
# =============================================================================


def convert_run(
    run_path: Path,
    output_path: Path,
    fps: float,
    mode: str,
) -> None:

    chunks = find_chunks(
        run_path
    )

    print()
    print(
        f"Run: {run_path.name}"
    )

    print(
        f"Chunks: {len(chunks)}"
    )

    print(
        f"Output: {output_path}"
    )

    # -------------------------------------------------------------------------
    # Inspect first frame to determine video size
    # -------------------------------------------------------------------------

    first_chunk = np.load(
        chunks[0],
        mmap_mode="r",
    )

    if first_chunk.ndim != 3:

        raise ValueError(
            f"Expected chunk shape (N, H, W), "
            f"got {first_chunk.shape} "
            f"in {chunks[0]}"
        )

    if first_chunk.shape[0] == 0:

        raise RuntimeError(
            f"First chunk contains no frames: "
            f"{chunks[0]}"
        )

    first_frame = frame_to_bgr(
        first_chunk[0],
        mode,
    )

    height, width = (
        first_frame.shape[:2]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------------------
    # MP4 writer
    # -------------------------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (
            width,
            height,
        ),
        True,
    )

    if not writer.isOpened():

        raise RuntimeError(
            "VideoWriter konnte nicht geöffnet werden:\n"
            f"{output_path}"
        )

    total_frames = 0

    try:

        for chunk_index, chunk_path in enumerate(
            chunks,
            start=1,
        ):

            print(
                f"  [{chunk_index}/{len(chunks)}] "
                f"{chunk_path.name}"
            )

            # mmap prevents the whole chunk from being copied
            # unnecessarily into additional RAM.
            chunk = np.load(
                chunk_path,
                mmap_mode="r",
            )

            if chunk.ndim != 3:

                raise ValueError(
                    f"Expected chunk shape (N, H, W), "
                    f"got {chunk.shape} "
                    f"in {chunk_path}"
                )

            if (
                chunk.shape[1]
                != height
                or chunk.shape[2]
                != width
            ):

                raise ValueError(
                    "Frame dimensions changed between chunks.\n"
                    f"Expected: {(height, width)}\n"
                    f"Found: {chunk.shape[1:]}\n"
                    f"File: {chunk_path}"
                )

            for frame in chunk:

                frame_bgr = frame_to_bgr(
                    frame,
                    mode,
                )

                writer.write(
                    frame_bgr
                )

                total_frames += 1

    finally:

        writer.release()

    duration_s = (
        total_frames
        / fps
    )

    print(
        f"  Fertig: {total_frames} Frames "
        f"({duration_s:.2f} s)"
    )


# =============================================================================
# Skill conversion
# =============================================================================


def convert_skill(
    skill_path: Path,
    target_path: Path,
    fps: float,
    mode: str,
    overwrite: bool,
) -> None:

    if not skill_path.is_dir():

        raise FileNotFoundError(
            f"Skill-Ordner existiert nicht:\n"
            f"{skill_path}"
        )

    run_paths = find_run_directories(
        skill_path
    )

    if not run_paths:

        raise RuntimeError(
            f"Keine Runs mit raw_chunks gefunden in:\n"
            f"{skill_path}"
        )

    target_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "=" * 80
    )

    print(
        f"Skill:  {skill_path}"
    )

    print(
        f"Target: {target_path}"
    )

    print(
        f"Runs:   {len(run_paths)}"
    )

    print(
        f"FPS:    {fps}"
    )

    print(
        f"Mode:   {mode}"
    )

    print(
        "=" * 80
    )

    converted = 0
    skipped = 0

    for run_index, run_path in enumerate(
        run_paths,
        start=1,
    ):

        output_path = (
            target_path
            / f"{run_path.name}.mp4"
        )

        print()
        print(
            "=" * 80
        )

        print(
            f"[{run_index}/{len(run_paths)}]"
        )

        if (
            output_path.exists()
            and not overwrite
        ):

            print(
                f"Übersprungen, existiert bereits:\n"
                f"{output_path}"
            )

            skipped += 1
            continue

        convert_run(
            run_path=
                run_path,

            output_path=
                output_path,

            fps=
                fps,

            mode=
                mode,
        )

        converted += 1

    print()
    print(
        "=" * 80
    )

    print(
        "FERTIG"
    )

    print(
        f"Erstellt:      {converted}"
    )

    print(
        f"Übersprungen:  {skipped}"
    )

    print(
        "=" * 80
    )


# =============================================================================
# CLI
# =============================================================================
#
#
# def main() -> int:
#
#     parser = argparse.ArgumentParser(
#         description=(
#             "Convert all NumPy raw chunks of every run "
#             "inside one skill directory into MP4 videos."
#         )
#     )
#
#     parser.add_argument(
#         "skill_path",
#         type=Path,
#         help=(
#             "Path to skill directory, e.g. "
#             "demonstration/session-02_2026-08-24/skill_001"
#         ),
#     )
#
#     parser.add_argument(
#         "target_path",
#         type=Path,
#         help=(
#             "Directory in which the MP4 files are created."
#         ),
#     )
#
#     parser.add_argument(
#         "--fps",
#         type=float,
#         default=DEFAULT_FPS,
#         help=(
#             f"Output video FPS. Default: {DEFAULT_FPS}"
#         ),
#     )
#
#     parser.add_argument(
#         "--mode",
#         choices=(
#             "bayer",
#             "gray",
#         ),
#         default="bayer",
#         help=(
#             "Frame conversion. "
#             "'bayer' for current BayerRG8 data, "
#             "'gray' for grayscale output."
#         ),
#     )
#
#     parser.add_argument(
#         "--overwrite",
#         action="store_true",
#         help=(
#             "Overwrite existing MP4 files."
#         ),
#     )
#
#     args = parser.parse_args()
#
#     convert_skill(
#         skill_path=
#             args.skill_path.resolve(),
#
#         target_path=
#             args.target_path.resolve(),
#
#         fps=
#             args.fps,
#
#         mode=
#             args.mode,
#
#         overwrite=
#             args.overwrite,
#     )
#
#     return 0


def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Convert NumPy raw chunks of multiple skills "
            "into one MP4 video per run."
        )
    )

    parser.add_argument(
        "source_root",
        type=Path,
        help=(
            "Directory containing the skill folders, "
            "e.g. demonstration/session-01_2026-08-24"
        ),
    )

    parser.add_argument(
        "target_root",
        type=Path,
        help=(
            "Root directory for generated videos."
        ),
    )

    parser.add_argument(
        "--skills",
        nargs="+",
        required=True,
        help=(
            "Skill IDs to process, e.g. "
            "skill_001 skill_003 skill_007"
        ),
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=(
            f"Output video FPS. Default: {DEFAULT_FPS}"
        ),
    )

    parser.add_argument(
        "--mode",
        choices=(
            "bayer",
            "gray",
        ),
        default="bayer",
        help=(
            "Frame conversion. "
            "'bayer' for BayerRG8 data, "
            "'gray' for grayscale."
        ),
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Overwrite existing MP4 files."
        ),
    )

    args = parser.parse_args()

    convert_skills(
        source_root=
            args.source_root.resolve(),

        target_root=
            args.target_root.resolve(),

        skill_ids=
            args.skills,

        fps=
            args.fps,

        mode=
            args.mode,

        overwrite=
            args.overwrite,
    )

    return 0



if __name__ == "__main__":

    raise SystemExit(
        main()
    )