"""
Validate one raw camera acquisition run.

Expected structure
------------------
<run_dir>/
├── raw_chunks/
│   ├── chunk_0000.npy
│   ├── chunk_0001.npy
│   └── ...
└── frames.csv

The validation is read-only.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# =============================================================================
# Validation result
# =============================================================================

@dataclass
class ValidationResult:
    """Collect validation messages and overall run validity."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors

    def error(self, message: str) -> None:
        self.errors.append(message)

    def warning(self, message: str) -> None:
        self.warnings.append(message)


# =============================================================================
# CSV loading
# =============================================================================

REQUIRED_COLUMNS = {
    "frame_idx",
    "chunk_id",
    "index_in_chunk",
    "ts_cam_ns",
    "ts_host_receive_s",
    "delta_cam_ns",
    "delta_host_s",
    "host_proc_s",
    "ts_host_grab_start_s",
    "ts_host_grab_end_s",
    "ts_host_process_start_s",
    "ts_host_process_end_s",
    "grab_block_s",
    "process_block_s",
}


def load_frames_csv(
    csv_path: Path,
    result: ValidationResult,
) -> list[dict[str, str]]:
    """Load and minimally validate frames.csv."""

    if not csv_path.is_file():
        result.error(
            f"Missing frames.csv: {csv_path}"
        )
        return []

    try:
        with csv_path.open(
            "r",
            newline="",
            encoding="utf-8",
        ) as file:
            reader = csv.DictReader(file)

            columns = set(
                reader.fieldnames or []
            )

            missing_columns = (
                REQUIRED_COLUMNS - columns
            )

            if missing_columns:
                result.error(
                    "frames.csv is missing columns: "
                    + ", ".join(
                        sorted(missing_columns)
                    )
                )

            return list(reader)

    except Exception as exc:
        result.error(
            f"Could not read frames.csv: {exc}"
        )
        return []


# =============================================================================
# Chunk validation
# =============================================================================

@dataclass(frozen=True)
class ChunkInfo:
    """Information extracted from one RAW chunk."""

    chunk_id: int
    path: Path
    frame_count: int
    frame_shape: tuple[int, ...]
    dtype: np.dtype


def validate_chunks(
    raw_chunks_dir: Path,
    result: ValidationResult,
) -> list[ChunkInfo]:
    """Read all RAW chunks and validate their basic integrity."""

    if not raw_chunks_dir.is_dir():
        result.error(
            f"Missing raw_chunks directory: "
            f"{raw_chunks_dir}"
        )
        return []

    chunk_paths = sorted(
        raw_chunks_dir.glob("chunk_*.npy")
    )

    if not chunk_paths:
        result.error(
            "No chunk_XXXX.npy files found."
        )
        return []

    chunk_infos: list[ChunkInfo] = []

    for expected_chunk_id, path in enumerate(
        chunk_paths
    ):
        expected_name = (
            f"chunk_{expected_chunk_id:04d}.npy"
        )

        if path.name != expected_name:
            result.error(
                "Non-continuous chunk numbering: "
                f"expected {expected_name}, "
                f"found {path.name}"
            )

        try:
            array = np.load(
                path,
                mmap_mode="r",
                allow_pickle=False,
            )

        except Exception as exc:
            result.error(
                f"Could not read {path.name}: {exc}"
            )
            continue

        if array.ndim < 3:
            result.error(
                f"{path.name}: invalid array shape "
                f"{array.shape}"
            )
            continue

        if array.shape[0] == 0:
            result.error(
                f"{path.name}: chunk contains no frames."
            )

        chunk_infos.append(
            ChunkInfo(
                chunk_id=expected_chunk_id,
                path=path,
                frame_count=int(
                    array.shape[0]
                ),
                frame_shape=tuple(
                    int(value)
                    for value in array.shape[1:]
                ),
                dtype=array.dtype,
            )
        )

    if not chunk_infos:
        return []

    reference_shape = (
        chunk_infos[0].frame_shape
    )
    reference_dtype = (
        chunk_infos[0].dtype
    )

    for info in chunk_infos[1:]:

        if info.frame_shape != reference_shape:
            result.error(
                f"{info.path.name}: frame shape "
                f"{info.frame_shape} differs from "
                f"{reference_shape}."
            )

        if info.dtype != reference_dtype:
            result.error(
                f"{info.path.name}: dtype "
                f"{info.dtype} differs from "
                f"{reference_dtype}."
            )

    return chunk_infos


# =============================================================================
# Frame / chunk mapping
# =============================================================================

def validate_frame_mapping(
    rows: list[dict[str, str]],
    chunks: list[ChunkInfo],
    result: ValidationResult,
) -> None:
    """Validate CSV frame indices and frame-to-chunk mapping."""

    if not rows or not chunks:
        return

    total_stored_frames = sum(
        chunk.frame_count
        for chunk in chunks
    )

    if len(rows) != total_stored_frames:
        result.error(
            "Frame count mismatch: "
            f"frames.csv={len(rows)}, "
            f"RAW chunks={total_stored_frames}"
        )

    chunk_sizes = {
        chunk.chunk_id:
            chunk.frame_count
        for chunk in chunks
    }

    previous_frame_idx = None

    for row_index, row in enumerate(rows):

        try:
            frame_idx = int(
                row["frame_idx"]
            )
            chunk_id = int(
                row["chunk_id"]
            )
            index_in_chunk = int(
                row["index_in_chunk"]
            )

        except (KeyError, ValueError) as exc:
            result.error(
                f"Invalid mapping at CSV row "
                f"{row_index + 2}: {exc}"
            )
            continue

        # Global frame index
        if frame_idx != row_index:
            result.error(
                f"frame_idx discontinuity at CSV row "
                f"{row_index + 2}: expected "
                f"{row_index}, got {frame_idx}"
            )

        if (
            previous_frame_idx is not None
            and frame_idx
            != previous_frame_idx + 1
        ):
            result.error(
                f"Non-continuous frame index: "
                f"{previous_frame_idx} -> "
                f"{frame_idx}"
            )

        previous_frame_idx = frame_idx

        # Chunk exists
        if chunk_id not in chunk_sizes:
            result.error(
                f"Frame {frame_idx}: references "
                f"missing chunk {chunk_id}."
            )
            continue

        # Position within chunk is valid
        if not (
            0
            <= index_in_chunk
            < chunk_sizes[chunk_id]
        ):
            result.error(
                f"Frame {frame_idx}: "
                f"index_in_chunk={index_in_chunk} "
                f"is invalid for chunk {chunk_id} "
                f"with {chunk_sizes[chunk_id]} "
                f"frames."
            )


# =============================================================================
# Timing validation
# =============================================================================

@dataclass(frozen=True)
class TimingStats:
    """Summary statistics derived from camera timestamps."""

    frame_count: int
    duration_s: float
    mean_delta_ms: float
    median_delta_ms: float
    std_delta_ms: float
    min_delta_ms: float
    max_delta_ms: float
    effective_fps: float
    suspected_drops: int


def validate_timing(
    rows: list[dict[str, str]],
    result: ValidationResult,
    *,
    expected_fps: float | None,
    drop_factor: float,
) -> TimingStats | None:
    """Validate camera timestamp continuity and derive timing statistics."""

    if len(rows) < 2:
        result.error(
            "At least two frames are required "
            "for timing validation."
        )
        return None

    try:
        timestamps_ns = np.asarray(
            [
                int(row["ts_cam_ns"])
                for row in rows
            ],
            dtype=np.int64,
        )

        stored_delta_ns = np.asarray(
            [
                int(row["delta_cam_ns"])
                for row in rows
            ],
            dtype=np.int64,
        )

    except (KeyError, ValueError) as exc:
        result.error(
            f"Invalid camera timestamp data: {exc}"
        )
        return None

    calculated_delta_ns = np.diff(
        timestamps_ns
    )

    # Camera timestamps must be strictly increasing
    invalid = np.where(
        calculated_delta_ns <= 0
    )[0]

    if invalid.size:
        result.error(
            "Camera timestamps are not strictly "
            f"monotonic at {invalid.size} position(s)."
        )

    # delta_cam_ns should match timestamp difference
    if len(stored_delta_ns) > 1:

        mismatch = np.where(
            stored_delta_ns[1:]
            != calculated_delta_ns
        )[0]

        if mismatch.size:
            result.error(
                "delta_cam_ns differs from "
                "successive ts_cam_ns differences "
                f"at {mismatch.size} frame(s)."
            )

    valid_delta_ns = (
        calculated_delta_ns[
            calculated_delta_ns > 0
        ]
    )

    if valid_delta_ns.size == 0:
        return None

    mean_delta_ns = float(
        np.mean(valid_delta_ns)
    )

    median_delta_ns = float(
        np.median(valid_delta_ns)
    )

    std_delta_ns = float(
        np.std(valid_delta_ns)
    )

    min_delta_ns = float(
        np.min(valid_delta_ns)
    )

    max_delta_ns = float(
        np.max(valid_delta_ns)
    )

    effective_fps = (
        1e9 / mean_delta_ns
    )

    # Drop reference:
    # configured FPS if explicitly supplied,
    # otherwise robust median interval.
    if expected_fps is not None:

        if expected_fps <= 0:
            raise ValueError(
                "expected_fps must be > 0."
            )

        expected_delta_ns = (
            1e9 / expected_fps
        )

    else:
        expected_delta_ns = (
            median_delta_ns
        )

    drop_threshold_ns = (
        expected_delta_ns
        * drop_factor
    )

    suspected_drop_indices = np.where(
        valid_delta_ns
        > drop_threshold_ns
    )[0]

    suspected_drops = int(
        suspected_drop_indices.size
    )

    if suspected_drops:
        result.warning(
            f"{suspected_drops} camera timestamp "
            f"gap(s) exceed "
            f"{drop_factor:.2f} × expected frame interval."
        )

    duration_s = float(
        (
            timestamps_ns[-1]
            - timestamps_ns[0]
        )
        * 1e-9
    )

    return TimingStats(
        frame_count=len(rows),
        duration_s=duration_s,
        mean_delta_ms=mean_delta_ns * 1e-6,
        median_delta_ms=median_delta_ns * 1e-6,
        std_delta_ms=std_delta_ns * 1e-6,
        min_delta_ms=min_delta_ns * 1e-6,
        max_delta_ms=max_delta_ns * 1e-6,
        effective_fps=effective_fps,
        suspected_drops=suspected_drops,
    )


# =============================================================================
# Host-side timing checks
# =============================================================================

def validate_host_timing(
    rows: list[dict[str, str]],
    result: ValidationResult,
) -> None:
    """Check host timestamp and processing interval consistency."""

    if not rows:
        return

    try:
        host_receive_s = np.asarray(
            [
                float(
                    row["ts_host_receive_s"]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

        grab_start_s = np.asarray(
            [
                float(
                    row["ts_host_grab_start_s"]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

        grab_end_s = np.asarray(
            [
                float(
                    row["ts_host_grab_end_s"]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

        process_start_s = np.asarray(
            [
                float(
                    row[
                        "ts_host_process_start_s"
                    ]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

        process_end_s = np.asarray(
            [
                float(
                    row[
                        "ts_host_process_end_s"
                    ]
                )
                for row in rows
            ],
            dtype=np.float64,
        )

    except (KeyError, ValueError) as exc:
        result.warning(
            f"Could not validate host timing: {exc}"
        )
        return

    if np.any(
        np.diff(host_receive_s) < 0
    ):
        result.error(
            "Host receive timestamps are not "
            "monotonically increasing."
        )

    if np.any(
        grab_end_s < grab_start_s
    ):
        result.error(
            "At least one grab interval has "
            "end < start."
        )

    if np.any(
        process_end_s < process_start_s
    ):
        result.error(
            "At least one processing interval has "
            "end < start."
        )


# =============================================================================
# Report
# =============================================================================

def print_report(
    *,
    run_dir: Path,
    rows: list[dict[str, str]],
    chunks: list[ChunkInfo],
    timing: TimingStats | None,
    result: ValidationResult,
) -> None:
    """Print a compact validation report."""

    print()
    print("=" * 72)
    print("RAW ACQUISITION VALIDATION")
    print("=" * 72)
    print(f"run_dir: {run_dir}")

    print()
    print("[STRUCTURE]")
    print(
        f"  frames.csv       : "
        f"{'OK' if rows else 'FAILED'}"
    )
    print(
        f"  raw chunks       : "
        f"{len(chunks)}"
    )

    if chunks:

        total_frames = sum(
            chunk.frame_count
            for chunk in chunks
        )

        print(
            f"  stored frames    : "
            f"{total_frames}"
        )

        print(
            f"  frame shape      : "
            f"{chunks[0].frame_shape}"
        )

        print(
            f"  dtype            : "
            f"{chunks[0].dtype}"
        )

        print()
        print("[CHUNKS]")

        for chunk in chunks:
            print(
                f"  {chunk.path.name:<20} "
                f"{chunk.frame_count:>6} frames"
            )

    print()
    print("[FRAMES]")
    print(
        f"  CSV rows         : "
        f"{len(rows)}"
    )

    if timing is not None:

        print()
        print("[CAMERA TIMING]")
        print(
            f"  duration         : "
            f"{timing.duration_s:.6f} s"
        )
        print(
            f"  mean dt          : "
            f"{timing.mean_delta_ms:.6f} ms"
        )
        print(
            f"  median dt        : "
            f"{timing.median_delta_ms:.6f} ms"
        )
        print(
            f"  std dt           : "
            f"{timing.std_delta_ms:.6f} ms"
        )
        print(
            f"  min dt           : "
            f"{timing.min_delta_ms:.6f} ms"
        )
        print(
            f"  max dt           : "
            f"{timing.max_delta_ms:.6f} ms"
        )
        print(
            f"  effective fps    : "
            f"{timing.effective_fps:.4f}"
        )
        print(
            f"  suspected drops  : "
            f"{timing.suspected_drops}"
        )

    if result.warnings:
        print()
        print("[WARNINGS]")

        for warning in result.warnings:
            print(
                f"  ! {warning}"
            )

    if result.errors:
        print()
        print("[ERRORS]")

        for error in result.errors:
            print(
                f"  X {error}"
            )

    print()
    print("[RESULT]")

    if result.valid:
        print(
            "  RAW acquisition valid: YES"
        )
    else:
        print(
            "  RAW acquisition valid: NO"
        )

    print("=" * 72)
    print()


# =============================================================================
# Main validation
# =============================================================================

def validate_run(
    run_dir: Path,
    *,
    expected_fps: float | None,
    drop_factor: float,
) -> ValidationResult:
    """Validate one complete RAW acquisition run."""

    result = ValidationResult()

    run_dir = Path(
        run_dir
    ).expanduser().resolve()

    if not run_dir.is_dir():
        result.error(
            f"Run directory does not exist: "
            f"{run_dir}"
        )

        print_report(
            run_dir=run_dir,
            rows=[],
            chunks=[],
            timing=None,
            result=result,
        )

        return result

    frames_csv = (
        run_dir / "frames.csv"
    )

    raw_chunks_dir = (
        run_dir / "raw_chunks"
    )

    rows = load_frames_csv(
        frames_csv,
        result,
    )

    chunks = validate_chunks(
        raw_chunks_dir,
        result,
    )

    validate_frame_mapping(
        rows,
        chunks,
        result,
    )

    timing = validate_timing(
        rows,
        result,
        expected_fps=expected_fps,
        drop_factor=drop_factor,
    )

    validate_host_timing(
        rows,
        result,
    )

    print_report(
        run_dir=run_dir,
        rows=rows,
        chunks=chunks,
        timing=timing,
        result=result,
    )

    return result


# =============================================================================
# CLI
# =============================================================================

def build_argument_parser() -> argparse.ArgumentParser:
    """Create command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Validate a raw camera acquisition run."
        )
    )

    parser.add_argument(
        "run_dir",
        type=Path,
        help=(
            "Path to the run directory containing "
            "raw_chunks/ and frames.csv."
        ),
    )

    parser.add_argument(
        "--expected-fps",
        type=float,
        default=None,
        help=(
            "Expected camera FPS. If omitted, "
            "the median camera timestamp interval "
            "is used as reference."
        ),
    )

    parser.add_argument(
        "--drop-factor",
        type=float,
        default=1.5,
        help=(
            "Timestamp-gap threshold relative to "
            "the expected frame interval. "
            "Default: 1.5"
        ),
    )

    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    if args.drop_factor <= 1.0:
        parser.error(
            "--drop-factor must be greater than 1.0."
        )

    result = validate_run(
        run_dir=args.run_dir,
        expected_fps=args.expected_fps,
        drop_factor=args.drop_factor,
    )

    return 0 if result.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())