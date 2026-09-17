import csv
import os
import tempfile
from pathlib import Path

import numpy as np

from .frame_buffer import FrameBuffer


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """
    Save one NumPy array atomically.

    The array is first written to a temporary file in the target directory.
    The temporary file then replaces the final target file.

    :param path: Target path of the NumPy file.
    :param array: NumPy array to store.
    """
    path = Path(path)
    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(mode="wb",dir=path.parent,delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            np.save(temp_file, array, allow_pickle=False)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        temp_path.replace(path)

    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def _atomic_write_frames_csv(
    path: Path,
    buffer: FrameBuffer,
    chunk_size: int,
) -> None:
    """
    Write the frame metadata CSV atomically.

    Each row stores the frame location within the raw NumPy chunks together with camera timestamps, host timestamps and acquisition timing data.

    :param path: Target path of the frame metadata CSV.
    :param buffer: Frame buffer containing timestamps and timing measurements.
    :param chunk_size: Number of frames stored in each raw NumPy chunk.
    """
    fieldnames = [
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
    ]

    temp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(mode="w",newline="",encoding="utf-8",dir=path.parent,delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(temp_file, fieldnames=fieldnames)
            writer.writeheader()

            for frame_idx in range(int(buffer.count)):
                chunk_id = frame_idx // chunk_size
                index_in_chunk = frame_idx % chunk_size

                grab_start = float(buffer.ts_host_grab_start_s[frame_idx])
                grab_end = float(buffer.ts_host_grab_end_s[frame_idx])
                process_start = float(buffer.ts_host_process_start_s[frame_idx])
                process_end = float(buffer.ts_host_process_end_s[frame_idx])

                writer.writerow(
                    {
                        "frame_idx": frame_idx,
                        "chunk_id": chunk_id,
                        "index_in_chunk": index_in_chunk,
                        "ts_cam_ns": int(buffer.ts_cam_ns[frame_idx]),
                        "ts_host_receive_s": f"{float(buffer.ts_host_s[frame_idx]):.9f}",
                        "delta_cam_ns": int(buffer.delta_cam_ns[frame_idx]),
                        "delta_host_s": f"{float(buffer.delta_host_s[frame_idx]):.9f}",
                        "host_proc_s": f"{float(buffer.host_proc_s[frame_idx]):.9f}",
                        "ts_host_grab_start_s": f"{grab_start:.9f}",
                        "ts_host_grab_end_s": f"{grab_end:.9f}",
                        "ts_host_process_start_s": f"{process_start:.9f}",
                        "ts_host_process_end_s": f"{process_end:.9f}",
                        "grab_block_s": f"{grab_end - grab_start:.9f}",
                        "process_block_s": f"{process_end - process_start:.9f}",
                    }
                )

            temp_file.flush()
            os.fsync(temp_file.fileno())

        temp_path.replace(path)

    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise


def write_raw_acquisition(
    *,
    raw_chunks_dir: Path,
    frames_csv: Path,
    buffer: FrameBuffer,
    chunk_size: int,
) -> None:
    """
    Persist one completed raw acquisition.

    The required dataset directories must already exist. Recorded frames are divided into sequential NumPy chunks and the corresponding frame metadata are written to the frame CSV.

    :param raw_chunks_dir: Directory in which the raw NumPy chunks are stored.
    :param frames_csv: Target path of the frame metadata CSV.
    :param buffer: Completed frame buffer containing recorded images and timing data.
    :param chunk_size: Maximum number of frames stored in one NumPy chunk.
    """
    raw_chunks_dir = Path(raw_chunks_dir)
    frames_csv = Path(frames_csv)

    if not raw_chunks_dir.is_dir():
        raise FileNotFoundError(f"RAW chunk directory does not exist: {raw_chunks_dir}")
    if not frames_csv.parent.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {frames_csv.parent}")
    if buffer.frames is None:
        raise RuntimeError("FrameBuffer contains no frame storage.")

    chunk_size = int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    frame_count = int(buffer.count)
    chunk_count = (frame_count + chunk_size - 1) // chunk_size

    for chunk_id in range(chunk_count):
        start = chunk_id * chunk_size
        end = min(frame_count, start + chunk_size)
        chunk_path = raw_chunks_dir / f"chunk_{chunk_id:04d}.npy"

        _atomic_save_npy(chunk_path,buffer.frames[start:end])

    _atomic_write_frames_csv(frames_csv,buffer,chunk_size)