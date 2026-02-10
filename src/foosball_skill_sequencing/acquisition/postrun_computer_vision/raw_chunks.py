from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ChunkIndex:
    path: Path
    n_frames: int
    frame_shape: Tuple[int, ...]  # e.g. (H,W) or (H,W,3)


def _as_gray(frame: np.ndarray) -> np.ndarray:
    """
    Konvertiert Frame -> grayscale float32/uint8 2D.
    Unterstützt:
      - (H,W) uint8
      - (H,W,1)
      - (H,W,3) RGB/BGR (wir nutzen einfache Luma-Approx)
    """
    if frame.ndim == 2:
        return frame
    if frame.ndim == 3 and frame.shape[2] == 1:
        return frame[:, :, 0]
    if frame.ndim == 3 and frame.shape[2] == 3:
        f = frame.astype(np.float32)
        # luma-approx, kanalreihenfolge egal für QC robust genug
        g = 0.299 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.114 * f[:, :, 2]
        return g.astype(frame.dtype) if np.issubdtype(frame.dtype, np.integer) else g
    raise ValueError(f"Unsupported frame shape: {frame.shape}")


def index_raw_chunks(raw_chunks_dir: Path) -> List[ChunkIndex]:
    """
    Erwartet Chunk-Dateien als .npy, z.B. chunk_000000.npy,
    wobei jedes File ein Array mit shape (N,H,W[,C]) enthält.
    """
    if not raw_chunks_dir.exists():
        raise FileNotFoundError(f"raw_chunks dir not found: {raw_chunks_dir}")

    files = sorted(raw_chunks_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy chunks found in: {raw_chunks_dir}")

    idx: List[ChunkIndex] = []
    for p in files:
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
        if arr.ndim < 3:
            raise ValueError(f"Chunk has unexpected ndim={arr.ndim}: {p} shape={arr.shape}")
        n = int(arr.shape[0])
        frame_shape = tuple(arr.shape[1:])
        idx.append(ChunkIndex(path=p, n_frames=n, frame_shape=frame_shape))
    return idx


def total_frames(chunks: Sequence[ChunkIndex]) -> int:
    return int(sum(c.n_frames for c in chunks))


def select_frame_indices(n_total: int, n_samples: int, strategy: str) -> List[int]:
    if n_total <= 0:
        return []
    n_samples = max(1, int(n_samples))

    if strategy == "head":
        return list(range(min(n_total, n_samples)))
    if strategy == "tail":
        start = max(0, n_total - n_samples)
        return list(range(start, n_total))

    # uniform (default)
    if n_samples == 1:
        return [n_total // 2]
    # linspace-like integer selection
    return sorted(set(int(round(i)) for i in np.linspace(0, n_total - 1, n_samples)))


def load_frames_by_global_indices(
    chunks: Sequence[ChunkIndex],
    global_indices: Sequence[int],
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Yields (global_index, frame_gray2d)
    Lädt minimal (mmap) und greift direkt auf die benötigten Frames zu.
    """
    if not global_indices:
        return iter(())

    # cumulative offsets
    offsets: List[int] = []
    acc = 0
    for c in chunks:
        offsets.append(acc)
        acc += c.n_frames

    # map each global index to (chunk_id, local_index)
    for gi in global_indices:
        if gi < 0 or gi >= acc:
            continue
        # find chunk
        # linear scan ist ok bei wenigen chunks; sonst bisect
        ci = 0
        while ci + 1 < len(chunks) and offsets[ci + 1] <= gi:
            ci += 1
        local = gi - offsets[ci]
        arr = np.load(chunks[ci].path, mmap_mode="r", allow_pickle=False)
        frame = np.array(arr[int(local)])  # materialize only this frame
        yield int(gi), _as_gray(frame)
