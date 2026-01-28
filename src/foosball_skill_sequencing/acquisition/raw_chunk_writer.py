# src/foosball_skill_sequencing/acquisition/raw_chunk_writer.py
from __future__ import annotations
import csv, json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import numpy as np
import yaml

@dataclass(frozen=True)
class ChunkWriteConfig:
    chunk_size: int = 500  # frames per chunk (tune)
    chunks_dirname: str = "raw_chunks"

def dump_raw_chunks_and_metadata(
    run_dir: Path,
    *,
    buf_frames: np.ndarray,     # (N,H,W)
    ts_cam_ns: np.ndarray,
    ts_host_s: np.ndarray,
    delta_cam_ns: np.ndarray,
    delta_host_s: np.ndarray,
    host_proc_s: np.ndarray,
    count: int,
    device_cfg_dump: Dict[str, Any],
    acq_cfg_dump: Dict[str, Any],
    chunk_cfg: ChunkWriteConfig = ChunkWriteConfig(),
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = run_dir / chunk_cfg.chunks_dirname
    meta_dir = run_dir / "metadata"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    # config snapshot (device + acquisition)
    with (meta_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(
            {"device": device_cfg_dump, "acquisition": acq_cfg_dump},
            f,
            sort_keys=False,
            allow_unicode=True,
        )

    # chunks
    n = int(count)
    chunk_size = int(chunk_cfg.chunk_size)
    num_chunks = (n + chunk_size - 1) // chunk_size

    # CSV: frame_idx -> (chunk_id, index_in_chunk) + timestamps
    csv_path = meta_dir / "frames.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "frame_idx",
                "chunk_id",
                "index_in_chunk",
                "ts_cam_ns",
                "ts_host_receive_s",
                "delta_cam_ns",
                "delta_host_s",
                "host_proc_s",
            ],
        )
        w.writeheader()

        for c in range(num_chunks):
            s = c * chunk_size
            e = min(n, (c + 1) * chunk_size)
            chunk = buf_frames[s:e]  # (K,H,W)

            chunk_path = chunks_dir / f"chunk_{c:04d}.npy"
            # uncompressed raw-ish array (fast)
            np.save(chunk_path, chunk, allow_pickle=False)

            # CSV rows for this chunk
            for i in range(s, e):
                w.writerow(
                    {
                        "frame_idx": i,
                        "chunk_id": c,
                        "index_in_chunk": i - s,
                        "ts_cam_ns": int(ts_cam_ns[i]),
                        "ts_host_receive_s": f"{float(ts_host_s[i]):.9f}",
                        "delta_cam_ns": int(delta_cam_ns[i]),
                        "delta_host_s": f"{float(delta_host_s[i]):.9f}",
                        "host_proc_s": f"{float(host_proc_s[i]):.9f}",
                    }
                )

    # manifest
    manifest = {
        "run_dir": str(run_dir),
        "count_frames": n,
        "frame_shape_hw": [int(buf_frames.shape[1]), int(buf_frames.shape[2])],
        "dtype": str(buf_frames.dtype),
        "chunk_size": chunk_size,
        "num_chunks": num_chunks,
        "chunks_dir": str(chunks_dir),
        "csv": str(csv_path),
    }
    with (meta_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
