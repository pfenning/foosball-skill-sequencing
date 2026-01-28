
import json
import shutil
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

def commit_run_to_network(local_run_dir: Path, network_root: Path) -> Path:
    """
    Kopiert local_run_dir nach network_root/<run_id> atomar:
    - copy -> <run_id>.__tmp__
    - rename -> <run_id>
    """
    run_id = local_run_dir.name
    dst_final = network_root / run_id
    dst_tmp = network_root / f"{run_id}.__tmp__"

    if dst_tmp.exists():
        shutil.rmtree(dst_tmp)
    if dst_final.exists():
        # je nach Policy: entweder abbrechen oder überschreiben
        raise FileExistsError(f"Network run already exists: {dst_final}")

    dst_tmp.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local_run_dir, dst_tmp)
    dst_tmp.rename(dst_final)
    return dst_final


# -------------------
# commit with png
# -------------------

def _copytree_into(src: Path, dst: Path) -> None:
    """
    Kopiert den Inhalt von src nach dst (dst existiert bereits).
    """
    for item in src.iterdir():
        s = item
        d = dst / item.name
        if item.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy2(s, d)


from pathlib import Path
import shutil
import time

import numpy as np
import cv2


def commit_run_with_png_conversion(
    *,
    local_run_dir: Path,
    network_root: Path,
    png_compression: int = 3,
    png_dirname: str = "raw_frames_png",
) -> Path:
    run_id = local_run_dir.name
    dst_final = network_root / run_id
    dst_tmp = network_root / f"{run_id}.__tmp__"

    if dst_tmp.exists():
        shutil.rmtree(dst_tmp)
    if dst_final.exists():
        raise FileExistsError(f"Network run already exists: {dst_final}")

    # --- create dst_tmp and copy raw_chunks + metadata first
    dst_tmp.mkdir(parents=True, exist_ok=True)

    for sub in ("metadata", "raw_chunks"):
        src = local_run_dir / sub
        if not src.exists():
            raise FileNotFoundError(f"Missing '{sub}' in local run: {src}")
        shutil.copytree(src, dst_tmp / sub)

    # --- (A) LOCAL PNG STAGING
    chunks_dir_local = local_run_dir / "raw_chunks"
    png_stage_dir = local_run_dir / f"__png_stage__{run_id}"
    if png_stage_dir.exists():
        shutil.rmtree(png_stage_dir)
    png_stage_dir.mkdir(parents=True, exist_ok=True)

    chunk_paths = sorted(chunks_dir_local.glob("chunk_*.npy"))
    if not chunk_paths:
        raise FileNotFoundError(f"No chunk_*.npy found in {chunks_dir_local}")

    # ---------- Progress preparation ----------
    total_frames = 0
    for cp in chunk_paths:
        arr = np.load(cp, mmap_mode="r")
        if arr.ndim != 3:
            raise ValueError(f"Chunk has unexpected shape {arr.shape} in {cp}")
        total_frames += arr.shape[0]

    print(f"[COMMIT] Converting RAW chunks → PNG ({total_frames} frames)")

    frame_idx = 0
    t_start = time.time()
    last_print = 0.0

    # ---------- PNG conversion with progress ----------
    for cp in chunk_paths:
        arr = np.load(cp, allow_pickle=False)  # (K,H,W)
        for i in range(arr.shape[0]):
            out = png_stage_dir / f"frame_{frame_idx:06d}.png"
            ok = cv2.imwrite(
                str(out),
                arr[i],
                [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
            )
            if not ok:
                raise IOError(f"Failed to write PNG locally: {out}")

            frame_idx += 1

            now = time.time()
            if now - last_print > 0.5 or frame_idx == total_frames:
                elapsed = now - t_start
                progress = frame_idx / total_frames
                eta = (
                    (elapsed / frame_idx) * (total_frames - frame_idx)
                    if frame_idx > 0
                    else 0.0
                )

                print(
                    f"[COMMIT][PNG] {frame_idx:6d}/{total_frames} "
                    f"({progress:6.2%}) | "
                    f"elapsed {elapsed:6.1f}s | ETA {eta:6.1f}s",
                    end="\r",
                    flush=True,
                )
                last_print = now

    print()  # newline after progress bar

    # --- (B) copy staged PNGs to network tmp
    print("[COMMIT] Copying PNG frames to network …")
    shutil.copytree(png_stage_dir, dst_tmp / png_dirname)
    print("[COMMIT] PNG copy finished")

    # cleanup local staging
    shutil.rmtree(png_stage_dir, ignore_errors=True)

    # --- finalize atomically
    dst_tmp.rename(dst_final)
    print(f"[COMMIT] Finalized run: {dst_final}")

    return dst_final
