import time
import json
import shutil
from pathlib import Path
# from typing import Optional

import cv2
import numpy as np


def commit_run_with_png_conversion(
        *,
        local_run_dir: Path,
        network_root: Path,
        png_compression: int = 3,
        png_dirname: str = "raw_frames_png",
) -> Path:
    """
    Description:
        Copies ``local_run_dir`` to ``network_root`` atomically using temporary directories
    :param local_run_dir:   directory to local run-folder where original images, in raw-format, and metadata are being stored
    :param network_root:    final target-path in the network for the parent-folder [/data/]
    :param png_compression:
    :param png_dirname:
    :return:                Path
    """
    run_id = local_run_dir.name  # name (run-id) of run that is supposed to be copied into the network
    dst_final = network_root / run_id  # final target-path in the network where run-folder is going to be created
    dst_tmp = network_root / f"{run_id}.__tmp__"  # temporary target path for atomic commit

    # deletes existing temporary target directory
    if dst_tmp.exists():
        shutil.rmtree(dst_tmp)
    # Abort if target already exists
    if dst_final.exists():
        raise FileExistsError(f"Network run already exists: {dst_final}")

    # ---------------
    #   create dst_tmp and copy raw_chunks + metadata first
    #   copies entirety (including files inside subfolders) to the network
    # ---------------
    dst_tmp.mkdir(parents=True, exist_ok=True)  # creates temporary target directory

    # --- Neues Layout (2026): raw Run enthält raw_chunks/ + frames.csv
    # Legacy Runs können zusätzlich metadata/ enthalten.
    # Wir kopieren:
    #   - raw_chunks/ (Pflicht)
    #   - frames.csv  (wenn vorhanden)
    #   - metadata/   (nur wenn vorhanden)
    required_dirs = ("raw_chunks",)
    optional_items = ("frames.csv", "metadata")

    for sub in required_dirs:
        src = local_run_dir / sub
        if not src.exists():
            raise FileNotFoundError(f"Missing '{sub}' in local run: {src}")
        shutil.copytree(src, dst_tmp / sub)

    for name in optional_items:
        src = local_run_dir / name
        if not src.exists():
            continue
        if src.is_dir():
            shutil.copytree(src, dst_tmp / name)
        else:
            shutil.copy2(src, dst_tmp / name)

    # ---------------
    #   local png staging
    # ---------------
    chunks_dir_local = local_run_dir / "raw_chunks"  # local directory with war chunk data
    png_stage_dir = local_run_dir / f"__png_stage__{run_id}"  # temporary local staging-directory for png's

    # deletes existing staging-directory
    if png_stage_dir.exists():
        shutil.rmtree(png_stage_dir)
    png_stage_dir.mkdir(parents=True, exist_ok=True)  # creates staging-directory

    chunk_paths = sorted(chunks_dir_local.glob("chunk_*.npy"))  # collects all chunk-files as well as their name pattern
    if not chunk_paths:  # error if no chunk-files exist
        raise FileNotFoundError(f"No chunk_*.npy found in {chunks_dir_local}")

    # ---------------
    #   progress preparation
    # ---------------
    total_frames = 0  # initializes total number of fames

    # iterates over chunk-files collected before, loads chunk in a memory-efficient manner for shape analysis
    for cp in chunk_paths:
        arr = np.load(cp, mmap_mode="r")
        # validates expecting shape (N,H,W)
        if arr.ndim != 3:
            raise ValueError(f"Chunk has unexpected shape {arr.shape} in {cp}")
        # if total_frames != cfg.frams:
        #     raise ValueError(f"Chunk has unexpected number of frames {total_frames} in {cp}")
        total_frames += arr.shape[0]  # adds count of frames of ALL chunks combined

    print(f"[COMMIT] Converting RAW chunks → PNG ({total_frames} frames)")

    # ---------------
    # ---------- PNG conversion with progress ----------
    # ---------------
    frame_idx = 0
    t_start = time.time()  # start-time of png-conversion for ETA
    last_print = 0.0

    for cp in chunk_paths:
        arr = np.load(cp, allow_pickle=False)  # (N,H,W) # loads chunk completely into memory

        # iterates over frames inside current chunk
        for i in range(arr.shape[0]):
            out = png_stage_dir / f"frame_{frame_idx:06d}.png"  # creates filename for png's

            # writes frame as png with defined compression
            ok = cv2.imwrite(
                str(out),
                arr[i],
                [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
            )
            # error if writing fails
            if not ok:
                raise IOError(f"Failed to write PNG locally: {out}")

            frame_idx += 1  # increases global counter
            now = time.time()  # current time

            # progress output at most every 0.5 sec's or at the last frame
            if now - last_print > 0.5 or frame_idx == total_frames:
                elapsed = now - t_start  # time passed
                progress = frame_idx / total_frames  # progress (0..1)
                # ETA calculation based on average time per frame
                eta = (
                    (elapsed / frame_idx) * (total_frames - frame_idx)
                    if frame_idx > 0
                    else 0.0
                )

                # progress indicator
                print(
                    f"[COMMIT][PNG] {frame_idx:6d}/{total_frames} "
                    f"({progress:6.2%}) | "
                    f"elapsed {elapsed:6.1f}s | ETA {eta:6.1f}s",
                    end="\r",
                    flush=True,
                )
                last_print = now  # updates time of last output

    print()  # newline after progress bar

    # ---------------
    #   status output + copy staged PNGs to network tmp + deleting temporary directories
    # ---------------
    print("[COMMIT] Copying PNG frames to network …")
    shutil.copytree(png_stage_dir, dst_tmp / png_dirname)  # copies png staging directory to network tmp directory
    print("[COMMIT] PNG copy finished")

    # cleanup local staging
    shutil.rmtree(png_stage_dir, ignore_errors=True)  # deletes local staging directory

    # ---------------
    #   Atomical finalization by renaming
    # ---------------
    dst_tmp.rename(dst_final)  # temporary directory "dst_tmp" will be renamed to "dst_final"
    print(f"[COMMIT] Finalized run: {dst_final}")

    # returns final network path
    return dst_final





# def commit_run_to_network(local_run_dir: Path, network_root: Path) -> Path:
#     """
#     Kopiert local_run_dir nach network_root/<run_id> atomar:
#     - copy -> <run_id>.__tmp__
#     - rename -> <run_id>
#     """
#     run_id = local_run_dir.name
#     dst_final = network_root / run_id
#     dst_tmp = network_root / f"{run_id}.__tmp__"
#
#     if dst_tmp.exists():
#         shutil.rmtree(dst_tmp)
#     if dst_final.exists():
#         # je nach Policy: entweder abbrechen oder überschreiben
#         raise FileExistsError(f"Network run already exists: {dst_final}")
#
#     dst_tmp.parent.mkdir(parents=True, exist_ok=True)
#     shutil.copytree(local_run_dir, dst_tmp)
#     dst_tmp.rename(dst_final)
#     return dst_final

#
# def _copytree_into(src: Path, dst: Path) -> None:
#     """
#     copies src to dst recursively (here: local SSD to network)
#     """
#     for item in src.iterdir():          # loop over each item in
#         s = item
#         d = dst / item.name
#         if item.is_dir():
#             shutil.copytree(s, d)
#         else:
#             shutil.copy2(s, d)





# def commit_run_to_network(local_run_dir: Path, network_root: Path) -> Path:
#     """
#     Kopiert local_run_dir nach network_root/<run_id> atomar:
#     - copy -> <run_id>.__tmp__
#     - rename -> <run_id>
#     """
#     run_id = local_run_dir.name
#     dst_final = network_root / run_id
#     dst_tmp = network_root / f"{run_id}.__tmp__"
#
#     if dst_tmp.exists():
#         shutil.rmtree(dst_tmp)
#     if dst_final.exists():
#         # je nach Policy: entweder abbrechen oder überschreiben
#         raise FileExistsError(f"Network run already exists: {dst_final}")
#
#     dst_tmp.parent.mkdir(parents=True, exist_ok=True)
#     shutil.copytree(local_run_dir, dst_tmp)
#     dst_tmp.rename(dst_final)
#     return dst_final

#
# def _copytree_into(src: Path, dst: Path) -> None:
#     """
#     copies src to dst recursively (here: local SSD to network)
#     """
#     for item in src.iterdir():          # loop over each item in
#         s = item
#         d = dst / item.name
#         if item.is_dir():
#             shutil.copytree(s, d)
#         else:
#             shutil.copy2(s, d)


"""

    LIEF AM 11.02. SUPER
        NICHT LÖSCHEN!!

"""

# import time
# import json
# import shutil
# from pathlib import Path
# # from typing import Optional
#
# import cv2
# import numpy as np
#
#
# def commit_run_with_png_conversion(
#         *,
#         local_run_dir: Path,
#         network_root: Path,
#         png_compression: int = 3,
#         png_dirname: str = "raw_frames_png",
# ) -> Path:
#     """
#     Description:
#         Copies ``local_run_dir`` to ``network_root`` atomically using temporary directories
#     :param local_run_dir:   directory to local run-folder where original images, in raw-format, and metadata are being stored
#     :param network_root:    final target-path in the network for the parent-folder [/data/]
#     :param png_compression:
#     :param png_dirname:
#     :return:                Path
#     """
#     run_id = local_run_dir.name  # name (run-id) of run that is supposed to be copied into the network
#     dst_final = network_root / run_id  # final target-path in the network where run-folder is going to be created
#     dst_tmp = network_root / f"{run_id}.__tmp__"  # temporary target path for atomic commit
#
#     # deletes existing temporary target directory
#     if dst_tmp.exists():
#         shutil.rmtree(dst_tmp)
#     # Abort if target already exists
#     if dst_final.exists():
#         raise FileExistsError(f"Network run already exists: {dst_final}")
#
#     # ---------------
#     #   create dst_tmp and copy raw_chunks + metadata first
#     #   copies entirety (including files inside subfolders) to the network
#     # ---------------
#     dst_tmp.mkdir(parents=True, exist_ok=True)  # creates temporary target directory
#
#     # iterates over expected sub-directories
#     for sub in ("metadata", "raw_chunks"):
#         src = local_run_dir / sub  # paths for sub-folders inside the run-folder
#         # error if expected subfolders don't exist
#         if not src.exists():
#             raise FileNotFoundError(f"Missing '{sub}' in local run: {src}")
#         shutil.copytree(src,
#                         dst_tmp / sub)  # copies existing local subfolders into the temporary target directory on network
#
#     # ---------------
#     #   local png staging
#     # ---------------
#     chunks_dir_local = local_run_dir / "raw_chunks"  # local directory with war chunk data
#     png_stage_dir = local_run_dir / f"__png_stage__{run_id}"  # temporary local staging-directory for png's
#
#     # deletes existing staging-directory
#     if png_stage_dir.exists():
#         shutil.rmtree(png_stage_dir)
#     png_stage_dir.mkdir(parents=True, exist_ok=True)  # creates staging-directory
#
#     chunk_paths = sorted(chunks_dir_local.glob("chunk_*.npy"))  # collects all chunk-files as well as their name pattern
#     if not chunk_paths:  # error if no chunk-files exist
#         raise FileNotFoundError(f"No chunk_*.npy found in {chunks_dir_local}")
#
#     # ---------------
#     #   progress preparation
#     # ---------------
#     total_frames = 0  # initializes total number of fames
#
#     # iterates over chunk-files collected before, loads chunk in a memory-efficient manner for shape analysis
#     for cp in chunk_paths:
#         arr = np.load(cp, mmap_mode="r")
#         # validates expecting shape (N,H,W)
#         if arr.ndim != 3:
#             raise ValueError(f"Chunk has unexpected shape {arr.shape} in {cp}")
#         # if total_frames != cfg.frams:
#         #     raise ValueError(f"Chunk has unexpected number of frames {total_frames} in {cp}")
#         total_frames += arr.shape[0]  # adds count of frames of ALL chunks combined
#
#     print(f"[COMMIT] Converting RAW chunks → PNG ({total_frames} frames)")
#
#     # ---------------
#     # ---------- PNG conversion with progress ----------
#     # ---------------
#     frame_idx = 0
#     t_start = time.time()  # start-time of png-conversion for ETA
#     last_print = 0.0
#
#     for cp in chunk_paths:
#         arr = np.load(cp, allow_pickle=False)  # (N,H,W) # loads chunk completely into memory
#
#         # iterates over frames inside current chunk
#         for i in range(arr.shape[0]):
#             out = png_stage_dir / f"frame_{frame_idx:06d}.png"  # creates filename for png's
#
#             # writes frame as png with defined compression
#             ok = cv2.imwrite(
#                 str(out),
#                 arr[i],
#                 [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)],
#             )
#             # error if writing fails
#             if not ok:
#                 raise IOError(f"Failed to write PNG locally: {out}")
#
#             frame_idx += 1  # increases global counter
#             now = time.time()  # current time
#
#             # progress output at most every 0.5 sec's or at the last frame
#             if now - last_print > 0.5 or frame_idx == total_frames:
#                 elapsed = now - t_start  # time passed
#                 progress = frame_idx / total_frames  # progress (0..1)
#                 # ETA calculation based on average time per frame
#                 eta = (
#                     (elapsed / frame_idx) * (total_frames - frame_idx)
#                     if frame_idx > 0
#                     else 0.0
#                 )
#
#                 # progress indicator
#                 print(
#                     f"[COMMIT][PNG] {frame_idx:6d}/{total_frames} "
#                     f"({progress:6.2%}) | "
#                     f"elapsed {elapsed:6.1f}s | ETA {eta:6.1f}s",
#                     end="\r",
#                     flush=True,
#                 )
#                 last_print = now  # updates time of last output
#
#     print()  # newline after progress bar
#
#     # ---------------
#     #   status output + copy staged PNGs to network tmp + deleting temporary directories
#     # ---------------
#     print("[COMMIT] Copying PNG frames to network …")
#     shutil.copytree(png_stage_dir, dst_tmp / png_dirname)  # copies png staging directory to network tmp directory
#     print("[COMMIT] PNG copy finished")
#
#     # cleanup local staging
#     shutil.rmtree(png_stage_dir, ignore_errors=True)  # deletes local staging directory
#
#     # ---------------
#     #   Atomical finalization by renaming
#     # ---------------
#     dst_tmp.rename(dst_final)  # temporary directory "dst_tmp" will be renamed to "dst_final"
#     print(f"[COMMIT] Finalized run: {dst_final}")
#
#     # returns final network path
#     return dst_final
#
#
#
#
#
# # def commit_run_to_network(local_run_dir: Path, network_root: Path) -> Path:
# #     """
# #     Kopiert local_run_dir nach network_root/<run_id> atomar:
# #     - copy -> <run_id>.__tmp__
# #     - rename -> <run_id>
# #     """
# #     run_id = local_run_dir.name
# #     dst_final = network_root / run_id
# #     dst_tmp = network_root / f"{run_id}.__tmp__"
# #
# #     if dst_tmp.exists():
# #         shutil.rmtree(dst_tmp)
# #     if dst_final.exists():
# #         # je nach Policy: entweder abbrechen oder überschreiben
# #         raise FileExistsError(f"Network run already exists: {dst_final}")
# #
# #     dst_tmp.parent.mkdir(parents=True, exist_ok=True)
# #     shutil.copytree(local_run_dir, dst_tmp)
# #     dst_tmp.rename(dst_final)
# #     return dst_final
#
# #
# # def _copytree_into(src: Path, dst: Path) -> None:
# #     """
# #     copies src to dst recursively (here: local SSD to network)
# #     """
# #     for item in src.iterdir():          # loop over each item in
# #         s = item
# #         d = dst / item.name
# #         if item.is_dir():
# #             shutil.copytree(s, d)
# #         else:
# #             shutil.copy2(s, d)
