"""

        ACHTUNG:
                Zukünftig muss dieser writer atomar werden!!
                Aktuell werden Dateien um 8 Bytes "gekürzt"!!

"""


import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


@dataclass(frozen=True)
class ChunkWriteConfig:
    """
    Defines RAW chunk size and folder.
    """
    chunk_size: int = 500
    chunks_dirname: str = "raw_chunks"


def dump_raw_chunks_and_metadata(
    run_dir: Path,
    *,
    buf_frames: np.ndarray,
    ts_cam_ns: np.ndarray,
    ts_host_s: np.ndarray,
    delta_cam_ns: np.ndarray,
    delta_host_s: np.ndarray,
    host_proc_s: np.ndarray,
    count: int,
    device_cfg_dump: Dict[str, Any],
    acq_cfg_dump: Dict[str, Any],
    chunk_cfg: ChunkWriteConfig = ChunkWriteConfig(),
    # -------- NEU (optional) --------
    ts_host_grab_start_s: Optional[np.ndarray] = None,
    ts_host_grab_end_s: Optional[np.ndarray] = None,
    ts_host_process_start_s: Optional[np.ndarray] = None,
    ts_host_process_end_s: Optional[np.ndarray] = None,
) -> None:
    """
    Writes:
        1) RAW chunks -> <run_dir>/raw_chunks/chunk_XXXX.npy
        2) frames.csv -> <run_dir>/frames.csv

    Fully backwards-compatible.
    """

    run_dir = Path(run_dir).resolve()
    if not run_dir.exists():
        raise FileNotFoundError(
            f"run_dir does not exist (must be created by layout): {run_dir}"
        )

    chunks_dir = run_dir / chunk_cfg.chunks_dirname
    chunks_dir.mkdir(parents=True, exist_ok=True)

    n = int(count)
    chunk_size = int(chunk_cfg.chunk_size)
    num_chunks = (n + chunk_size - 1) // chunk_size

    csv_path = run_dir / "frames.csv"

    fieldnames = [
        "frame_idx",
        "chunk_id",
        "index_in_chunk",
        "ts_cam_ns",
        "ts_host_receive_s",
        "delta_cam_ns",
        "delta_host_s",
        "host_proc_s",
        # --- neue Felder ---
        "ts_host_grab_start_s",
        "ts_host_grab_end_s",
        "ts_host_process_start_s",
        "ts_host_process_end_s",
        "grab_block_s",
        "process_block_s",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()

        for c in range(num_chunks):
            s = c * chunk_size
            e = min(n, (c + 1) * chunk_size)

            chunk = buf_frames[s:e]
            chunk_name = chunks_dir / f"chunk_{c:04d}.npy"
            np.save(chunk_name, chunk, allow_pickle=False)

            for i in range(s, e):

                # -------- optional extended timing --------
                grab_start = (
                    float(ts_host_grab_start_s[i])
                    if ts_host_grab_start_s is not None
                    else np.nan
                )
                grab_end = (
                    float(ts_host_grab_end_s[i])
                    if ts_host_grab_end_s is not None
                    else np.nan
                )
                proc_start = (
                    float(ts_host_process_start_s[i])
                    if ts_host_process_start_s is not None
                    else np.nan
                )
                proc_end = (
                    float(ts_host_process_end_s[i])
                    if ts_host_process_end_s is not None
                    else np.nan
                )

                grab_block = (
                    grab_end - grab_start
                    if np.isfinite(grab_start) and np.isfinite(grab_end)
                    else np.nan
                )

                process_block = (
                    proc_end - proc_start
                    if np.isfinite(proc_start) and np.isfinite(proc_end)
                    else np.nan
                )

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
                        "ts_host_grab_start_s": (
                            f"{grab_start:.9f}" if np.isfinite(grab_start) else ""
                        ),
                        "ts_host_grab_end_s": (
                            f"{grab_end:.9f}" if np.isfinite(grab_end) else ""
                        ),
                        "ts_host_process_start_s": (
                            f"{proc_start:.9f}" if np.isfinite(proc_start) else ""
                        ),
                        "ts_host_process_end_s": (
                            f"{proc_end:.9f}" if np.isfinite(proc_end) else ""
                        ),
                        "grab_block_s": (
                            f"{grab_block:.9f}" if np.isfinite(grab_block) else ""
                        ),
                        "process_block_s": (
                            f"{process_block:.9f}" if np.isfinite(process_block) else ""
                        ),
                    }
                )





# import csv
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Dict
# import numpy as np
#
# @dataclass(frozen=True) # frozen=True: immutable dataclass
# class ChunkWriteConfig:
#     """
#     Description:
#         Creates an object that defines the size of the RAW-chunks. If a run includes 1999 frames, then four chunk-files will be created.
#         Frames 0-499 will be part of ``chunk_0000.npy``, 500-999 of ``chunk_0001.npy`` and so on.
#         The chunks will be dumped inside the run-subfolder ``raw_chunks``.
#     :param chunk_size:      frames per chunk
#     :param chunks_dirname:  subfolder inside run-folder where chunks will be placed
#     """
#     chunk_size: int = 500
#     chunks_dirname: str = "raw_chunks"
#
# def dump_raw_chunks_and_metadata(
#     run_dir: Path,
#     *,
#     buf_frames: np.ndarray,
#     ts_cam_ns: np.ndarray,
#     ts_host_s: np.ndarray,
#     delta_cam_ns: np.ndarray,
#     delta_host_s: np.ndarray,
#     host_proc_s: np.ndarray,
#     count: int,
#     device_cfg_dump: Dict[str, Any],
#     acq_cfg_dump: Dict[str, Any],
#     chunk_cfg: ChunkWriteConfig = ChunkWriteConfig(),
# ) -> None:
#     """
#     Description (aktualisiert auf neues Layout):
#         1. schreibt RAW-Chunks nach <run_dir>/raw_chunks/
#         2. schreibt frames.csv nach <run_dir>/frames.csv
#     :param run_dir:         path to local data-dump-folder
#     :param buf_frames:      3D-array with N frames of the size H, W: (N,H,W) # TODO: why .npy-format?
#     :param ts_cam_ns:       timestamp: camera, nanoseconds
#     :param ts_host_s:       timestamp: host (receiver), seconds
#     :param delta_cam_ns:    timestamp: camera, delta between exposure, nanoseconds
#     :param delta_host_s:    timestamp: host, delta between two frames to be processed, seconds
#     :param host_proc_s:     timestamp: duration of the image-loop itself
#     :param count:           number of valid frames # TODO: Bedeutung? Wie kann das noch verbessert/exkaliert werden?
#     :param device_cfg_dump: camera configuration specific for cam in use
#     :param acq_cfg_dump:    TODO: as of now this config will be created in run_acquisition.py
#     :param chunk_cfg:       config for chunking --> see class above (class ChunkWriteConfig)
#     :return:                None
#     """
#
#     run_dir = Path(run_dir).resolve()
#     if not run_dir.exists():
#         raise FileNotFoundError(f"run_dir does not exist (must be created by layout): {run_dir}")
#
#     chunks_dir = run_dir / chunk_cfg.chunks_dirname
#     chunks_dir.mkdir(parents=True, exist_ok=True)
#     #
#     # run_dir.mkdir(parents=True, exist_ok=True)          # creates goal-directory per run
#     # chunks_dir = run_dir / chunk_cfg.chunks_dirname     # path to chunk-subfolder
#     # chunks_dir.mkdir(parents=True, exist_ok=True)       # creates chunk-subf.-directory
#
#     # ---------------
#     #   2) chunk-creation and -documentation
#     # ---------------
#     n = int(count)                                      # number of frames, ing
#     chunk_size = int(chunk_cfg.chunk_size)              # chunk-size from config, int=500 see class ChunkWriteConfig
#     num_chunks = (n + chunk_size - 1) // chunk_size     # calcs number of chunks, ie. 1999 frames: num_chunks = 4, frame 2000 will be in chunk-num 5
#
#     # CSV: frame_idx -> (chunk_id, index_in_chunk) + timestamps
#     # NOTE: im neuen Layout liegt frames.csv direkt im run_dir (RAW).
#     csv_path = run_dir / "frames.csv"
#     with csv_path.open("w", newline="", encoding="utf-8") as f:
#         w = csv.DictWriter(
#             f,
#             fieldnames=[                # content see above
#                 "frame_idx",
#                 "chunk_id",
#                 "index_in_chunk",
#                 "ts_cam_ns",
#                 "ts_host_receive_s",
#                 "delta_cam_ns",
#                 "delta_host_s",
#                 "host_proc_s",
#             ],
#         )
#         w.writeheader()
#
#         for c in range(num_chunks):                 # iteration over all chunks
#             s = c * chunk_size                      # start-index of current chunk
#             e = min(n, (c + 1) * chunk_size)        # end-index of current chunk, max=n
#             chunk = buf_frames[s:e]  # (K,H,W)      # extracts part of frame-array for current chunk -> writes current chunk
#
#             chunk_name = chunks_dir / f"chunk_{c:04d}.npy"  # creates file-name for current chunk
#             # uncompressed raw-ish array (fast)
#             np.save(chunk_name, chunk, allow_pickle=False)  # saves current chunk undre chunk-name as a .npy-file (NO PICKLE: safer & faster)
#
#             # CSV rows for this chunk
#             for i in range(s, e):       # iteration over all frames in current chunk
#                 w.writerow(             # formats all the demanded input
#                     {
#                         "frame_idx": i,
#                         "chunk_id": c,
#                         "index_in_chunk": i - s,
#                         "ts_cam_ns": int(ts_cam_ns[i]),
#                         "ts_host_receive_s": f"{float(ts_host_s[i]):.9f}",
#                         "delta_cam_ns": int(delta_cam_ns[i]),
#                         "delta_host_s": f"{float(delta_host_s[i]):.9f}",
#                         "host_proc_s": f"{float(host_proc_s[i]):.9f}",
#                     }
#                 )
#
#     # Kein run_manifest.json / config_snapshot.yaml mehr:
#     # - run_dir + chunk_*.npy + frames.csv sind für Reproduktion/Offline-CV ausreichend.
#     # - Inhalte der Konfiguration werden stattdessen in den (noch zu implementierenden)
#     #   Session/Skill/Run-Metadaten abgelegt.
#
#


"""

        HAT AM 11.02. super funktioniert, NICHT löschen!!!
        
"""

# import csv, json
# from dataclasses import dataclass
# from pathlib import Path
# from typing import Any, Dict
# import numpy as np
# import yaml
#
# @dataclass(frozen=True) # frozen=True: immutable dataclass
# class ChunkWriteConfig:
#     """
#     Description:
#         Creates an object that defines the size of the RAW-chunks. If a run includes 1999 frames, then four chunk-files will be created.
#         Frames 0-499 will be part of ``chunk_0000.npy``, 500-999 of ``chunk_0001.npy`` and so on.
#         The chunks will be dumped inside the run-subfolder ``raw_chunks``.
#     :param chunk_size:      frames per chunk
#     :param chunks_dirname:  subfolder inside run-folder where chunks will be placed
#     """
#     chunk_size: int = 500
#     chunks_dirname: str = "raw_chunks"
#
# def dump_raw_chunks_and_metadata(
#     run_dir: Path,
#     *,
#     buf_frames: np.ndarray,
#     ts_cam_ns: np.ndarray,
#     ts_host_s: np.ndarray,
#     delta_cam_ns: np.ndarray,
#     delta_host_s: np.ndarray,
#     host_proc_s: np.ndarray,
#     count: int,
#     device_cfg_dump: Dict[str, Any],
#     acq_cfg_dump: Dict[str, Any],
#     chunk_cfg: ChunkWriteConfig = ChunkWriteConfig(),
# ) -> None:
#     """
#     Description:
#         1. creates and writes ``config-snapshot.yaml``
#         2. creates and documents all the frames inside chunks
#         3. creates and writes ``manifest.json``
#     :param run_dir:         path to local data-dump-folder
#     :param buf_frames:      3D-array with N frames of the size H, W: (N,H,W) # TODO: why .npy-format?
#     :param ts_cam_ns:       timestamp: camera, nanoseconds
#     :param ts_host_s:       timestamp: host (receiver), seconds
#     :param delta_cam_ns:    timestamp: camera, delta between exposure, nanoseconds
#     :param delta_host_s:    timestamp: host, delta between two frames to be processed, seconds
#     :param host_proc_s:     timestamp: duration of the image-loop itself
#     :param count:           number of valid frames # TODO: Bedeutung? Wie kann das noch verbessert/exkaliert werden?
#     :param device_cfg_dump: camera configuration specific for cam in use
#     :param acq_cfg_dump:    TODO: as of now this config will be created in run_acquisition.py
#     :param chunk_cfg:       config for chunking --> see class above (class ChunkWriteConfig)
#     :return:                None
#     """
#     run_dir.mkdir(parents=True, exist_ok=True)          # creates goal-directory per run
#     chunks_dir = run_dir / chunk_cfg.chunks_dirname     # path to chunk-subfolder
#     meta_dir = run_dir / "metadata"                     # path to metadata-subfolder
#     chunks_dir.mkdir(parents=True, exist_ok=True)       # creates chunk-subf.-directory
#     meta_dir.mkdir(parents=True, exist_ok=True)         # creates metadata-subf.-directory
#
#     # ---------------
#     #   1) config-snapshot
#     # ---------------
#     with (meta_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f: # TODO: wo wirkd "config_snapshot.yaml" erstellt?
#         yaml.safe_dump(
#             {"device": device_cfg_dump, "acquisition": acq_cfg_dump},   # combines all metadata-configs into one
#             f,
#             sort_keys=False,            # following key order
#             allow_unicode=True,         # allows for unicode signs
#         )
#
#     # ---------------
#     #   2) chunk-creation and -documentation
#     # ---------------
#     n = int(count)                                      # number of frames, ing
#     chunk_size = int(chunk_cfg.chunk_size)              # chunk-size from config, int=500 see class ChunkWriteConfig
#     num_chunks = (n + chunk_size - 1) // chunk_size     # calcs number of chunks, ie. 1999 frames: num_chunks = 4, frame 2000 will be in chunk-num 5
#
#     # CSV: frame_idx -> (chunk_id, index_in_chunk) + timestamps
#     csv_path = meta_dir / "frames.csv"                  # path to csv
#     with csv_path.open("w", newline="", encoding="utf-8") as f:
#         w = csv.DictWriter(
#             f,
#             fieldnames=[                # content see above
#                 "frame_idx",
#                 "chunk_id",
#                 "index_in_chunk",
#                 "ts_cam_ns",
#                 "ts_host_receive_s",
#                 "delta_cam_ns",
#                 "delta_host_s",
#                 "host_proc_s",
#             ],
#         )
#         w.writeheader()
#
#         for c in range(num_chunks):                 # iteration over all chunks
#             s = c * chunk_size                      # start-index of current chunk
#             e = min(n, (c + 1) * chunk_size)        # end-index of current chunk, max=n
#             chunk = buf_frames[s:e]  # (K,H,W)      # extracts part of frame-array for current chunk -> writes current chunk
#
#             chunk_name = chunks_dir / f"chunk_{c:04d}.npy"  # creates file-name for current chunk
#             # uncompressed raw-ish array (fast)
#             np.save(chunk_name, chunk, allow_pickle=False)  # saves current chunk undre chunk-name as a .npy-file (NO PICKLE: safer & faster)
#
#             # CSV rows for this chunk
#             for i in range(s, e):       # iteration over all frames in current chunk
#                 w.writerow(             # formats all the demanded input
#                     {
#                         "frame_idx": i,
#                         "chunk_id": c,
#                         "index_in_chunk": i - s,
#                         "ts_cam_ns": int(ts_cam_ns[i]),
#                         "ts_host_receive_s": f"{float(ts_host_s[i]):.9f}",
#                         "delta_cam_ns": int(delta_cam_ns[i]),
#                         "delta_host_s": f"{float(delta_host_s[i]):.9f}",
#                         "host_proc_s": f"{float(host_proc_s[i]):.9f}",
#                     }
#                 )
#
#     # ---------------
#     #   3) manifest
#     # ---------------
#     manifest = {
#         "run_dir": str(run_dir),
#         "count_frames": n,
#         "frame_shape_hw": [int(buf_frames.shape[1]), int(buf_frames.shape[2])],
#         "dtype": str(buf_frames.dtype),
#         "chunk_size": chunk_size,
#         "num_chunks": num_chunks,
#         "chunks_dir": str(chunks_dir),
#         "csv": str(csv_path),
#     }
#     with (meta_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
#         json.dump(manifest, f, indent=2)
