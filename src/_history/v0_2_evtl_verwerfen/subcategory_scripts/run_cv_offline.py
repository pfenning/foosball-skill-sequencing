# import argparse
# import hashlib
# import json
# import os
# import platform
# import sys
# import time
# from dataclasses import asdict
# from pathlib import Path
# from typing import List, Dict, Any
#
# import cv2
# import inspect
# import numpy as np
#
# from foosball_skill_sequencing.computer_vision_3.cv_config import load_cv_configs
# from foosball_skill_sequencing.computer_vision_3.calibration_ref import resolve_active_calibration, load_combined_map
# from foosball_skill_sequencing.computer_vision_3.legacy_bridge_cv import load_legacy_cv_ops
# from foosball_skill_sequencing.computer_vision_3.pipeline import CvPipeline, FrameResult
# from foosball_skill_sequencing.computer_vision_3.cv_registry import (
#     write_active_cv_pointer, append_cv_index, write_local_json_artifact, ensure_local_subdirs
# )
# from foosball_skill_sequencing.common.paths import PathsLocalConfig
# from foosball_skill_sequencing.common.legacy_config import load_legacy_config
#
#
# def ensure_dir(p: Path) -> Path:
#     p.mkdir(parents=True, exist_ok=True)
#     return p
#
#
# def sha256_file(path: Path) -> str:
#     h = hashlib.sha256()
#     with path.open("rb") as f:
#         for chunk in iter(lambda: f.read(1024 * 1024), b""):
#             h.update(chunk)
#     return h.hexdigest()
#
#
# def sha256_text(text: str) -> str:
#     return hashlib.sha256(text.encode("utf-8")).hexdigest()
#
#
# def iter_pngs(frames_dir: Path) -> List[Path]:
#     frames_dir = Path(frames_dir)
#
#     if not frames_dir.exists():
#         raise FileNotFoundError(f"frames_dir existiert nicht: {frames_dir.resolve()}")
#     if not frames_dir.is_dir():
#         raise NotADirectoryError(f"frames_dir ist kein Ordner: {frames_dir.resolve()}")
#
#     # robust: PNG / png / Png / etc., optional rekursiv
#     exts = {".png"}  # normalized
#     files: List[Path] = []
#     for p in sorted(frames_dir.rglob("*")):  # rglob, falls imgs Unterordner hat
#         if p.is_file() and p.suffix.lower() in exts:
#             files.append(p)
#
#     return files
#
#
#
# def now_unix() -> float:
#     return time.time()
#
#
# def make_run_id() -> str:
#     return time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"
#
#
# def downscale_to_width(img_bgr: np.ndarray, max_width: int) -> np.ndarray:
#     if img_bgr.shape[1] <= max_width:
#         return img_bgr
#     scale = max_width / float(img_bgr.shape[1])
#     new_w = max_width
#     new_h = int(round(img_bgr.shape[0] * scale))
#     return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
#
#
# def draw_overlay(img_gray: np.ndarray, fr: FrameResult) -> np.ndarray:
#     out = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
#     for rr in fr.rods:
#         x = int(rr.x_line)
#         cv2.line(out, (x, 0), (x, out.shape[0] - 1), (0, 255, 255), 1)
#         y = int(round(rr.y_trans_px))
#         cv2.line(out, (max(0, x - 30), y), (min(out.shape[1] - 1, x + 30), y), (0, 255, 0), 2)
#         cv2.putText(
#             out,
#             f"{rr.rod_name} ang={rr.angle_deg:.1f}",
#             (min(out.shape[1] - 320, x + 5), max(18, y - 6)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.5,
#             (255, 255, 255),
#             1,
#             cv2.LINE_AA,
#         )
#
#     b = fr.ball
#     if b.present and b.x_c is not None and b.y_c is not None and b.w is not None and b.h is not None:
#         x1 = int(round(b.x_c - b.w / 2))
#         y1 = int(round(b.y_c - b.h / 2))
#         x2 = int(round(b.x_c + b.w / 2))
#         y2 = int(round(b.y_c + b.h / 2))
#         cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
#         conf = b.conf if b.conf is not None else -1.0
#         cv2.putText(out, f"ball conf={conf:.2f}", (x1, max(18, y1 - 6)),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
#
#     return out
#
# def resolve_frames_dir(frames_dir_arg: Path, data_root: Path) -> Path:
#     p = Path(frames_dir_arg)
#
#     # absolute path (incl. UNC) -> use as-is
#     if p.is_absolute():
#         if p.exists():
#             return p
#         raise FileNotFoundError(f"frames_dir existiert nicht (absolute): {p}")
#
#     # normalize: allow passing "data/..." even if data_root already points to ".../data"
#     parts = [s.lower() for s in p.parts]
#     if parts and parts[0] == "data":
#         p = Path(*p.parts[1:])
#
#     # primary: relative to data_root
#     cand1 = (Path(data_root) / p)
#     if cand1.exists():
#         return cand1
#
#     # fallback: repo-relative (cwd)
#     cand2 = p.resolve()
#     if cand2.exists():
#         return cand2
#
#     raise FileNotFoundError(
#         "frames_dir existiert nicht.\n"
#         f"  arg: {Path(frames_dir_arg)}\n"
#         f"  normalized: {p}\n"
#         f"  tried data_root-relative: {cand1}\n"
#         f"  tried repo-relative:      {cand2}\n"
#     )
#
# def imread_unicode(path: Path, flags: int = cv2.IMREAD_UNCHANGED):
#     """
#     Robust reading for Windows/UNC paths with non-ASCII characters.
#     Uses np.fromfile + cv2.imdecode to bypass cv2.imread path encoding issues.
#     """
#     try:
#         data = np.fromfile(str(path), dtype=np.uint8)
#         if data.size == 0:
#             return None
#         img = cv2.imdecode(data, flags)
#         return img
#     except Exception:
#         return None
#
# def should_abort_keypress() -> bool:
#     if os.name != "nt":
#         return False
#     import msvcrt
#     if msvcrt.kbhit():
#         ch = msvcrt.getch()
#         return ch in (b"q", b"Q")
#     return False
#
#
#
# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--frames_dir", "--frames-dir", dest="frames_dir", type=Path, required=True)
#     ap.add_argument("--configs_dir", "--configs-dir", dest="configs_dir", type=Path, default=Path("configs"))
#     ap.add_argument("--artifacts_dir", "--artifacts-dir", dest="artifacts_dir", type=Path, default=Path("artifacts"))
#     ap.add_argument("--timestamp_mode", "--timestamp-mode", dest="timestamp_mode", choices=["index", "wall"],
#                     default="index")
#     ap.add_argument(
#         "--legacy_cv_functions",
#         "--legacy-cv-functions",
#         dest="legacy_cv_functions",
#         type=Path,
#         default=None)
#     ap.add_argument(
#         "--legacy_cv_statedetection",
#         "--legacy-cv-statedetection",
#         dest="legacy_cv_statedetection",
#         type=Path,
#         default=None)
#
#     args = ap.parse_args()
#
#     # --- Load configs
#     rods_cfg, det_cfg, io_cfg = load_cv_configs(args.configs_dir / "cv")
#
#     # --- Load paths_local.yaml (existing)
#     paths_local = PathsLocalConfig.load(args.configs_dir / "paths_local.yaml")
#     processed_root = paths_local.data_root / "processed" / "runs_cv"
#
#     # --- Resolve active calibration (pointer-based)
#     calib = resolve_active_calibration(args.artifacts_dir)
#     combined_map = load_combined_map(calib.combined_map_path)
#     x_lines = calib.x_lines
#
#     # --- Legacy safe import
#     legacy_cfg = load_legacy_config(args.configs_dir)  # args.configs_dir = Path("configs")
#     ops = load_legacy_cv_ops(
#         cv_functions_path=legacy_cfg.legacy.cv_functions_py,
#         cv_statedetection_path=legacy_cfg.legacy.cv_statedetection_py,
#     )
#
#     phase_sig = str(inspect.signature(ops.phase_of_main_frequenz))
#     combine_sig = str(inspect.signature(ops.combine_angle_gray_phase_v4))
#
#     # --- ref_marker from YAML metadata
#     ref_marker = np.asarray(rods_cfg.ref_marker.values, dtype=np.float64)
#
#     pipeline = CvPipeline(
#         rods_cfg=rods_cfg,
#         det_cfg=det_cfg,
#         legacy_ops=ops,
#         ref_marker=ref_marker,
#         combined_map=combined_map,
#         x_lines=x_lines,
#         interpolation=cv2.INTER_LINEAR,
#         device="cuda:0",
#     )
#
#     # --- NEW CV run id (independent of calib)
#     run_id = make_run_id()
#
#     # --- Network output dirs
#     run_dir = processed_root / run_id
#     arrays_dir = ensure_dir(run_dir / "arrays")
#     images_dir = ensure_dir(run_dir / "images")
#     json_dir = ensure_dir(run_dir / "json")
#     processed_frames_dir = ensure_dir(run_dir / "processed_frames") if io_cfg.save_processed_frames else None
#
#     # --- Enumerate frames
#     frames_dir = resolve_frames_dir(args.frames_dir, paths_local.data_root)
#     frame_paths = iter_pngs(frames_dir)
#
#     # print("[DEBUG] frames_dir_arg:", args.frames_dir)
#     # print("[DEBUG] frames_dir_resolved:", frames_dir)
#     # print("[DEBUG] frames_dir exists:", frames_dir.exists())
#     # print("[DEBUG] frames_dir is_dir :", frames_dir.is_dir())
#     # print("[DEBUG] top-level entries:", [p.name for p in frames_dir.iterdir()][:10])
#     #
#     # print("[DEBUG] data_root:", paths_local.data_root)
#     # print("[DEBUG] data_root exists:", paths_local.data_root.exists())
#     # print("[DEBUG] data_root sample:", [p.name for p in paths_local.data_root.iterdir()][:10])
#
#     if not frame_paths:
#         raise FileNotFoundError(f"Keine PNGs in {args.frames_dir}")
#
#     file_list_text = "\n".join(str(p) for p in frame_paths)
#     frames_list_sha = sha256_text(file_list_text)
#
#     t_start = now_unix()
#
#     # --- metadata_cv.json (NETWORK, full provenance)
#     metadata_cv: Dict[str, Any] = {
#         "schema_version": "1.0.0",
#         "run_id": run_id,
#         "created_at_unix": t_start,
#         "finished_at_unix": None,
#         "status": "running",
#         "inputs": {
#             "frames_dir_arg": str(args.frames_dir),
#             "frames_dir_resolved": str(frames_dir),
#             "n_frames_discovered": len(frame_paths),
#             "frames_list_sha256": frames_list_sha,
#             "timestamp_mode": args.timestamp_mode,
#         },
#         "calibration": {
#             "active_pointer_path_primary": str(
#                 args.artifacts_dir / "calibrations" / "registry" / "active_calibration_pointer.json"),
#             "active_pointer_path_fallback": str(args.artifacts_dir / "registry" / "active_calibration_pointer.json"),
#             "calib_id": calib.calib_id,
#             "calib_dir": str(calib.calib_dir),
#             "artifacts": {
#                 "combined_map_path": str(calib.combined_map_path),
#                 "combined_map_sha256": sha256_file(calib.combined_map_path),
#                 "x_lines_json_path": str(calib.calib_dir / "json" / "x_lines.json"),
#                 "x_lines_json_sha256": sha256_file(calib.calib_dir / "json" / "x_lines.json"),
#             },
#             "x_lines": x_lines,
#         },
#         "configs": {
#             "paths_local_yaml": str(args.configs_dir / "paths_local.yaml"),
#             "rods_and_markers": rods_cfg.model_dump(),
#             "detection": det_cfg.model_dump(),
#             "io": io_cfg.model_dump(),
#         },
#         "legacy": {
#             "legacy_yaml": str((args.configs_dir / "legacy.yaml").resolve()),
#             "legacy_api_signatures": {
#                 "phase_of_main_frequenz": phase_sig,
#                 "combine_angle_gray_phase_v4": combine_sig,
#             },
#             "cv_functions_path": str(legacy_cfg.legacy.cv_functions_py),
#             "cv_statedetection_path": str(legacy_cfg.legacy.cv_statedetection_py),
#             "import_mode": "functions_only",
#             "functions": [
#                 "find_barcode",
#                 "combine_angle_gray_phase_v4",
#                 "decode_grycode",
#                 "phase_of_main_frequenz",
#                 ],
#         },
#         "environment": {
#             "python": sys.version,
#             "platform": platform.platform(),
#         },
#         "outputs": {
#             "run_dir": str(run_dir),
#             "arrays_dir": str(arrays_dir),
#             "images_dir": str(images_dir),
#             "json_dir": str(json_dir),
#             "processed_frames_dir": str(processed_frames_dir) if processed_frames_dir else None,
#         }
#     }
#     (run_dir / "metadata_cv.json").write_text(json.dumps(metadata_cv, indent=2, ensure_ascii=False), encoding="utf-8")
#
#     # --- Process frames
#     def ts_for(i: int) -> float:
#         return float(i) if args.timestamp_mode == "index" else now_unix()
#
#     results: List[FrameResult] = []
#     docs_saved = 0
#
#     bad_reads = 0
#     bad_read_examples = []
#
#     for i, p in enumerate(frame_paths):
#         if should_abort_keypress():
#             metadata_cv["status"] = "aborted"
#             break
#
#         img = imread_unicode(p, cv2.IMREAD_UNCHANGED)
#         if img is None:
#             bad_reads += 1
#             if len(bad_read_examples) < 20:
#                 bad_read_examples.append(str(p))
#             continue
#         img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
#
#         fr = pipeline.process_frame(img_gray=img_gray, frame_idx=i, timestamp=ts_for(i))
#         results.append(fr)
#
#         # optional: save processed frames
#         if io_cfg.save_processed_frames and processed_frames_dir is not None:
#             img_cal = cv2.remap(img_gray, combined_map, None, cv2.INTER_LINEAR)
#             cv2.imwrite(str(processed_frames_dir / f"frame_{i:06d}.png"), img_cal)
#
#         # frame-by-frame documentation to NETWORK
#         if io_cfg.save_frame_by_frame_docs and io_cfg.docs_every_n > 0 and (i % io_cfg.docs_every_n == 0):
#             img_cal = cv2.remap(img_gray, combined_map, None, cv2.INTER_LINEAR)
#             overlay = draw_overlay(img_cal, fr)
#             cv2.imwrite(str(images_dir / f"doc_frame_{i:06d}_overlay.png"), overlay)
#             docs_saved += 1
#
#     if not results:
#         raise RuntimeError("Keine Frames verarbeitet.")
#
#     # --- arrays
#     n_frames = len(results)
#     n_rods = len(results[0].rods)
#
#     y_trans = np.zeros((n_frames, n_rods), dtype=np.float32)
#     angle = np.zeros((n_frames, n_rods), dtype=np.float32)
#     angle_gray = np.zeros((n_frames, n_rods), dtype=np.float32)
#     angle_gray_cut = np.zeros((n_frames, n_rods), dtype=np.float32)
#
#     ball_xywhc = np.full((n_frames, 5), np.nan, dtype=np.float32)
#     ball_present = np.zeros((n_frames,), dtype=np.uint8)
#
#     for fi, fr in enumerate(results):
#         for ri, rr in enumerate(fr.rods):
#             y_trans[fi, ri] = rr.y_trans_px
#             angle[fi, ri] = rr.angle_deg
#             angle_gray[fi, ri] = rr.angle_gray_deg
#             angle_gray_cut[fi, ri] = rr.angle_gray_cut_deg
#
#         b = fr.ball
#         if b.present:
#             ball_present[fi] = 1
#             ball_xywhc[fi, 0] = b.x_c if b.x_c is not None else np.nan
#             ball_xywhc[fi, 1] = b.y_c if b.y_c is not None else np.nan
#             ball_xywhc[fi, 2] = b.w if b.w is not None else np.nan
#             ball_xywhc[fi, 3] = b.h if b.h is not None else np.nan
#             ball_xywhc[fi, 4] = b.conf if b.conf is not None else np.nan
#
#     if io_cfg.save_arrays:
#         np.save(arrays_dir / "y_trans_px.npy", y_trans)
#         np.save(arrays_dir / "angle_deg.npy", angle)
#         np.save(arrays_dir / "angle_gray_deg.npy", angle_gray)
#         np.save(arrays_dir / "angle_gray_cut_deg.npy", angle_gray_cut)
#         np.save(arrays_dir / "ball_xywhc.npy", ball_xywhc)
#         np.save(arrays_dir / "ball_present.npy", ball_present)
#
#     # --- summary_cv.json
#     if io_cfg.save_summary_json:
#         summary = {
#             "schema_version": "1.0.0",
#             "run_id": run_id,
#             "n_frames_processed": n_frames,
#             "n_rods": n_rods,
#             "docs_saved_count": docs_saved,
#             "docs_every_n": io_cfg.docs_every_n if io_cfg.save_frame_by_frame_docs else None,
#             "processed_frames_saved": bool(io_cfg.save_processed_frames),
#             "ball_detected_frames": int(ball_present.sum()),
#             "y_trans_px_minmax": [float(np.nanmin(y_trans)), float(np.nanmax(y_trans))],
#             "angle_deg_minmax": [float(np.nanmin(angle)), float(np.nanmax(angle))],
#             "bad_frames_unreadable": bad_reads,
#             "bad_frames_examples": bad_read_examples,
#
#         }
#         summary_path = json_dir / "summary_cv.json"
#         summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
#     else:
#         summary_path = None
#
#     # --- finalize metadata network
#     t_end = now_unix()
#     metadata_cv["finished_at_unix"] = t_end
#     metadata_cv["status"] = "finished"
#     metadata_cv["inputs"]["n_frames_processed"] = n_frames
#     metadata_cv["outputs"]["docs_saved_count"] = docs_saved
#
#     produced_hashes: Dict[str, str] = {}
#     # essential produced artifacts
#     produced_hashes[str(run_dir / "metadata_cv.json")] = sha256_file(run_dir / "metadata_cv.json")
#     if summary_path and summary_path.exists():
#         produced_hashes[str(summary_path)] = sha256_file(summary_path)
#     for fname in ["y_trans_px.npy", "angle_deg.npy", "ball_xywhc.npy", "ball_present.npy"]:
#         fpath = arrays_dir / fname
#         if fpath.exists():
#             produced_hashes[str(fpath)] = sha256_file(fpath)
#     metadata_cv["outputs"]["sha256"] = produced_hashes
#
#     (run_dir / "metadata_cv.json").write_text(json.dumps(metadata_cv, indent=2, ensure_ascii=False), encoding="utf-8")
#
#     # --- LOCAL lightweight provenance pointer + previews
#     if io_cfg.write_local_registry:
#         # Subdirs lokal anlegen (arrays/images/json)
#         local_dirs = ensure_local_subdirs(args.artifacts_dir, run_id)
#         write_active_cv_pointer(args.artifacts_dir, run_id)
#
#         local_payload: Dict[str, Any] = {
#             "schema_version": "1.0.0",
#             "run_id": run_id,
#             "created_at_unix": t_start,
#             "finished_at_unix": t_end,
#             "status": "finished",
#
#             # zentrale Referenz: wo liegen die großen Artefakte?
#             "network_run_dir": str(run_dir),
#
#             # calibration provenance (nur Referenz)
#             "calib_id": calib.calib_id,
#             "calib_dir": str(calib.calib_dir),
#
#             # hashes der configs (leicht, aber reproduzierbar)
#             "configs_hashes": {
#                 "rods_and_markers_sha256": sha256_text(json.dumps(rods_cfg.model_dump(), sort_keys=True)),
#                 "detection_sha256": sha256_text(json.dumps(det_cfg.model_dump(), sort_keys=True)),
#                 "io_sha256": sha256_text(json.dumps(io_cfg.model_dump(), sort_keys=True)),
#                 "paths_local_yaml": str(args.configs_dir / "paths_local.yaml"),
#             },
#
#             # Input-Nachweis ohne Payload-Explosion
#             "inputs": {
#                 "frames_dir": str(args.frames_dir),
#                 "n_frames_processed": n_frames,
#                 "frames_list_sha256": frames_list_sha,
#                 "n_frames_unreadable": bad_reads,
#                 "unreadable_examples": bad_read_examples,
#
#             },
#
#             # Output-Nachweis (Hashes wichtiger Netzwerkdateien)
#             "produced_hashes": produced_hashes,
#         }
#
#         # lokal: json/metadata_cv_local.json
#         write_local_json_artifact(args.artifacts_dir, run_id, "metadata_cv_local.json", local_payload)
#
#         # optional: lokale summary (ohne frame-by-frame)
#         write_local_json_artifact(args.artifacts_dir, run_id, "summary_cv_local.json", {
#             "schema_version": "1.0.0",
#             "run_id": run_id,
#             "n_frames_processed": n_frames,
#             "n_rods": n_rods,
#             "ball_detected_frames": int(ball_present.sum()),
#             "docs_saved_count_network": docs_saved,
#             "processed_frames_saved_network": bool(io_cfg.save_processed_frames),
#         })
#
#         # lokaler Index (registry/cv_runs_index.jsonl)
#         append_cv_index(args.artifacts_dir, {
#             "run_id": run_id,
#             "created_at_unix": t_start,
#             "network_run_dir": str(run_dir),
#             "calib_id": calib.calib_id,
#             "n_frames_processed": n_frames,
#             "ball_detected_frames": int(ball_present.sum()),
#         })
#
#         # lokale “Preview” Bilder: in artifacts/cv/cv_<run_id>/images/
#         if io_cfg.write_local_previews:
#             jpeg_q = int(io_cfg.local_preview_jpeg_quality)
#             max_w = int(io_cfg.local_preview_max_width)
#
#             picks = [0, n_frames // 2, n_frames - 1]
#             names = ["doc_first_overlay.jpg", "doc_mid_overlay.jpg", "doc_last_overlay.jpg"]
#
#             for fi, name in zip(picks, names):
#                 src_path = frame_paths[results[fi].frame_idx]
#                 img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
#                 img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
#                 img_cal = cv2.remap(img_gray, combined_map, None, cv2.INTER_LINEAR)
#                 overlay = draw_overlay(img_cal, results[fi])
#                 overlay = downscale_to_width(overlay, max_w)
#                 cv2.imwrite(
#                     str(local_dirs["images"] / name),
#                     overlay,
#                     [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_q],
#                 )
#
#
# if __name__ == "__main__":
#     main()

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

import cv2
import numpy as np

from foosball_skill_sequencing.common.paths import PathsLocalConfig
from foosball_skill_sequencing.common.legacy_config import load_legacy_config
from foosball_skill_sequencing.computer_vision_3.cv_config import load_cv_configs
from foosball_skill_sequencing.computer_vision_3.calibration_ref import resolve_active_calibration, load_combined_map
from foosball_skill_sequencing.computer_vision_3.legacy_bridge_cv import load_legacy_cv_ops
from foosball_skill_sequencing.computer_vision_3.pipeline import CvPipeline, FrameResult

from foosball_skill_sequencing.computer_vision_3.cv_registry import (
    write_active_cv_pointer,
    append_cv_index,
    write_local_json_artifact,
    ensure_local_subdirs,
)


# ------------------------------
# IO helpers
# ------------------------------

def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now_unix() -> float:
    return time.time()


def make_run_id() -> str:
    # CV-run ID unabhängig von Calibration ID
    return time.strftime("%Y%m%d_%H%M%S") + f"_{os.getpid()}"


def resolve_frames_dir(frames_dir_arg: Path, data_root: Path) -> Path:
    """
    FDM-konform:
      - absolute/UNC wird direkt genutzt
      - relative Pfade werden relativ zu data_root interpretiert
      - optional: erlaubt 'data/...' Prefix, auch wenn data_root bereits auf .../data zeigt
    """
    p = Path(frames_dir_arg)

    if p.is_absolute():
        if p.exists():
            return p
        raise FileNotFoundError(f"frames_dir existiert nicht (absolute): {p}")

    parts = [s.lower() for s in p.parts]
    if parts and parts[0] == "data":
        p = Path(*p.parts[1:])

    cand1 = Path(data_root) / p
    if cand1.exists():
        return cand1

    cand2 = p.resolve()
    if cand2.exists():
        return cand2

    raise FileNotFoundError(
        "frames_dir existiert nicht.\n"
        f"  arg: {Path(frames_dir_arg)}\n"
        f"  normalized: {p}\n"
        f"  tried data_root-relative: {cand1}\n"
        f"  tried repo-relative:      {cand2}\n"
    )


def iter_pngs(frames_dir: Path) -> List[Path]:
    frames_dir = Path(frames_dir)
    if not frames_dir.exists():
        raise FileNotFoundError(f"frames_dir existiert nicht: {frames_dir}")
    if not frames_dir.is_dir():
        raise NotADirectoryError(f"frames_dir ist kein Ordner: {frames_dir}")

    out: List[Path] = []
    for p in sorted(frames_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() == ".png":
            out.append(p)
    return out


def imread_unicode(path: Path, flags: int = cv2.IMREAD_UNCHANGED):
    """
    Robust gegen UNC/Unicode-Pfade: np.fromfile + cv2.imdecode statt cv2.imread.
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        img = cv2.imdecode(data, flags)
        return img
    except Exception:
        return None


def downscale_to_width(img_bgr: np.ndarray, max_width: int) -> np.ndarray:
    if img_bgr.shape[1] <= max_width:
        return img_bgr
    scale = max_width / float(img_bgr.shape[1])
    new_w = int(max_width)
    new_h = int(round(img_bgr.shape[0] * scale))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def draw_overlay(img_gray: np.ndarray, fr: FrameResult) -> np.ndarray:
    out = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    for rr in fr.rods:
        x = int(rr.x_line)
        cv2.line(out, (x, 0), (x, out.shape[0] - 1), (0, 255, 255), 1)

        y = int(round(rr.y_trans_px + rr.y_trans_px * 0.0))  # y_trans ist Offset; Visualisierung: nur Text/Marker
        # Für Dokumentation: y_trans als Text an x_line
        cv2.putText(
            out,
            f"{rr.rod_name} y={rr.y_trans_px:.1f} ang={rr.angle_deg:.1f}",
            (min(out.shape[1] - 520, x + 5), 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    b = fr.ball
    if getattr(b, "present", False) and b.x_c is not None and b.y_c is not None and b.w is not None and b.h is not None:
        x1 = int(round(b.x_c - b.w / 2))
        y1 = int(round(b.y_c - b.h / 2))
        x2 = int(round(b.x_c + b.w / 2))
        y2 = int(round(b.y_c + b.h / 2))
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 0, 0), 2)
        conf = float(b.conf) if b.conf is not None else -1.0
        cv2.putText(
            out,
            f"ball conf={conf:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return out


# ------------------------------
# Main
# ------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", "--frames-dir", dest="frames_dir", type=Path, required=True)
    ap.add_argument("--configs_dir", "--configs-dir", dest="configs_dir", type=Path, default=Path("configs"))
    ap.add_argument("--artifacts_dir", "--artifacts-dir", dest="artifacts_dir", type=Path, default=Path("artifacts"))
    ap.add_argument("--timestamp_mode", "--timestamp-mode", dest="timestamp_mode", choices=["index", "wall"], default="index")
    args = ap.parse_args()

    # --- Load configs
    rods_cfg, det_cfg, io_cfg = load_cv_configs(args.configs_dir / "cv")

    # --- Load paths_local.yaml (points to UNC data root)
    paths_local = PathsLocalConfig.load(args.configs_dir / "paths_local.yaml")
    data_root = paths_local.data_root
    processed_root = data_root / "processed" / "runs_cv"

    # --- Resolve frames dir relative to data_root
    frames_dir = resolve_frames_dir(args.frames_dir, data_root)

    # --- Resolve active calibration (pointer-based)
    calib = resolve_active_calibration(args.artifacts_dir)
    combined_map = load_combined_map(calib.combined_map_path)
    x_lines = calib.x_lines

    # --- Legacy config (configs/legacy.yaml)
    legacy_cfg = load_legacy_config(args.configs_dir)

    ops = load_legacy_cv_ops(
        cv_functions_path=Path(legacy_cfg.legacy.cv_functions_py),
        cv_statedetection_path=Path(legacy_cfg.legacy.cv_statedetection_py),
    )

    # --- ref_marker from YAML metadata
    ref_marker = np.asarray(rods_cfg.ref_marker.values, dtype=np.float32)

    pipeline = CvPipeline(
        rods_cfg=rods_cfg,
        det_cfg=det_cfg,
        legacy_ops=ops,
        ref_marker=ref_marker,
        combined_map=combined_map,
        x_lines=x_lines,
        interpolation=cv2.INTER_LINEAR,
        device="cuda:0",
    )

    # --- New CV run id
    run_id = make_run_id()

    # --- Network output dirs
    run_dir = ensure_dir(processed_root / run_id)
    arrays_dir = ensure_dir(run_dir / "arrays")
    images_dir = ensure_dir(run_dir / "images")
    json_dir = ensure_dir(run_dir / "json")

    processed_frames_dir: Optional[Path] = None
    if bool(getattr(io_cfg, "save_processed_frames", False)):
        processed_frames_dir = ensure_dir(run_dir / "processed_frames")

    # --- Enumerate frames
    frame_paths = iter_pngs(frames_dir)
    if not frame_paths:
        raise FileNotFoundError(f"Keine PNGs in {frames_dir}")

    file_list_text = "\n".join(str(p) for p in frame_paths)
    frames_list_sha = sha256_text(file_list_text)

    t_start = now_unix()

    # --- metadata_cv.json (NETWORK)
    cvs_mod = ops.cv_statedetection_mod
    cvf_mod = ops.cv_functions_mod

    metadata_cv: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "run_id": run_id,
        "created_at_unix": t_start,
        "finished_at_unix": None,
        "status": "running",
        "inputs": {
            "frames_dir_arg": str(args.frames_dir),
            "frames_dir_resolved": str(frames_dir),
            "n_frames_discovered": len(frame_paths),
            "frames_list_sha256": frames_list_sha,
            "timestamp_mode": args.timestamp_mode,
        },
        "calibration": {
            "active_pointer_path_primary": str(Path(args.artifacts_dir) / "calibrations" / "registry" / "active_calibration_pointer.json"),
            "active_pointer_path_fallback": str(Path(args.artifacts_dir) / "registry" / "active_calibration_pointer.json"),
            "calib_id": calib.calib_id,
            "calib_dir": str(calib.calib_dir),
            "artifacts": {
                "combined_map_path": str(calib.combined_map_path),
                "combined_map_sha256": sha256_file(calib.combined_map_path),
            },
            "x_lines": x_lines,
        },
        "configs": {
            "paths_local_yaml": str(Path(args.configs_dir) / "paths_local.yaml"),
            "rods_and_markers": rods_cfg.model_dump(),
            "detection": det_cfg.model_dump(),
            "io": io_cfg.model_dump(),
        },
        "legacy": {
            "cv_functions": {
                "path": str(legacy_cfg.legacy.cv_functions_py),
                "sha256": sha256_file(Path(legacy_cfg.legacy.cv_functions_py)),
                "import_mode": "full_module",
                "used_functions": ["decode_grycode", "phase_of_main_frequenz"],
            },
            "cv_statedetection": {
                "path": str(legacy_cfg.legacy.cv_statedetection_py),
                "sha256": sha256_file(Path(legacy_cfg.legacy.cv_statedetection_py)),
                "import_mode": "functions_only",
                "used_functions": ["combine_angle_gray_phase_v4"],
                "function_only_names": getattr(ops.cv_statedetection_mod, "__function_only_names__", None),
                "legacy_source": getattr(ops.cv_statedetection_mod, "__legacy_source__", None),
            },
            "algorithm_notes": {
                "translation": "ref_marker_xcorr (FDM)",
                "rotation": "legacy_graycode_phase + combine_angle_gray_phase_v4",
                "legacy_find_barcode_used": False
            },
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
        },
        "outputs": {
            "data_root": str(data_root),
            "run_dir": str(run_dir),
            "arrays_dir": str(arrays_dir),
            "images_dir": str(images_dir),
            "json_dir": str(json_dir),
            "processed_frames_dir": str(processed_frames_dir) if processed_frames_dir else None,
        },
        "quality": {
            "unreadable_frames_count": 0,
            "unreadable_frames_examples": [],
        },
    }

    (run_dir / "metadata_cv.json").write_text(json.dumps(metadata_cv, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- Process frames
    def ts_for(i: int) -> float:
        return float(i) if args.timestamp_mode == "index" else now_unix()

    results: List[FrameResult] = []
    docs_saved = 0
    bad_reads = 0
    bad_read_examples: List[str] = []

    save_docs = bool(getattr(io_cfg, "save_frame_by_frame_docs", False))
    docs_every_n = int(getattr(io_cfg, "docs_every_n", 50))
    write_local_registry = bool(getattr(io_cfg, "write_local_registry", True))
    write_local_previews = bool(getattr(io_cfg, "write_local_previews", True))
    local_preview_max_width = int(getattr(io_cfg, "local_preview_max_width", 1400))
    local_preview_jpeg_quality = int(getattr(io_cfg, "local_preview_jpeg_quality", 90))

    for i, p in enumerate(frame_paths):
        img = imread_unicode(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            bad_reads += 1
            if len(bad_read_examples) < 20:
                bad_read_examples.append(str(p))
            continue

        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        fr = pipeline.process_frame(img_gray=img_gray, frame_idx=i, timestamp=ts_for(i))
        results.append(fr)

        # optional: store processed frames (kalibriert)
        if processed_frames_dir is not None:
            img_cal = cv2.remap(img_gray, combined_map, None, cv2.INTER_LINEAR)
            cv2.imwrite(str(processed_frames_dir / f"frame_{i:06d}.png"), img_cal)

        # frame-by-frame docs (NETWORK)
        if save_docs and docs_every_n > 0 and (i % docs_every_n == 0):
            img_cal = cv2.remap(img_gray, combined_map, None, cv2.INTER_LINEAR)
            overlay = draw_overlay(img_cal, fr)
            cv2.imwrite(str(images_dir / f"doc_frame_{i:06d}_overlay.png"), overlay)
            docs_saved += 1

    if not results:
        raise RuntimeError("Keine Frames verarbeitet (alle unlesbar oder leer).")

    # --- arrays
    n_frames = len(results)
    n_rods = len(results[0].rods)

    y_trans = np.zeros((n_frames, n_rods), dtype=np.float32)
    angle = np.zeros((n_frames, n_rods), dtype=np.float32)
    angle_gray = np.zeros((n_frames, n_rods), dtype=np.float32)
    angle_gray_cut = np.zeros((n_frames, n_rods), dtype=np.float32)

    ball_xywhc = np.full((n_frames, 5), np.nan, dtype=np.float32)
    ball_present = np.zeros((n_frames,), dtype=np.uint8)

    for fi, fr in enumerate(results):
        for ri, rr in enumerate(fr.rods):
            y_trans[fi, ri] = rr.y_trans_px
            angle[fi, ri] = rr.angle_deg
            angle_gray[fi, ri] = rr.angle_gray_deg
            angle_gray_cut[fi, ri] = rr.angle_gray_cut_deg

        b = fr.ball
        if getattr(b, "present", False):
            ball_present[fi] = 1
            ball_xywhc[fi, 0] = b.x_c if b.x_c is not None else np.nan
            ball_xywhc[fi, 1] = b.y_c if b.y_c is not None else np.nan
            ball_xywhc[fi, 2] = b.w if b.w is not None else np.nan
            ball_xywhc[fi, 3] = b.h if b.h is not None else np.nan
            ball_xywhc[fi, 4] = b.conf if b.conf is not None else np.nan

    if bool(getattr(io_cfg, "save_arrays", True)):
        np.save(arrays_dir / "y_trans_px.npy", y_trans)
        np.save(arrays_dir / "angle_deg.npy", angle)
        np.save(arrays_dir / "angle_gray_deg.npy", angle_gray)
        np.save(arrays_dir / "angle_gray_cut_deg.npy", angle_gray_cut)
        np.save(arrays_dir / "ball_xywhc.npy", ball_xywhc)
        np.save(arrays_dir / "ball_present.npy", ball_present)

    # --- summary_cv.json (NETWORK)
    summary_path: Optional[Path] = None
    if bool(getattr(io_cfg, "save_summary_json", True)):
        summary = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "n_frames_discovered": len(frame_paths),
            "n_frames_processed": n_frames,
            "n_frames_unreadable": bad_reads,
            "n_rods": n_rods,
            "docs_saved_count": docs_saved,
            "docs_every_n": docs_every_n if save_docs else None,
            "processed_frames_saved": processed_frames_dir is not None,
            "ball_detected_frames": int(ball_present.sum()),
            "y_trans_px_minmax": [float(np.nanmin(y_trans)), float(np.nanmax(y_trans))],
            "angle_deg_minmax": [float(np.nanmin(angle)), float(np.nanmax(angle))],
        }
        summary_path = json_dir / "summary_cv.json"
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- finalize metadata network
    t_end = now_unix()
    metadata_cv["finished_at_unix"] = t_end
    metadata_cv["status"] = "finished"
    metadata_cv["inputs"]["n_frames_processed"] = n_frames
    metadata_cv["quality"]["unreadable_frames_count"] = bad_reads
    metadata_cv["quality"]["unreadable_frames_examples"] = bad_read_examples
    metadata_cv["outputs"]["docs_saved_count"] = docs_saved

    produced_hashes: Dict[str, str] = {}
    produced_hashes[str(run_dir / "metadata_cv.json")] = sha256_file(run_dir / "metadata_cv.json")
    if summary_path and summary_path.exists():
        produced_hashes[str(summary_path)] = sha256_file(summary_path)

    for fname in ["y_trans_px.npy", "angle_deg.npy", "ball_xywhc.npy", "ball_present.npy"]:
        fpath = arrays_dir / fname
        if fpath.exists():
            produced_hashes[str(fpath)] = sha256_file(fpath)

    metadata_cv["outputs"]["sha256"] = produced_hashes
    (run_dir / "metadata_cv.json").write_text(json.dumps(metadata_cv, indent=2, ensure_ascii=False), encoding="utf-8")

    # --- LOCAL lightweight provenance pointer + previews
    if write_local_registry:
        local_dirs = ensure_local_subdirs(args.artifacts_dir, run_id)  # expects arrays/images/json structure
        write_active_cv_pointer(args.artifacts_dir, run_id)

        local_payload: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "run_id": run_id,
            "created_at_unix": t_start,
            "finished_at_unix": t_end,
            "status": "finished",

            "network_run_dir": str(run_dir),

            # calibration provenance
            "calib_id": calib.calib_id,
            "calib_dir": str(calib.calib_dir),

            # lightweight reproducibility hashes
            "configs_hashes": {
                "rods_and_markers_sha256": sha256_text(json.dumps(rods_cfg.model_dump(), sort_keys=True)),
                "detection_sha256": sha256_text(json.dumps(det_cfg.model_dump(), sort_keys=True)),
                "io_sha256": sha256_text(json.dumps(io_cfg.model_dump(), sort_keys=True)),
                "paths_local_yaml": str(Path(args.configs_dir) / "paths_local.yaml"),
            },

            "inputs": {
                "frames_dir_arg": str(args.frames_dir),
                "frames_dir_resolved": str(frames_dir),
                "n_frames_processed": n_frames,
                "frames_list_sha256": frames_list_sha,
                "n_frames_unreadable": bad_reads,
            },

            "produced_hashes": produced_hashes,
        }

        # lokal: json/metadata_cv_local.json
        write_local_json_artifact(args.artifacts_dir, run_id, "metadata_cv_local.json", local_payload)

        # lokaler Index
        append_cv_index(args.artifacts_dir, {
            "run_id": run_id,
            "created_at_unix": t_start,
            "network_run_dir": str(run_dir),
            "calib_id": calib.calib_id,
            "n_frames_processed": n_frames,
            "ball_detected_frames": int(ball_present.sum()),
            "unreadable_frames": bad_reads,
        })

        # lokale Preview-Bilder (3 Stück)
        if write_local_previews:
            picks = [0, n_frames // 2, n_frames - 1]
            names = ["doc_first_overlay.jpg", "doc_mid_overlay.jpg", "doc_last_overlay.jpg"]

            for fi, name in zip(picks, names):
                # wir nutzen originalen Frame-Pfad über FrameIndex (fi entspricht processed order, nicht file index)
                # daher: direkt aus results[fi].frame_idx den Index in frame_paths
                src_idx = int(results[fi].frame_idx)
                if src_idx < 0 or src_idx >= len(frame_paths):
                    continue

                src_path = frame_paths[src_idx]
                img0 = imread_unicode(src_path, cv2.IMREAD_UNCHANGED)
                if img0 is None:
                    continue

                img_gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0
                img_cal0 = cv2.remap(img_gray0, combined_map, None, cv2.INTER_LINEAR)
                overlay = draw_overlay(img_cal0, results[fi])
                overlay = downscale_to_width(overlay, local_preview_max_width)

                cv2.imwrite(
                    str(Path(local_dirs["images"]) / name),
                    overlay,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(local_preview_jpeg_quality)],
                )


if __name__ == "__main__":
    main()
