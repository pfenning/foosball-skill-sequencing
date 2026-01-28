# src/foosball_skill_sequencing/acquisition/frame_writer.py
from __future__ import annotations
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, TextIO

import cv2
import numpy as np
import yaml

@dataclass
class FrameMeta:
    frame_idx: int
    ts_cam_ns: int
    ts_host_receive_s: float
    delta_host_s: float
    delta_cam_ns: int
    host_proc_s: float

class RawRunWriter:
    def __init__(self, run_dir: Path, *, png_compression: int = 3):
        self.run_dir = run_dir
        self.frames_dir = run_dir / "raw_frames"
        self.meta_dir = run_dir / "metadata"
        self.png_compression = int(png_compression)

        self._csv_f: Optional[TextIO] = None
        self._csv_w: Optional[csv.DictWriter] = None
        self._count_frames: int = 0

    def open(self) -> None:
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        self._csv_f = (self.meta_dir / "frames.csv").open("w", newline="", encoding="utf-8")
        self._csv_w = csv.DictWriter(
            self._csv_f,
            fieldnames=[
                "frame_idx",
                "ts_cam_ns",
                "ts_host_receive_s",
                "delta_host_s",
                "delta_cam_ns",
                "host_proc_s",
                "rel_path",
            ],
        )
        self._csv_w.writeheader()

    def close(self) -> None:
        if self._csv_f:
            self._csv_f.close()
        self._csv_f = None
        self._csv_w = None

    def write_frame(self, img: np.ndarray, meta: FrameMeta) -> None:
        rel = Path("raw_frames") / f"frame_{meta.frame_idx:06d}.png"
        abs_path = self.run_dir / rel

        # PNG write
        ok = cv2.imwrite(
            str(abs_path),
            img,
            [cv2.IMWRITE_PNG_COMPRESSION, self.png_compression],
        )
        if not ok:
            raise IOError(f"cv2.imwrite failed: {abs_path}")

        assert self._csv_w is not None
        self._csv_w.writerow(
            {
                "frame_idx": meta.frame_idx,
                "ts_cam_ns": meta.ts_cam_ns,
                "ts_host_receive_s": f"{meta.ts_host_receive_s:.9f}",
                "delta_host_s": f"{meta.delta_host_s:.9f}",
                "delta_cam_ns": meta.delta_cam_ns,
                "host_proc_s": f"{meta.host_proc_s:.9f}",
                "rel_path": rel.as_posix(),
            }
        )
        self._count_frames += 1

    def write_config_snapshot(self, cfg: dict) -> None:
        with (self.meta_dir / "config_snapshot.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    def write_manifest(self, manifest: dict) -> None:
        with (self.meta_dir / "run_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    @property
    def frame_count(self) -> int:
        return self._count_frames
