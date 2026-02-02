# scripts/run_acquisition.py
from __future__ import annotations
import argparse
from datetime import datetime
from pathlib import Path
import yaml

# config-setups
from foosball_skill_sequencing.acquisition.camera_config import AcquisitionConfig
from foosball_skill_sequencing.acquisition.basler_camera.basler_config import BaslerConfig
# functions for acquisition itself
from foosball_skill_sequencing.acquisition.basler_camera.basler_device import BaslerDevice
from foosball_skill_sequencing.acquisition.frame_grabber import FrameGrabber
# functions for commiting run onto network
from foosball_skill_sequencing.acquisition.commit import commit_run_with_png_conversion


# from foosball_skill_sequencing.acquisition.frame_buffer import FrameBuffer
# from foosball_skill_sequencing.acquisition.frame_writer import RawRunWriter, FrameMeta
# from foosball_skill_sequencing.acquisition.commit import commit_run_to_network

def load_paths(paths_local_yaml: Path) -> tuple[Path, Path]:
    data = yaml.safe_load(paths_local_yaml.read_text(encoding="utf-8"))
    network_root = Path(data["network_data_path"]["raw_data_root"])
    local_root = Path(data["intermediate_local_data_path"]["data_root"])
    return local_root, network_root


def make_local_run_dir(local_root: Path, run_id: str) -> Path:
    if local_root.name.lower() == "raw":
        return local_root / run_id
    return local_root / "raw" / run_id


def main() -> int:
    ap = argparse.ArgumentParser()

    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", action="store_true", help="Record a new run to intermediate SSD")
    mode.add_argument("--commit-raw-chunks", type=str, metavar="RUN_ID",
                      help="Commit existing local run to network and convert chunks to PNG")

    ap.add_argument("--paths", default="configs/paths_local.yaml")
    # record options
    ap.add_argument("--duration-s", type=float, default=10.0)
    ap.add_argument("--fps", type=float, default=250.0)
    ap.add_argument("--basler-serial", default=None)
    ap.add_argument("--chunk-size", type=int, default=500)
    # commit options
    # ap.add_argument("--commit-raw-data", action="store_true")
    ap.add_argument("--png-compression", type=int, default=3)

    args = ap.parse_args()

    local_root, network_root = load_paths(Path(args.paths))

    if args.record:
        run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = make_local_run_dir(local_root, run_id)

        acq_cfg = AcquisitionConfig(
            fps=float(args.fps),
            duration_s=float(args.duration_s),
            # png_compression=int(args.png_compression),
            stop_on_enter=True,
            run_id=run_id,
        )

        basler_cfg = BaslerConfig(
            serial_number=args.basler_serial,
            fps=float(args.fps),
            exposure_time_micros=3500.0,
            pixel_format="Mono8",
            width=1432, height=900, offset_x=24, offset_y=96,
            retrieve_timeout_ms=5000,
        )

        dev = BaslerDevice(basler_cfg)
        dev.open()
        print(f"[DEBUG] device opened? {dev.is_open()}")
        print(f"[ACQ] starting acquisition...")
        try:
            grabber = FrameGrabber(dev, acq_cfg)
            stats = grabber.run(run_dir=run_dir, device_cfg_dump=dev.to_dict(), chunk_size=args.chunk_size)
        finally:
            dev.close()

        print(f"[ACQ] run_id={run_id} local_dir={run_dir}")
        print(
            f"[ACQ] frames_buffered={stats.frames_buffered} "
            f"max_frames={stats.max_frames} "
            f"shape_hw={stats.shape_hw}"
        )

        return 0

    elif args.commit_raw_chunks:
        run_id = args.commit_raw_chunks
        local_run_dir = make_local_run_dir(local_root, run_id)
        dst = commit_run_with_png_conversion(
            local_run_dir=local_run_dir,
            network_root=network_root,
            # png_compression=int(args.png_compression),
        )
        print(f"[COMMIT] run_id={run_id} -> {dst}")
        return 0

    else:
        print(f"[ERROR] Choose: --record/--commit_raw_chunks")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
