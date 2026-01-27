import argparse
from pathlib import Path
import imageio
import numpy as np

def main(frame_dir: str, fps: float, out: str):
    frame_dir = Path(frame_dir)
    frames = sorted(frame_dir.glob("*.png"))
    if not frames:
        raise ValueError("Keine PNG-Dateien gefunden.")

    out_path = Path(out)
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path

    writer = imageio.get_writer(out_path, fps=fps, codec="libx264")

    for i, p in enumerate(frames):
        img = imageio.imread(p)
        writer.append_data(img)
        if i % 200 == 0:
            print(f"{i}/{len(frames)} Frames")

    writer.close()
    print(f"Video gespeichert: {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--out", default="output.mp4")
    args = ap.parse_args()

    main(args.frames, args.fps, args.out)
