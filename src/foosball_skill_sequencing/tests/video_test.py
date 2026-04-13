import cv2
import os
from glob import glob

input_dir = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_027\pngs\2026-02-12_19-51-13\raw_frames_png"
output_file = r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\video_gen\skill_027\pngs\2026-02-12_19-51-13\skill_027_2026-02-12_19-51-13_video.mp4"

fps = 250

images = sorted(glob(os.path.join(input_dir, "*.png")))
if not images:
    raise ValueError("Keine PNG-Bilder gefunden.")

frame = cv2.imread(images[0], cv2.IMREAD_GRAYSCALE)
if frame is None:
    raise ValueError("Erstes Bild konnte nicht geladen werden.")

height, width = frame.shape

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_file, fourcc, fps, (width, height), isColor=False)

if not video.isOpened():
    raise RuntimeError("VideoWriter konnte nicht geöffnet werden.")

for img_path in images:
    frame = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if frame is None:
        print(f"Warnung: Bild konnte nicht geladen werden: {img_path}")
        continue
    video.write(frame)

video.release()
print("Video gespeichert:", output_file)

# import argparse
# from pathlib import Path
# import imageio
# import numpy as np
#
# def main(frame_dir: str, fps: float, out: str):
#     frame_dir = Path(frame_dir)
#     frames = sorted(frame_dir.glob("*.png"))
#     if not frames:
#         raise ValueError("Keine PNG-Dateien gefunden.")
#
#     out_path = Path(out)
#     if not out_path.is_absolute():
#         out_path = Path.cwd() / out_path
#
#     writer = imageio.get_writer(out_path, fps=fps, codec="libx264")
#
#     for i, p in enumerate(frames):
#         img = imageio.imread(p)
#         writer.append_data(img)
#         if i % 200 == 0:
#             print(f"{i}/{len(frames)} Frames")
#
#     writer.close()
#     print(f"Video gespeichert: {out_path}")
#
# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--frames", required=True)
#     ap.add_argument("--fps", type=float, required=True)
#     ap.add_argument("--out", default="output.mp4")
#     args = ap.parse_args()
#
#     main(args.frames, args.fps, args.out)
