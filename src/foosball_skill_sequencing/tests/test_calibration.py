import argparse
import json
from pathlib import Path
import numpy as np

KEY_FILES = [
    "homography_H.npy",
    "intrinsics_mtx.npy",
    "dist.npy",
    "camera_mtx.npy",
    "undistort_map1.npy",
    "undistort_map2.npy",
    "combined_map.npy",
]

META_FILES = [
    "metadata.json",
    "roi.json",
    "x_lines.json",
    "homography_H.json",
]


def summarize_array(name: str, arr: np.ndarray) -> str:
    s = []
    s.append(f"{name}:")
    s.append(f"  shape: {arr.shape}")
    s.append(f"  dtype: {arr.dtype}")
    # Min/Max nur wenn numerisch sinnvoll
    if np.issubdtype(arr.dtype, np.number):
        finite = np.isfinite(arr) if arr.dtype.kind in ("f",) else None
        if finite is not None and finite.any():
            s.append(f"  min: {arr[finite].min():.6g}")
            s.append(f"  max: {arr[finite].max():.6g}")
        elif finite is None:
            s.append(f"  min: {arr.min():.6g}")
            s.append(f"  max: {arr.max():.6g}")

    # kleine Vorschau (erste Elemente)
    flat = arr.reshape(-1)
    preview_n = min(10, flat.shape[0])
    preview = flat[:preview_n].tolist()
    s.append(f"  head({preview_n}): {preview}")

    return "\n".join(s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib-dir", type=str, required=True, help="Path to artifacts/calibrations/<calib_id>/")
    args = ap.parse_args()

    calib_dir = Path(args.calib_dir).resolve()
    if not calib_dir.exists():
        raise FileNotFoundError(f"Calibration dir not found: {calib_dir}")

    print(f"Inspecting calibration artifact: {calib_dir}\n")

    # JSON/YAML meta
    for fn in META_FILES:
        p = calib_dir / fn
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                print(f"{fn}: present")
                # kompakte Ausgabe
                if fn == "metadata.json":
                    print("  calib_id:", data.get("calib_id"))
                    print("  method:", data.get("method"))
                    print("  created_utc:", data.get("created_utc"))
                    print("  interpolation:", data.get("interpolation"))
                    print("  image_shape_hw:", data.get("image_shape_hw"))
                    extra = data.get("extra", {})
                    if isinstance(extra, dict) and extra:
                        print("  extra keys:", list(extra.keys()))
                else:
                    # kurze Ausgabe für kleine JSONs
                    if len(str(data)) < 300:
                        print(" ", data)
                    else:
                        print("  keys:", list(data.keys()) if isinstance(data, dict) else type(data))
            except Exception as e:
                print(f"{fn}: present but failed to read ({type(e).__name__}: {e})")
        else:
            print(f"{fn}: MISSING")
    print()

    # NPY arrays
    for fn in KEY_FILES:
        p = calib_dir / fn
        if not p.exists():
            print(f"{fn}: MISSING")
            continue
        arr = np.load(p, allow_pickle=False)
        print(summarize_array(fn, arr))
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
