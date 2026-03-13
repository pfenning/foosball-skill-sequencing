from pathlib import Path
import numpy as np

repair_target = Path(r"D:\data-backup_Kopie\raw\session_2026-02-12\skill_001\2026-02-12_16-56-59\raw_chunks\chunk_0001.npy")
raw_dir = repair_target.parent
b = repair_target.read_bytes()

bad = []
for chunk_path in sorted(raw_dir.glob("*.npy")):
    try:
        arr = np.load(chunk_path, allow_pickle=False)   # hier bewusst ohne mmap
        print("OK  ", chunk_path.name, arr.shape, arr.dtype)
    except Exception as e:
        print("FAIL", chunk_path.name, type(e).__name__, e)
        bad.append(chunk_path)

print("\nProblemdateien:", len(bad))

if b.startswith(b"\x93NUMPY"):
    print(f"{repair_target.name} already has NPY magic; nothing to do.")
    raise SystemExit(0)

# Falls nur die ersten 8 Bytes fehlen und die ersten 2 Bytes die header length sind:
if len(b) > 10 and b[2:10] == b"{'descr'":
    bak = repair_target.with_suffix(".npy.bak")
    bak.write_bytes(b)
    repaired = b"\x93NUMPY\x01\x00" + b
    repair_target.write_bytes(repaired)
    print("Repaired. Backup:", bak)
else:
    print("Unexpected prefix; aborting repair.")