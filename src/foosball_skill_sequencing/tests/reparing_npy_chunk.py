# python - <<'PY'
from pathlib import Path

p = Path(r"C:\Users\pfenning\PycharmProjects\foosball-skill-sequencing\data\raw\2026-02-12_16-56-59\raw_chunks\chunk_0001.npy")
b = p.read_bytes()

if b.startswith(b"\x93NUMPY"):
    print("chunk_0001 already has NPY magic; nothing to do.")
    raise SystemExit(0)

# Expect: 2-byte headerlen then "{'descr':"
if len(b) > 10 and b[2:10] == b"{'descr'":
    bak = p.with_suffix(".npy.bak")
    bak.write_bytes(b)
    p.write_bytes(b"\x93NUMPY\x01\x00" + b)
    print("Repaired. Backup:", bak)
else:
    print("Unexpected prefix; aborting repair.")
# PY