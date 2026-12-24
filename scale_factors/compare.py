"""python compare.py NEW_DIR [REFERENCE_DIR]: are the scale files the same? Exit 1 if not."""
import glob
import json
import os
import sys

new = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference")
names = lambda d: {os.path.basename(f) for f in glob.glob(os.path.join(d, "*_scale.json"))}
A, B = names(new), names(ref)
same, worst, differ = 0, 0.0, []
for n in sorted(A & B):
  a, b = (open(os.path.join(d, n), "rb").read() for d in (new, ref))
  same += a == b
  if a != b:
    fa, fb = json.loads(a)["factors"], json.loads(b)["factors"]
    d = max(abs(x - y) for g in fb for x, y in zip(fa[g], fb[g]))
    worst = max(worst, d)
    differ.append(f"{n[:-11]} ({d:.2e})")
print(f"{len(A & B)} compared, {same} byte-identical, largest factor difference {worst:.2e}")
print("different (largest factor difference):", ", ".join(differ) or "none")
print("missing:", sorted(B - A) or "none", "extra:", sorted(A - B) or "none")
sys.exit(bool(differ or A != B))
