"""One subject group's evidence on body mass: recorded, static plates (sum of the plates, of those over 10 kg, the
largest), and walking: the median of the 3 highest single-leg stances (a foot partly off its plate loses force, so
the low stances are no evidence) with their range. CSV on stdout."""
import os, sys
import numpy as np
sys.path.insert(0, os.environ["PYTHONPATH"])
from pipeline import config
A = config.anthropometrics(); X = {}
for t in config.trials(config.KIN_DIR):
  z = np.load(os.path.join(config.KIN_DIR, f"{t}.npz")); g = z["grf"][:, 2] / float(z["body_kg"])
  X.setdefault(config.subject_of(t), [])
  for i in (0, 1):
    ok = (z["foot_source"][:, i] == 1) & ~z["foot_contact"][:, 1 - i].astype(bool) & ~z["uncertain"]
    e = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    X[config.subject_of(t)] += [float(np.median(z["foot_force"][a:b, i, 2] / g[a:b])) for a, b in zip(e[::2], e[1::2]) if b - a >= 15]
for s, x in sorted(X.items()):
  f = os.path.join(config.NPZ_DIR, "static", f"{s}.npz"); p = None
  if os.path.exists(f):
    d = np.load(f)
    if "fp_force" in d.files: p = np.nanmedian(d["fp_force"][..., 2], 0) / 9.81
  top = sorted(x)[::-1][:3]
  r = lambda v: "" if v is None else round(float(v), 1)
  print(s, A[s]["mass_kg"], r(None if p is None else np.maximum(p, 0).sum()), r(None if p is None else p[p > 10].sum()),
        r(None if p is None else p.max()), r(np.median(top) if top else None), r(max(top) - min(top) if top else None), len(x), sep=",")
