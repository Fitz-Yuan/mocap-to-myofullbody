"""Muscle activations of Myodyssey's tracking (scripts/play.py recordings) and of static optimisation (pipeline/
muscles.py) against the EMG, on the same frames, with the metrics of pipeline/validate/emg_compare.py.

  M2M_DATASET=... M2M_ROOT=<.../standing_pose/myofullbody_<group>> python compare_emg.py RECORDINGS_DIR EXPORT_INDEX OUT.json

A clip covers IK frames [ik_first, ik_last) of its trial (the export's index.json); its recording starts at the clip's
first frame at 100 Hz, the IK's rate. Both models are compared only over the frames the recordings cover (frames
outside them count as undetermined) and only over the gait cycles inside them.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from pipeline import config  # noqa: E402
from pipeline.validate import emg_compare as ec  # noqa: E402


def main():
  rec_dir, index_path, out_path = sys.argv[1:4]
  clips = json.load(open(index_path))["clips"]
  by_trial = {}
  for c in clips:
    if os.path.exists(os.path.join(rec_dir, f"{c['file']}.npz")):
      by_trial.setdefault(c["trial"], []).append(c)
  cmap, base = ec.c3d_map()
  results, profiles = {}, {}
  for trial, cs in sorted(by_trial.items()):
    mp = os.path.join(config.MUSCLE_DIR, f"{trial}.npz")
    if not os.path.exists(mp):
      continue
    S = dict(np.load(mp, allow_pickle=True))
    kn = np.load(os.path.join(config.KIN_DIR, f"{trial}.npz"))
    rate = float(kn["rate"])
    S["rate"] = rate
    T = len(S["act"])
    names = [str(x) for x in S["muscles"]]
    act = np.full((T, len(names)), np.nan, np.float32)
    covered = np.zeros(T, bool)
    for c in cs:
      R = np.load(os.path.join(rec_dir, f"{c['file']}.npz"), allow_pickle=True)
      rn = [str(x) for x in R["muscle_names"]]
      col = [rn.index(n) if n in rn else -1 for n in names]
      a0 = int(c["ik_first"])
      n = min(len(R["activation"]), T - a0, int(c["ik_last"]) - a0)
      if n <= 0:
        continue
      A = R["activation"][:n]
      for j, k in enumerate(col):
        if k >= 0:
          act[a0:a0 + n, j] = A[:, k]
      covered[a0:a0 + n] = True
    got = ec.c3d_emg(trial, T, rate)
    if got is None:
      continue
    chans, E = got
    side = "Right" if all(ch.startswith("R_") for ch in cmap) else "Left"
    sides = {ch: ec.channel_side(pat, side) if pat else side for ch, pat in cmap.items()}
    per = {sd: ec.c3d_cycle(trial, rate, sd)[0] for sd in set(sides.values())}
    inside = lambda cyc: [ev for ev in cyc if covered[ev[0]:ev[-1] + 1].all()]
    cycles = {ch: inside(per[sd]) for ch, sd in sides.items()}
    unc = S["uncertain"].copy()
    unc[~covered] = True  # both models over the recorded frames only
    so = dict(S, uncertain=unc)
    sim = dict(S, uncertain=unc, act=act, used=np.isfinite(act).any(0) & S["used"])
    r_so, p_so = ec.compare(trial, so, E, chans, cmap, cycles, 0.0, kn, base)
    r_sim, p_sim = ec.compare(trial, sim, E, chans, cmap, cycles, 0.0, kn, base)
    for k, v in p_so.items():  # gait-cycle profiles: <trial>|<channel>|emg / net / static_optimisation / myodyssey
      profiles[k.replace("|model", "|static_optimisation")] = v
    for k, v in p_sim.items():
      if k.endswith("|model"):
        profiles[k.replace("|model", "|myodyssey")] = v
    results[trial] = dict(static_optimisation=r_so, myodyssey=r_sim, frames=int(covered.sum()))
    print(trial, f"{int(covered.sum())} frames", flush=True)
  json.dump(results, open(out_path, "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
  np.savez_compressed(out_path.replace(".json", "_profiles.npz"), **profiles)


if __name__ == "__main__":
  main()
