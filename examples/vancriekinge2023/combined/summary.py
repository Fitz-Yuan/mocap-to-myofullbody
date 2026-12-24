"""Medians against Plug-in-Gait as in the VanCriekinge2023 set's RESULTS.md, and the quality grades.
  python summary.py RESULTS"""
import json, os, sys
import numpy as np
from collections import Counter, defaultdict
R = os.path.abspath(sys.argv[1])  # the results folder of run.sh
off, r, qa, why, res, rms = defaultdict(lambda: defaultdict(list)), defaultdict(list), Counter(), Counter(), defaultdict(list), defaultdict(list)
grp = lambda t: "stroke" if t.startswith("TVC") else "able-bodied"
for g in ("sacr", "psis"):
  for t, d in json.load(open(f"{R}/{g}/kin/pig_compare.json"))["per_trial"].items():
    for q, x in d.items():
      if isinstance(x, dict) and "offset" in x and q[-2:] in (" L", " R"):
        off[(grp(t), q[:-2])][t.split("_")[0]].append(x["offset"]); r[(grp(t), q[:-2])].append(x["r"])
  for t, d in json.load(open(f"{R}/{g}/ik/report.json")).items():
    G = d.get("grades", {}); v = G.values()
    qa[(grp(t), "FAIL" if "FAIL" in v else "WARN" if "WARN" in v else "PASS")] += 1
    why.update((k, x) for k, x in G.items() if x in ("FAIL", "WARN")); res[grp(t)].append(d["resid_med_mm"]); rms[grp(t)].append(d["frame_rms_med_mm"])
for g in res: print(g, {k: qa[(g, k)] for k in ("PASS", "WARN", "FAIL")}, "marker residual %.1f mm, frame RMS < 20 mm %.0f %%" % (np.median(res[g]), 100 * np.mean(np.array(rms[g]) < 20)))
print(dict(why))
for q in ("hip flexion", "knee flexion", "ankle dorsiflexion", "hip adduction", "hip extension moment", "knee extension moment", "ankle plantarflexion moment", "hip power", "knee power", "ankle power"):
  print("|", q, *(f"| {np.median(np.abs([np.mean(x) for x in off[(g, q)].values()])):.1f} | {np.median(r[(g, q)]):.2f}" if off[(g, q)] else "| - | -" for g in ("able-bodied", "stroke")), "|")
