"""trials.csv: the quality grade of every trial, from the ik/report.json of both groups.  python trials.py RESULTS"""
import csv, json, sys
R = sys.argv[1]
rows = []
for g in ("sacr", "psis"):
  for t, d in json.load(open(f"{R}/{g}/ik/report.json")).items():
    G = d.get("grades", {})
    F, W = ([k for k, v in G.items() if v == x] for x in ("FAIL", "WARN"))
    rows.append([t, t.split("_")[0], "FAIL" if F else "WARN" if W else "PASS", " ".join(F), " ".join(W), d["resid_med_mm"]])
with open(f"{R}/trials.csv", "w", newline="") as f:
  csv.writer(f).writerows([["trial", "subject", "quality", "fail", "warn", "marker_residual_mm"]] + sorted(rows))
