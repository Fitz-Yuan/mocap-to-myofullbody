"""body_mass.csv: the subjects' table with the body mass used (Weight), the recorded one and the source, from
mass_evidence_{sacr,psis}.csv.  python set_masses.py [OUT.csv]"""
import csv, os, sys
X = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(X, "..", "..", "..")
MANUAL = {  # subject: (kg, why); columns of mass_evidence.csv
  "SUBJ46": (86.1, "static plate; walking 87.5; the recorded 58.9 is a Nexus session template's value"),
  "TVC05": (61.3, "static plate; walking 59.4"), "TVC14": (69.6, "static plate; walking 72.6"),
  "TVC28": (88.5, "static plate; walking 87.1"), "TVC46": (64.2, "static plate; walking 63.8"),
  "TVC53": (57.8, "static plates; walking 56.8"), "TVC57": (95.3, "static plate; walking 95.5"),
  "TVC48": (49.6, "static plates (one foot mostly on a second plate); walked with a hand held"),
  "TVC35": (45.2, "main static plate (a second plate reads 35 kg more); walking 44.5"),
  "TVC17": (67.4, "walking (no static plate data; 3 best stances 65.0-67.6): less certain"),
  "TVC23": (70.0, "recorded: static off the plates, one stance only: unchecked"),
  "TVC29": (58.0, "recorded: static partly off the plates; walking 58.2"),
  "TVC38": (61.0, "recorded: static off the plates; walking 60.2")}
E = {r[0]: r[1:] for g in ("sacr", "psis") for r in csv.reader(open(f"{X}/mass_evidence_{g}.csv"))}
rows = list(csv.DictReader(open(f"{C}/datasets/vancriekinge2023_anthropometrics.csv")))
n = {}
for r in rows:
  s, rec = r["Subject"], float(r["Weight"])
  r["RecordedWeight"] = r["Weight"]
  st = E[s][2]
  if s in MANUAL:
    kg, src = MANUAL[s]
  elif st and abs(float(st) / rec - 1) <= 0.05:
    kg, src = float(st), "static plates"
  else:
    assert not st, (s, st, rec)
    kg, src = rec, "recorded (no static plate data)"
  r["Weight"], r["MassSource"] = kg, src
  n[src.split(":")[0].split(";")[0]] = n.get(src.split(":")[0].split(";")[0], 0) + 1
with open(sys.argv[1] if len(sys.argv) > 1 else f"{X}/body_mass.csv", "w", newline="") as f:
  w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print(len(rows), n)
