"""Checks on the delivered files (myofullbody/): every model loads; its mass is the subject's, is the moments' and has
de Leva's segment shares; limb lengths against Plug-in-Gait's joint centres; muscle shortfalls.
  python verify.py RESULTS"""
import csv, glob, json, os, sys
import numpy as np, mujoco
from concurrent.futures import ProcessPoolExecutor
R = os.path.abspath(sys.argv[1]); O = R + "/myofullbody/"  # the results folder of run.sh
sys.path.insert(0, os.environ["PYTHONPATH"])
from mocap2myo import kinetics as K
A = {r["Subject"]: r for r in csv.DictReader(open(R + "/anthropometrics.csv")) if os.path.isdir(O + r["Subject"])}

def one(s):
  m = mujoco.MjModel.from_xml_path(O + s + "/model.xml"); d = mujoco.MjData(m)
  kg = float(A[s]["Weight"]); o = dict(s=s, dm=abs(m.body_mass.sum() - kg), kin=0.0, mk=[], res=[], F=np.nan)
  T = K.DE_LEVA_MASS[A[s]["Sex"].lower()]
  sub = lambda b: m.body_subtreemass[m.body(b).id]
  o["share"] = max(abs(100 * sub("tibia_r") / kg - T["shank"] - T["foot"]), abs(100 * (sub("femur_r")) / kg - T["thigh"] - T["shank"] - T["foot"]))
  d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)
  D = lambda a, b: np.linalg.norm(d.xpos[m.body(a).id] - d.xpos[m.body(b).id])
  J = {}
  for p in json.load(open(O + s + "/scale.json"))["pairs"]:
    if "joint_centres" in p: J.setdefault(p["group"], []).append(p["subject_m"])
  f = json.load(open(O + s + "/scale.json"))["factors"]
  mod = {p["group"]: p["model_m"] * f[p["group"]][0] for p in json.load(open(O + s + "/scale.json"))["pairs"] if "joint_centres" in p}
  o["len"] = {g: 1000 * (mod[g] - x) for g, v in J.items() for x in [np.mean(v)]}
  o["lenLR"] = {g: [1000 * (mod[g] - x) for x in v] for g, v in J.items()}
  o["xml"] = max(abs(1000 * (D("femur_r", "tibia_r") - 0.40443 * f["thigh"][0])), abs(1000 * (D("tibia_r", "talus_r") - 0.40013 * f["shank"][0])))
  for g in sorted(glob.glob(O + s + "/" + s + "_*.npz")):
    z = np.load(g); o["kin"] = max(o["kin"], abs(float(z["body_kg"]) - m.body_mass.sum()))
    names = list(z["moment_names"]); assert names == list(z["reserve_names"]) and np.isfinite(z["qpos"][~z["unsolved"]]).all()
    leg = [i for i, n in enumerate(names) if n.split("_")[0] in ("hip", "knee", "ankle")]
    ok = ~z["moment_uncertain"][:, leg]; r = np.abs(z["moment_reserve"][:, leg])
    big = (r > np.maximum(5.0, 0.05 * np.nanmax(np.abs(z["moments"][:, leg]), 0))) & ok
    o["res"].append((big.any(1).sum(), ok.any(1).sum()))
    o.setdefault("worst", []).extend(names[leg[k]].split("_")[0] for k in range(len(leg)) if big[:, k].any())
  return o

if __name__ == "__main__":
  S = sorted(A)
  with ProcessPoolExecutor(14) as p: X = list(p.map(one, S))
  print("models loaded", len(X), "| max |XML - body mass| %.3f kg | max |XML - mass of the moments| %.3f kg" % (max(x["dm"] for x in X), max(x["kin"] for x in X)))
  print("largest error of leg mass shares vs de Leva: %.3f %% of body mass | XML bone lengths vs factors: %.2f mm" % (max(x["share"] for x in X), max(x["xml"] for x in X)))
  for g in ("thigh", "shank", "upper_arm", "forearm"):
    for n, t in (("healthy", "SUBJ"), ("stroke", "TVC")):
      v = np.abs([e for x in X if x["s"].startswith(t) for e in x["lenLR"].get(g, [])]); print(f"{g} {n}: mean abs {v.mean():.1f} mm, max {v.max():.0f}")
  from collections import Counter
  fr = {x["s"]: sum(a for a, _ in x["res"]) / max(1, sum(b for _, b in x["res"])) for x in X}
  v = np.array(list(fr.values())); print("leg moment shortfall (> 5 N m and > 5 %% of peak), share of determined frames per subject: median %.3f, 90th pct %.3f; subjects over 5 %%: %d" % (np.median(v), np.percentile(v, 90), (v > .05).sum()))
  print("worst:", [(s, A[s]["Weight"], round(fr[s], 3)) for s in sorted(fr, key=fr.get)[::-1][:8]]); print(Counter(w for x in X for w in x.get("worst", [])))
