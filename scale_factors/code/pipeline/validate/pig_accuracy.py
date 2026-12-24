"""The IK and the subject's model against Vicon Plug-in-Gait: joint centres, joint angles, segment lengths.

A Vicon Nexus C3D processed with Plug-in-Gait carries, besides the markers, the model's results: its joint
angles (LHipAngles, ...) and its segments' origin / proximal points (LFEO, LFEP, ...: kept by
M2M_POINTS_EXCLUDE), whose origins and proximal ends are Plug-in-Gait's joint centres, computed from the
markers and the subject's measured knee, ankle, elbow and wrist widths (pipeline/solve_ik.py
PIG_JOINT_CENTRES). Neither is ground truth (Plug-in-Gait's hip centre is a regression, its knee centre
follows the thigh wand), but they are independent of this pipeline and show what the marker residual
cannot: where the model's joints sit, and offsets of the joint angles. Per trial (frames the IK solved
and Plug-in-Gait has a value):

  joint centres   hip, knee, ankle, shoulder, elbow, wrist: the distance between the model's joint centre
                  (its profile's [joint_centres]) and Plug-in-Gait's, median and 95th percentile, and the
                  mean difference (model - Plug-in-Gait) along the pelvis' anterior, superior and lateral
                  (outward) axes; the hip centres also against Harrington et al.'s 2007 regression from the
                  measured pelvis markers (harrington: the most accurate in Kainz et al. 2015's review)
  joint angles    hip flexion / adduction / rotation, knee flexion, ankle dorsiflexion, subtalar against
                  Plug-in-Gait's ankle inversion, elbow flexion (the model's coordinates, sign +1: the
                  OpenSim conventions; the subtalar's sign from the data, as below), and, computed from the model's segment orientations as
                  Plug-in-Gait does (YXZ Cardan angles in the walking direction's frame), pelvis tilt /
                  obliquity / rotation, foot progression and the trunk against the pelvis (spine flexion /
                  lateral bending / rotation); for these the sign is taken from the data, one per quantity
                  and side for all the trials (the one with the higher median r; reported):
                  correlation r, mean difference (offset), RMS difference after the offset, RMS
  per subject     the lengths of the model the IK used (thigh, shank, upper arm, forearm: between its
                  joint centres; pelvis width: between the hip centres) against Plug-in-Gait's in the
                  static trial (else the trials' median); its height, and its leg length (ASIS to the
                  medial malleolus) against the anthropometrics CSV's Height and, if it has one, LegLength
                  (mm, measured by tape) column

Writes <IK_DIR>/pig_accuracy.json and pig_accuracy.md (medians over trials / subjects).
  python pipeline/validate/pig_accuracy.py [--ik-dir DIR] [trial ...]
"""

import csv
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import config  # noqa: E402
from pipeline.solve_ik import PIG_JOINT_CENTRES, pig_joint_centres  # noqa: E402
from mocap2myo.kinematics import canonical_axes, cardan_yxz  # noqa: E402

JC = tuple(PIG_JOINT_CENTRES)
# model coordinate (side appended) against a Plug-in-Gait angle component, sign +1
COORDS = [("hip flexion", "HipAngles", 0, "hip_flexion"), ("hip adduction", "HipAngles", 1, "hip_adduction"),
          ("hip rotation", "HipAngles", 2, "hip_rotation"), ("knee flexion", "KneeAngles", 0, "knee_angle"),
          ("ankle dorsiflexion", "AnkleAngles", 0, "ankle_angle"),
          ("subtalar inversion (PiG ankle inversion)", "AnkleAngles", 1, "subtalar_angle"),
          ("elbow flexion", "ElbowAngles", 0, "elbow_flex")]
# the subtalar axis is not Plug-in-Gait's ankle inversion axis, and the models' signs for it differ: the sign
# is taken from the data (reported), as for the angles computed from segment orientations
SIGN_FROM_DATA = ("subtalar_angle",)
NEG = " (sign -1)"  # the key of a comparison with the model's angle negated
# computed from segment orientations: name, Plug-in-Gait label (side prefixed), component
GEOM = [("pelvis tilt", "PelvisAngles", 0), ("pelvis obliquity", "PelvisAngles", 1),
        ("pelvis rotation", "PelvisAngles", 2), ("foot progression", "FootProgressAngles", 2),
        ("spine flexion", "SpineAngles", 0), ("spine lateral bending", "SpineAngles", 1),
        ("spine rotation", "SpineAngles", 2)]


def stats(a, b):
  ok = np.isfinite(a) & np.isfinite(b)
  if ok.sum() < 10:
    return None
  a, b = a[ok], b[ok]
  d = a - b
  r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
  return dict(n=int(ok.sum()), r=r, offset=float(d.mean()), rms_after=float(d.std()), rms=float(np.sqrt((d ** 2).mean())))


def pig(cache, label, axis=None):
  """A Plug-in-Gait output [T] (axis) or [T, 3] as in the file; NaN where it has none (0 or NaN)."""
  labels = list(cache["other_labels"]) if "other_labels" in cache.files else []
  if label not in labels:
    return None
  x = cache["other_data"][:, labels.index(label)].astype(np.float64)
  bad = ~np.isfinite(x).all(-1) | (x == 0).all(-1)
  x[bad] = np.nan
  return x if axis is None else x[:, axis]


def harrington(P, ms):
  """Hip joint centres [T, 2, 3] (l, r; the markers' frame) from the pelvis markers by Harrington et al. 2007
  (J Biomech 40:595), the regression Kainz et al. 2015 (Gait Posture 41:359) found the most accurate: in the
  pelvis frame (origin the ASIS midpoint, x anterior from the mid-PSIS / sacrum marker, z to the right),
  x = -0.24 PD - 9.9 mm, y = -0.30 PW - 10.9 mm, z = +-(0.33 PW + 7.3 mm), PW the ASIS distance, PD the
  ASIS midpoint to the PSIS midpoint (or the sacrum marker). NaN where a pelvis marker is missing."""
  la, ra = P[:, ms.PELVIS[0]], P[:, ms.PELVIS[1]]
  back = P[:, ms.PELVIS[2:]].mean(1)
  mid = (la + ra) / 2
  z = ra - la
  pw = np.linalg.norm(z, axis=1, keepdims=True)
  z = z / pw
  x = mid - back
  x = x - np.sum(x * z, 1, keepdims=True) * z
  pd = np.linalg.norm(mid - back, axis=1, keepdims=True)
  x = x / np.linalg.norm(x, axis=1, keepdims=True)
  y = np.cross(z, x)
  pw, pd = pw * 1e3, pd * 1e3
  out = np.zeros((len(P), 2, 3))
  for k, sgn in ((0, -1.0), (1, 1.0)):  # l: z negative
    c = np.concatenate([-0.24 * pd - 9.9, -0.30 * pw - 10.9, sgn * (0.33 * pw + 7.3)], 1) / 1e3
    out[:, k] = mid + c[:, :1] * x + c[:, 1:2] * y + c[:, 2:] * z
  return out


def compare(trial, ik_dir):
  import mujoco
  cache = np.load(os.path.join(config.CACHE_DIR, f"{trial}.npz"))
  ik = np.load(os.path.join(ik_dir, f"{trial}.npz"))
  subj = config.subject_of(trial)
  mm = config.run_marker_model(ik_dir, subj, neck="neck_qpos" in ik.files)
  m, d, prof = mm.m, mm.d, mm.profile
  Q = ik["qpos"].astype(np.float64)
  if "neck_qpos" in ik.files:
    Q = mm.full_qpos(Q, ik["neck_qpos"])
  s = float(ik["scale"])
  ok = ~ik["unsolved_frames"].astype(bool)
  from mocap2myo.readers import up_rotation
  up = str(cache["up"]) if "up" in cache.files else ""
  R = up_rotation(up) if up and up != "None" else np.eye(3)
  T = len(Q)
  jids = {}
  for j in JC:
    for side in "lr":
      spec = prof.joint_centres.get(f"{j}_{side}", "")
      if spec.startswith("jnt:"):
        jids[f"{j}_{side}"] = ("jnt", m.joint(spec[4:]).id)
      elif spec.startswith("body:"):
        jids[f"{j}_{side}"] = ("body", m.body(spec[5:]).id)
  pel_b = prof.segment_body("pelvis")
  tor_b = prof.segment_body("torso")
  foot_b = {sd: prof.segment_body(f"foot_{sd}") for sd in "lr"}
  ax = {b: canonical_axes(prof, m, m.body(b).id) for b in {pel_b, tor_b, *foot_b.values()} if b}
  # the foot's long axis (heel -> 2nd metatarsal head) in its body frame
  from mocap2myo import landmarks as L
  lm = L.compute(prof, m=m).landmarks
  foot_dir = {}
  for sd in "lr":
    h, t = lm.get(f"heel_{sd}"), lm.get(f"mt2_head_{sd}") or lm.get(f"toe_{sd}")
    if h is not None and t is not None and h.body == t.body:
      v = t.local - h.local
      foot_dir[sd] = (m.body(h.body).id, v / np.linalg.norm(v))
  JCm = {k: np.full((T, 3), np.nan) for k in jids}
  Rb = {b: np.full((T, 3, 3), np.nan) for b in ax}
  FD = {sd: np.full((T, 3), np.nan) for sd in foot_dir}
  for t in np.flatnonzero(ok):
    d.qpos[:] = Q[t]
    mujoco.mj_kinematics(m, d)
    for k, (kind, i) in jids.items():
      JCm[k][t] = (d.xanchor[i] if kind == "jnt" else d.xpos[i]) / s
    for b in Rb:
      Rb[b][t] = d.xmat[m.body(b).id].reshape(3, 3) @ ax[b]
    for sd, (bi, v) in foot_dir.items():
      FD[sd][t] = d.xmat[bi].reshape(3, 3) @ v
  out = {}
  # joint centres
  pj = pig_joint_centres([trial])
  if pj is not None and pel_b:
    Pel = Rb[pel_b]
    for k in jids:
      if k not in pj:
        continue
      x = pj[k][:T] @ R.T
      diff = JCm[k] - x
      dist = np.linalg.norm(diff, axis=1) * 1e3
      good = np.isfinite(dist)
      if good.sum() < 10:
        continue
      comp = np.einsum("tij,ti->tj", Pel[good], diff[good]) * 1e3  # forward, left, up
      lat = comp[:, 1] * (1.0 if k.endswith("_l") else -1.0)
      out[f"jc {k}"] = dict(n=int(good.sum()), median_mm=float(np.median(dist[good])),
                            p95_mm=float(np.percentile(dist[good], 95)),
                            anterior_mm=float(comp[:, 0].mean()), superior_mm=float(comp[:, 2].mean()),
                            lateral_mm=float(lat.mean()))
  # the hip centres against Harrington's regression from the measured pelvis markers (the marker file's frame)
  mk = np.load(os.path.join(config.NPZ_DIR, f"{trial}.npz"))
  labs = list(mk["marker_labels"])
  if all(l in labs for l in mm.ms.PELVIS_LABELS) and pel_b:
    X = np.full((T, len(mm.ms.LABELS), 3), np.nan)
    for i, l in enumerate(mm.ms.LABELS):
      if l in labs:
        X[:, i] = mk["markers"][:T, labs.index(l)]
    H = harrington(X, mm.ms)
    for k, side in enumerate("lr"):
      key = f"hip_{side}"
      if key not in jids:
        continue
      diff = JCm[key] - H[:, k]
      dist = np.linalg.norm(diff, axis=1) * 1e3
      good = np.isfinite(dist)
      if good.sum() < 10:
        continue
      comp = np.einsum("tij,ti->tj", Rb[pel_b][good], diff[good]) * 1e3
      lat = comp[:, 1] * (1.0 if side == "l" else -1.0)
      out[f"jc {key} (Harrington)"] = dict(n=int(good.sum()), median_mm=float(np.median(dist[good])),
                                           p95_mm=float(np.percentile(dist[good], 95)),
                                           anterior_mm=float(comp[:, 0].mean()), superior_mm=float(comp[:, 2].mean()),
                                           lateral_mm=float(lat.mean()))
  # joint angles: the model's coordinates
  names = [m.joint(j).name for j in range(m.njnt)]
  for side, S in (("l", "L"), ("r", "R")):
    for name, lab, comp, joint in COORDS:
      v = pig(cache, f"{S}{lab}", comp)
      jn = f"{joint}_{side}"
      if v is None or jn not in names:
        continue
      ours = np.degrees(Q[:, m.jnt_qposadr[m.joint(jn).id]])
      ours[~ok] = np.nan
      st = stats(ours[:len(v)], v[:len(ours)])
      if st:
        out[f"{name} {S}"] = st
        if joint in SIGN_FROM_DATA:  # the other sign too: main() keeps the one that fits the trials best
          out[f"{name} {S}{NEG}"] = stats(-ours[:len(v)], v[:len(ours)])
  # from segment orientations, in the walking direction's frame (Plug-in-Gait's progression frame)
  if pel_b and ok.sum() > 10:
    root = Q[ok, :3] / s
    prog = root[-1] - root[0]
    prog[2] = 0.0
    if np.linalg.norm(prog) > 0.3:
      Xp = prog / np.linalg.norm(prog)
      Zp = np.array([0.0, 0.0, 1.0])
      Yp = np.cross(Zp, Xp)
      P = np.stack([Xp, Yp, Zp])  # world -> progression frame
      geo = {}
      pel = np.einsum("ij,tjk->tik", P, Rb[pel_b][ok])
      a = np.full((T, 3), np.nan)
      a[ok] = cardan_yxz(pel)
      geo["pelvis tilt"], geo["pelvis obliquity"], geo["pelvis rotation"] = a[:, 0], a[:, 1], a[:, 2]
      if tor_b:
        rel = np.einsum("tji,tjk->tik", Rb[pel_b][ok], Rb[tor_b][ok])  # trunk in the pelvis' anatomical frame
        b = np.full((T, 3), np.nan)
        b[ok] = cardan_yxz(rel)
        geo["spine flexion"], geo["spine lateral bending"], geo["spine rotation"] = b[:, 0], b[:, 1], b[:, 2]
      for sd in FD:
        f = FD[sd] @ P.T
        geo[f"foot progression {sd}"] = np.degrees(np.arctan2(f[:, 1], f[:, 0]))
      for side, S in (("l", "L"), ("r", "R")):
        for name, lab, comp in GEOM:
          v = pig(cache, f"{S}{lab}", comp)
          ours = geo.get(name if name != "foot progression" else f"foot progression {side}")
          if v is None or ours is None:
            continue
          n = min(len(v), len(ours))
          st = stats(ours[:n], v[:n])
          if st is None:
            continue
          out[f"{name} {S}"] = st
          out[f"{name} {S}{NEG}"] = stats(-ours[:n], v[:n])
  E = ik["marker_err"].astype(np.float64)
  body = [i for i, l in enumerate(list(ik["labels"])) if l not in mm.ms.HEAD_LABELS]
  e = E[ok][:, body]
  e = e[np.isfinite(e)] * 1e3
  out["marker residual"] = dict(median_mm=float(np.median(e)), p95_mm=float(np.percentile(e, 95)))
  return out


def subject_lengths(subj, ik_dir, anth):
  """The IK model's segment lengths, height and leg length (mm) against Plug-in-Gait's / the CSV's."""
  from mocap2myo import landmarks as L
  mm = config.run_marker_model(ik_dir, subj)
  cal = np.load(os.path.join(ik_dir, f"{subj}_offsets.npz"))
  s = 1.0 if config.scale_mode(cal) == "segments" else mm.model_height / (anth[subj]["height_cm"] / 100.0)
  res = L.compute(mm.profile, m=mm.m)
  lm = res.landmarks

  def dist(a, b):
    return float(np.linalg.norm(lm[a].pos - lm[b].pos)) * 1e3 / s if a in lm and b in lm else None
  static = f"static/{config.static_name(subj)}"
  pj = pig_joint_centres([static]) if os.path.exists(os.path.join(config.CACHE_DIR, f"{static}.npz")) else None
  src = "static trial"
  if pj is None:
    pj = pig_joint_centres([t for t in config.trials(config.CACHE_DIR) if config.subject_of(t) == subj])
    src = "trials"
  out = dict(scale_mode=config.scale_mode(cal), pig_from=src if pj is not None else None)
  pairs = {"thigh": ("hip", "knee"), "shank": ("knee", "ankle"), "upper arm": ("shoulder", "elbow"),
           "forearm": ("elbow", "wrist")}
  for name, (a, b) in pairs.items():
    for sd in "lr":
      mod = dist(f"{a}_{sd}", f"{b}_{sd}")
      ref = None
      if pj is not None:
        with warnings.catch_warnings():
          warnings.simplefilter("ignore", RuntimeWarning)
          ref = float(np.nanmedian(np.linalg.norm(pj[f"{a}_{sd}"] - pj[f"{b}_{sd}"], axis=1))) * 1e3
      out[f"{name} {sd}"] = dict(model_mm=mod, pig_mm=ref)
  w = dist("hip_l", "hip_r")
  ref = None
  if pj is not None:
    with warnings.catch_warnings():
      warnings.simplefilter("ignore", RuntimeWarning)
      ref = float(np.nanmedian(np.linalg.norm(pj["hip_l"] - pj["hip_r"], axis=1))) * 1e3
  out["hip width"] = dict(model_mm=w, pig_mm=ref)
  out["height"] = dict(model_mm=(res.model_height or np.nan) * 1e3 / s, measured_mm=anth[subj]["height_cm"] * 10)
  legs = [x for x in (dist("asis_l", "malleolus_med_l"), dist("asis_r", "malleolus_med_r")) if x]
  out["leg length"] = dict(model_mm=float(np.mean(legs)) if legs else None,
                           measured_mm=anth[subj].get("leg_length_mm"))
  return out


def anthropometrics():
  """{subject: height_cm, leg_length_mm (if the CSV has a LegLength column, mm)}."""
  out = {s: dict(v) for s, v in config.anthropometrics().items()}
  with open(config.ANTHRO_CSV, newline="", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
      s = r.get(config.ANTHRO_COLUMNS[0], "")
      v = r.get("LegLength", "")
      if s in out and v:
        try:
          out[s]["leg_length_mm"] = float(v)
        except ValueError:
          pass
  return out


def signed(per):
  """For the comparisons whose sign comes from the data: one sign per quantity and side for all trials, the
  one with the higher median correlation. Returns {key: sign} and per with the chosen one under the key."""
  sign = {}
  for k in sorted({k for v in per.values() for k in v if k.endswith(NEG)}):
    base = k[:-len(NEG)]
    rp = [v[base]["r"] for v in per.values() if base in v]
    rn = [v[k]["r"] for v in per.values() if k in v]
    sign[base] = -1.0 if rn and np.nanmedian(rn) > np.nanmedian(rp) else 1.0
  out = {}
  for t, v in per.items():
    out[t] = {}
    for k, x in v.items():
      if k.endswith(NEG):
        continue
      out[t][k] = dict(v[k + NEG], sign=-1.0) if sign.get(k) == -1.0 and k + NEG in v else (
        dict(x, sign=1.0) if k in sign else x)
  return sign, out


def summarise(per, keys, fields):
  out = {}
  for k in keys:
    vals = [per[t][k] for t in per if k in per[t]]
    out[k] = {f: float(np.nanmedian([v[f] for v in vals])) for f in fields if vals and f in vals[0]}
    out[k]["trials"] = len(vals)
    if vals and "r" in vals[0]:
      out[k]["r_iqr"] = [float(np.nanpercentile([v["r"] for v in vals], q)) for q in (25, 75)]
    if vals and "sign" in vals[0]:
      out[k]["sign"] = float(np.median([v["sign"] for v in vals]))
  return out


def main():
  config.usage(__doc__)
  args = sys.argv[1:]
  ik_dir = config.IK_DIR
  if "--ik-dir" in args:
    i = args.index("--ik-dir")
    ik_dir = os.path.abspath(args[i + 1])
    args = args[:i] + args[i + 2:]
  trials = args or [t for t in config.trials(ik_dir) if os.path.exists(os.path.join(config.CACHE_DIR, f"{t}.npz"))]
  from multiprocessing import get_context
  with get_context("spawn").Pool(min(config.workers(), max(1, len(trials)))) as pool:
    res = pool.starmap(compare, [(t, ik_dir) for t in trials])
  per = {t: {k: v for k, v in r.items() if v} for t, r in zip(trials, res)}
  signs, per = signed(per)
  anth = anthropometrics()
  subs = sorted({config.subject_of(t) for t in trials})
  lengths = {s: subject_lengths(s, ik_dir, anth) for s in subs}
  jc_keys = [f"jc {j}_{sd}" for j in JC for sd in "lr"] + [f"jc hip_{sd} (Harrington)" for sd in "lr"]
  ang_keys = sorted({k for v in per.values() for k in v if not k.startswith(("jc ", "marker"))})
  summ = dict(joint_centres=summarise(per, jc_keys, ("median_mm", "p95_mm", "anterior_mm", "superior_mm", "lateral_mm")),
              angles=summarise(per, ang_keys, ("r", "offset", "rms_after", "rms")),
              marker_residual=summarise(per, ["marker residual"], ("median_mm", "p95_mm"))["marker residual"])
  seg = {}
  for name in ("thigh", "shank", "upper arm", "forearm", "hip width", "height", "leg length"):
    diffs = []
    for s, L in lengths.items():
      for k, v in L.items():
        if not isinstance(v, dict) or not (k == name or k.startswith(name + " ")):
          continue
        ref = v.get("pig_mm", v.get("measured_mm"))
        if v.get("model_mm") is not None and ref is not None and np.isfinite(ref):
          diffs.append(v["model_mm"] - ref)
    if diffs:
      d = np.array(diffs)
      seg[name] = dict(n=len(d), mean_mm=float(d.mean()), sd_mm=float(d.std()), mae_mm=float(np.abs(d).mean()))
  summ["segments"] = seg
  os.makedirs(ik_dir, exist_ok=True)
  with open(os.path.join(ik_dir, "pig_accuracy.json"), "w") as f:
    json.dump(dict(summary=summ, per_trial=per, per_subject=lengths, trials=len(per), subjects=len(subs)), f, indent=1)
  L = [f"Against Vicon Plug-in-Gait: {len(per)} trials of {len(subs)} subjects (medians over trials)", "",
       f"Marker residual (body markers): median {summ['marker_residual']['median_mm']:.1f} mm, 95th percentile "
       f"{summ['marker_residual']['p95_mm']:.1f} mm", "",
       "| Joint centre | distance median | 95th pct | model - PiG: anterior | superior | lateral |", "|---|---|---|---|---|---|"]
  for k, v in summ["joint_centres"].items():
    if v.get("trials"):
      L.append(f"| {k[3:]} | {v['median_mm']:.1f} mm | {v['p95_mm']:.1f} mm | {v['anterior_mm']:+.1f} | "
               f"{v['superior_mm']:+.1f} | {v['lateral_mm']:+.1f} |")
  L += ["", "| Angle | r (IQR) | offset | RMS after the offset | sign |", "|---|---|---|---|---|"]
  for k, v in summ["angles"].items():
    sign = "" if "sign" not in v else f"{v['sign']:+.0f}"
    L.append(f"| {k} | {v['r']:.3f} ({v['r_iqr'][0]:.2f}-{v['r_iqr'][1]:.2f}) | {v['offset']:+.1f} deg | "
             f"{v['rms_after']:.1f} deg | {sign} |")
  L += ["", "Model segment lengths against Plug-in-Gait's (joint centres) and the measured height / leg length "
        "(model - reference, over subjects and sides):", "",
        "| Length | n | mean | SD | mean absolute |", "|---|---|---|---|---|"]
  for k, v in seg.items():
    L.append(f"| {k} | {v['n']} | {v['mean_mm']:+.1f} mm | {v['sd_mm']:.1f} mm | {v['mae_mm']:.1f} mm |")
  text = "\n".join(L) + "\n"
  with open(os.path.join(ik_dir, "pig_accuracy.md"), "w") as f:
    f.write(text)
  print(text)


if __name__ == "__main__":
  main()
