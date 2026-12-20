"""Our joint angles and moments against the Plug-in-Gait model outputs a Vicon C3D carries.

Vicon Nexus stores its Plug-in-Gait results as POINT channels (LHipAngles, LKneeMoment, ...);
pipeline/read_raw.py keeps them in the cache as other_labels / other_data. This compares, per
trial and side, hip flexion / adduction, knee flexion, ankle dorsiflexion and elbow flexion,
the hip / knee / ankle sagittal moments and the joint powers: correlation, mean difference (offset) and RMS
difference after removing that offset. The sign of each Vicon moment against ours is taken
from the data (reported) and the unit from the size of the values (N mm, or N mm per kg).
Frames where Vicon has no value (NaN or exactly 0) are skipped, and moments and powers are compared
only while that side's foot alone stands on a force plate (Vicon's moments leave the ground out
otherwise; with both feet on one plate, or a foot partly on it, neither side's force is measured).

Writes <M2M_KIN_DIR>/pig_compare.json and .md.
  python pipeline/validate/pig_compare.py [trial ...]
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from pipeline import config  # noqa: E402

ANGLES = [("hip flexion", "HipAngles", 0, "hip_flexion"), ("hip adduction", "HipAngles", 1, "hip_adduction"),
          ("knee flexion", "KneeAngles", 0, "knee_angle"), ("ankle dorsiflexion", "AnkleAngles", 0, "ankle_angle"),
          ("elbow flexion", "ElbowAngles", 0, "elbow_flex")]
MOMENTS = [("hip extension", "HipMoment", 0, "hip_{s}_ext"), ("knee extension", "KneeMoment", 0, "knee_{s}_ext"),
           ("ankle plantarflexion", "AnkleMoment", 0, "ankle_{s}_plantar")]
# joint power: ours = the sagittal moment x the joint's angular velocity in the moment's direction (the angle
# low-passed as the inverse dynamics filters the motion, M2M_KIN_LOWPASS_HZ); Plug-in-Gait's is the total
# power (all three planes, its Z component), in W/kg
POWERS = [("hip power", "HipPower", "hip_{s}_ext", "hip_flex"), ("knee power", "KneePower", "knee_{s}_ext", "knee_flex"),
          ("ankle power", "AnklePower", "ankle_{s}_plantar", "ankle_dorsi")]


def stats(a, b):
  ok = np.isfinite(a) & np.isfinite(b)
  if ok.sum() < 10:
    return None
  a, b = a[ok], b[ok]
  d = a - b
  return dict(n=int(ok.sum()), r=float(np.corrcoef(a, b)[0, 1]), offset=float(d.mean()),
              rms_after=float(d.std()), rms=float(np.sqrt((d**2).mean())))


def vicon(cache, label, axis):
  labels = list(cache["other_labels"])
  if label not in labels:
    return None
  x = cache["other_data"][:, labels.index(label), axis].astype(np.float64)
  x[(x == 0) | ~np.isfinite(x)] = np.nan
  return x


# a trial whose plates measure a vertical force above this (body weights) is left out of the moment and power
# comparison: walking peaks at ~1.2 body weights (this dataset: median 1.25, 99th percentile 1.47), running 2.5-3
MAX_PLATE_BW = 3.0


def clean(K, side, n):
  """[n] frames where this foot alone stands on a force plate (the inverse dynamics' foot_source 1: the plate's
  force is this foot's). Elsewhere (both feet on one plate, a foot partly on it, no plate) neither ours nor
  Plug-in-Gait's moments rest on a measured force of this foot alone; a file without foot_source: every frame."""
  if "foot_source" not in K.files:
    return np.ones(n, bool)
  src = K["foot_source"][:n, "lr".index(side)]
  out = np.zeros(n, bool)
  out[:len(src)] = src == 1
  return out


def compare(trial):
  cache = np.load(os.path.join(config.CACHE_DIR, f"{trial}.npz"))
  ik = np.load(os.path.join(config.IK_DIR, f"{trial}.npz"))
  names = list(ik["joint_names"])
  import mujoco  # noqa: F401  (the model's qpos layout comes from the IK file's joint names)
  mm = config.marker_model()
  m = mm.m
  angle = {"hip_flexion": "hip_flex", "hip_adduction": "hip_add", "knee_angle": "knee_flex",
           "ankle_angle": "ankle_dorsi", "elbow_flex": "elbow_flex"}  # -> the profile's [angles]
  Q = ik["qpos"].astype(np.float64)
  out = {}
  for side, S in (("l", "L"), ("r", "R")):
    for name, lab, ax, j in ANGLES:
      v = vicon(cache, f"{S}{lab}", ax)
      a = mm.profile.angle(f"{angle[j]}_{side}")
      if v is None or a is None or a[0] not in names:
        continue
      ours = np.degrees(a[1] * Q[:, m.jnt_qposadr[m.joint(a[0]).id]])
      n = min(len(v), len(ours))
      out[f"{name} {S}"] = stats(ours[:n], v[:n])
  kp = os.path.join(config.KIN_DIR, f"{trial}.npz")
  K = np.load(kp) if os.path.exists(kp) else None
  if K is not None and "plates_fz" in K.files and np.isfinite(K["plates_fz"]).any():
    W = (float(K["body_kg"]) + float(K["extra_kg"])) * 9.81
    peak = float(np.nanmax(np.abs(K["plates_fz"]))) / W
    if peak > MAX_PLATE_BW:  # a vertical force no walking produces: the plate channels are broken
      out["plates_implausible_bw"] = round(peak, 1)
      K = None
  if K is not None:
    mass = float(K["body_kg"]) + float(K["extra_kg"])
    for side, S in (("l", "L"), ("r", "R")):
      for name, lab, ax, key in MOMENTS:
        v = vicon(cache, f"{S}{lab}", ax)
        k = key.format(s=side)
        if v is None or k not in K.files:
          continue
        ours = K[k].astype(np.float64)
        n = min(len(v), len(ours))
        # Plug-in-Gait counts the ground reaction only while the foot is on a plate; with the
        # foot on the floor beside the plates its moments leave the ground out. Compare only
        # where Vicon has this side's ground reaction.
        grf = vicon(cache, f"{S}GroundReactionForce", 2)
        if grf is None:
          continue
        v = np.where(np.isfinite(grf[:n]) & clean(K, side, n), v[:n], np.nan) / 1000.0  # N mm -> N m
        if np.nanmax(np.abs(v)) < 10:  # Plug-in-Gait often normalises by body mass
          v = v * mass
        st = stats(ours[:n], v)
        if st is None:
          continue
        sign = 1.0
        if st["r"] < 0:  # Vicon's axis points the other way for this joint
          sign, st = -1.0, stats(ours[:n], -v)
        st["vicon_sign"] = sign
        out[f"{name} moment {S}"] = st
    from mocap2myo.kinetics import lowpass
    for side, S in (("l", "L"), ("r", "R")):
      for name, lab, key, ang in POWERS:
        v = vicon(cache, f"{S}{lab}", 2)
        a = mm.profile.angle(f"{ang}_{side}")
        k = key.format(s=side)
        grf = vicon(cache, f"{S}GroundReactionForce", 2)
        if v is None or a is None or k not in K.files or grf is None:
          continue
        q = a[1] * Q[:, m.jnt_qposadr[m.joint(a[0]).id]]  # the named motion (flexion, dorsiflexion) positive
        w = -np.gradient(lowpass(q, float(K["rate"]), config.KIN_LOWPASS_HZ)) * float(K["rate"])  # the moment's way
        ours = K[k].astype(np.float64) * w
        n = min(len(v), len(ours))
        v = np.where(np.isfinite(grf[:n]) & clean(K, side, n), v[:n], np.nan)
        if np.nanmax(np.abs(v)) < 20:  # W/kg
          v = v * mass
        st = stats(ours[:n], v)
        if st is not None:
          out[f"{name} {S}"] = st
  return out


def main():
  config.usage(__doc__)
  trials = sys.argv[1:] or [t for t in config.trials(config.IK_DIR)
                            if os.path.exists(os.path.join(config.CACHE_DIR, f"{t}.npz"))]
  per = {}
  for t in trials:
    res = compare(t)
    per[t] = {k: v for k, v in res.items() if isinstance(v, dict)}
    flag = res.get("plates_implausible_bw")
    if flag:
      print(t, f"force plates implausible ({flag} body weights): left out of the moments and powers", flush=True)
    print(t, {k: round(v["r"], 3) for k, v in per[t].items()}, flush=True)
  keys = sorted({k for v in per.values() for k in v})
  med = {k: {s: float(np.median([per[t][k][s] for t in per if k in per[t]])) for s in ("r", "offset", "rms_after", "rms")}
         for k in keys}
  os.makedirs(config.KIN_DIR, exist_ok=True)
  json.dump(dict(per_trial=per, median=med, trials=len(per)),
            open(os.path.join(config.KIN_DIR, "pig_compare.json"), "w"), indent=1)
  lines = [f"Ours vs Vicon Plug-in-Gait, median over {len(per)} trials", "",
           "| Quantity | r | offset | RMS after the offset |", "|---|---|---|---|"]
  for k, v in med.items():
    u = "N m" if "moment" in k else "W" if "power" in k else "deg"
    lines.append(f"| {k} | {v['r']:.3f} | {v['offset']:+.1f} {u} | {v['rms_after']:.1f} {u} |")
  open(os.path.join(config.KIN_DIR, "pig_compare.md"), "w").write("\n".join(lines) + "\n")
  print("\n".join(lines))


if __name__ == "__main__":
  main()
