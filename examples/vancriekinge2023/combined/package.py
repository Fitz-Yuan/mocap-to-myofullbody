"""OUT/<subject>/<trial>.npz in the layout of the VanCriekinge2023 result set, from the ik/, kin/ and kin/muscles/ of the
study in M2M_ROOT, next to each subject's model.xml (mocap2myo export subjects).  python package.py OUT"""
import os, sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.environ["PYTHONPATH"])
from pipeline import config


def one(a):
  t, out = a
  f = os.path.join(config.MUSCLE_DIR, f"{t}.npz")
  K, n = np.load(os.path.join(config.IK_DIR, f"{t}.npz")), np.load(os.path.join(config.KIN_DIR, f"{t}.npz"))
  z = np.load(f) if os.path.exists(f) else None
  T = len(K["qpos"]); rate = float(K["rate"])
  mom = [k for k in ("L5S1_ext", "L5S1_latbend", "L5S1_twist", "shoulder_r_flex", "shoulder_r_abd", "shoulder_l_flex",
         "shoulder_l_abd", "elbow_r_flex", "elbow_l_flex", "hip_r_ext", "hip_r_abd", "hip_l_ext", "hip_l_abd",
         "knee_r_ext", "knee_l_ext", "ankle_r_plantar", "ankle_l_plantar")]
  f4 = lambda x: np.asarray(x, np.float32)
  d = dict(time=f4(np.arange(T) / rate), rate=f4(rate), qpos=f4(K["qpos"]), joint_names=K["joint_names"],
           unsolved=K["unsolved_frames"].astype(bool), marker_names=K["labels"], marker_error=f4(K["marker_err"]),
           moment_names=np.array(mom), moments=f4(np.stack([n[k] for k in mom], 1)), grf=f4(n["foot_force"]),
           cop=f4(n["foot_cop"]), on_plate=n["foot_source"] == 1, body_kg=f4(n["body_kg"]))
  if z is not None:
    u = z["used"]
    d.update(muscle_names=z["muscles"][u], activation=f4(z["act"][:, u]), muscle_force=f4(z["force"][:, u]),
             moment_reserve=f4(z["reserve"]), moment_uncertain=z["uncertain"], reserve_names=z["comps"])
  s = config.subject_of(t)
  os.makedirs(os.path.join(out, s), exist_ok=True)
  np.savez_compressed(os.path.join(out, s, f"{t}.npz"), **d)
  return z is None


if __name__ == "__main__":
  tr = config.trials(config.IK_DIR)
  with ProcessPoolExecutor(12) as p:
    r = list(p.map(one, [(t, sys.argv[1]) for t in tr]))
  print(len(tr), "trials packaged,", sum(r), "without muscle results")
