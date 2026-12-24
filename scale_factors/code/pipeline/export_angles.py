"""Joint angles as tables for other software (spreadsheets, MATLAB, pandas): one CSV per trial.

  python pipeline/export_angles.py OUT_DIR [trial ...]      (mocap2myo export angles OUT_DIR)

Per trial OUT_DIR/<trial>.csv, one row per frame of the IK (<M2M_IK_DIR>/<trial>.npz, the repaired one with
M2M_REPAIR=1):
  time (s), frame, solved          1 where the IK solved the frame (else it repeats a solved pose)
  pelvis_tx, pelvis_ty, pelvis_tz  the root's position (m) in the lab (the markers' Z-up world; the IK's
                                   scaled frame divided by its scale)
  pelvis_tilt, pelvis_obliquity,   the pelvis in the trial's walking direction frame (x along the walking
  pelvis_rotation                  direction, z up), deg: YXZ Cardan angles as Plug-in-Gait's (tilt about the
                                   lateral axis, positive anterior; obliquity about the anterior axis, positive
                                   the left side up; rotation about the vertical, positive the right side
                                   forward); from the model's pelvis axes at its neutral pose
  root_qw, root_qx, root_qy, root_qz  the root's orientation (unit quaternion, the model's)
  <joint> ...                      every other joint of the model in its qpos order: hinges in degrees,
                                   slides in metres (MyoFullBody's knee translations follow its knee angle),
                                   ball joints as 4 quaternion columns; with M2M_NECK the neck angles
OUT_DIR/joints.csv lists the columns: name, unit, kind (free / hinge / slide / ball / neck), the joint's range,
whether the IK solves it (else it follows a coupling or stays at the reference pose), and the positive
direction where the model profile names it ([angles]).
"""

import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import config  # noqa: E402


def ik_file(trial):
  rep = os.path.join(config.REPAIR_DIR, f"{trial}.npz") if config.REPAIR else None
  return rep if rep and os.path.exists(rep) else os.path.join(config.IK_DIR, f"{trial}.npz")


def columns(mm):
  """[(name, unit, kind, qpos address, range, solved, direction)] of the model's qpos."""
  import mujoco
  m, prof = mm.m, mm.profile
  direction = {}
  for name, spec in prof.data.get("angles", {}).items():  # knee_flex_r = ["knee_angle_r", 1]
    direction.setdefault(spec[0], f"{name} {'+' if spec[1] > 0 else '-'}")
  solved = set(mm.free)
  out = []
  for j in range(m.njnt):
    nm, adr, t = m.joint(j).name, int(m.jnt_qposadr[j]), m.jnt_type[j]
    rg = tuple(m.jnt_range[j]) if m.jnt_limited[j] else ("", "")
    if t == mujoco.mjtJoint.mjJNT_FREE:
      continue  # the root: written apart
    if t == mujoco.mjtJoint.mjJNT_BALL:
      out += [(f"{nm}_q{c}", "", "ball", adr + k, ("", ""), nm in solved, "") for k, c in enumerate("wxyz")]
      continue
    hinge = t == mujoco.mjtJoint.mjJNT_HINGE
    kind = "neck" if nm in mm_neck(mm) else "hinge" if hinge else "slide"
    rng = tuple(np.degrees(rg)) if hinge and rg[0] != "" else rg
    out.append((nm, "deg" if hinge else "m", kind, adr, rng, nm in solved, direction.get(nm, "")))
  return out


def mm_neck(mm):
  from mocap2myo import ik
  return set(ik.NECK) if mm.neck else set()


def main():
  config.usage(__doc__)
  if len(sys.argv) < 2:
    raise SystemExit(__doc__.strip())
  import mujoco
  from mocap2myo.kinematics import canonical_axes, cardan_yxz
  out = sys.argv[1]
  os.makedirs(out, exist_ok=True)
  names = sys.argv[2:] or config.trials(config.IK_DIR)
  cols_written = None
  for n in names:
    z = np.load(ik_file(n))
    neck = "neck_qpos" in z.files
    mm = config.run_marker_model(config.IK_DIR, config.subject_of(n), neck=neck)
    m, d = mm.m, mm.d
    Q = z["qpos"].astype(np.float64)
    if neck:
      Q = mm.full_qpos(Q, z["neck_qpos"])
    s, rate = float(z["scale"]), float(z["rate"])
    ok = ~z["unsolved_frames"].astype(bool)
    cols = columns(mm)
    pel = m.body(mm.profile.segment_body("pelvis")).id
    ax = canonical_axes(mm.profile, m, pel)
    R = np.full((len(Q), 3, 3), np.nan)
    for t in range(len(Q)):
      d.qpos[:] = Q[t]
      mujoco.mj_kinematics(m, d)
      R[t] = d.xmat[pel].reshape(3, 3) @ ax
    root = Q[:, :3] / s
    prog = root[ok][-1] - root[ok][0] if ok.sum() > 1 else np.array([1.0, 0, 0])
    prog[2] = 0.0
    Xp = prog / np.linalg.norm(prog) if np.linalg.norm(prog) > 1e-6 else np.array([1.0, 0, 0])
    P = np.stack([Xp, np.cross([0.0, 0, 1], Xp), [0.0, 0, 1]])
    pelvis = cardan_yxz(np.einsum("ij,tjk->tik", P, R))
    head = ["time", "frame", "solved", "pelvis_tx", "pelvis_ty", "pelvis_tz", "pelvis_tilt", "pelvis_obliquity",
            "pelvis_rotation", "root_qw", "root_qx", "root_qy", "root_qz"] + [c[0] for c in cols]
    frame0 = int(z["frame0"]) if "frame0" in z.files else 0
    with open(os.path.join(out, f"{n}.csv"), "w", newline="") as f:
      w = csv.writer(f)
      w.writerow(head)
      for t in range(len(Q)):
        vals = [np.degrees(Q[t, c[3]]) if c[1] == "deg" else Q[t, c[3]] for c in cols]
        w.writerow([f"{(frame0 + t) / rate:.4f}", frame0 + t, int(ok[t]), *(f"{x:.5f}" for x in root[t]),
                    *(f"{x:.3f}" for x in pelvis[t]), *(f"{x:.6f}" for x in Q[t, 3:7]),
                    *(f"{x:.4f}" if c[1] == "deg" else f"{x:.6f}" for x, c in zip(vals, cols))])
    if cols_written is None or [c[0] for c in cols] != cols_written:
      with open(os.path.join(out, "joints.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["column", "unit", "kind", "range_min", "range_max", "solved_by_ik", "positive"])
        for c in [("pelvis_tx", "m", "free"), ("pelvis_ty", "m", "free"), ("pelvis_tz", "m", "free"),
                  ("pelvis_tilt", "deg", "free"), ("pelvis_obliquity", "deg", "free"), ("pelvis_rotation", "deg", "free")]:
          w.writerow([*c, "", "", 1, {"pelvis_tilt": "anterior tilt", "pelvis_obliquity": "left side up",
                                       "pelvis_rotation": "right side forward"}.get(c[0], "")])
        for c in cols:
          lo, hi = c[4]
          w.writerow([c[0], c[1], c[2], "" if lo == "" else f"{lo:.4g}", "" if hi == "" else f"{hi:.4g}",
                      int(c[5]), c[6]])
      cols_written = [c[0] for c in cols]
    print(f"{n}: {len(Q)} frames, {len(cols)} joints ({sum(c[5] for c in cols)} solved by the IK) -> {out}/{n}.csv",
          flush=True)


if __name__ == "__main__":
  main()
