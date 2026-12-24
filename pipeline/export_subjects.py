"""Each subject's model for loading elsewhere: the dataset's model scaled to the subject, with the subject's
calibrated markers as sites, the scale factors, and the trials' joint angles on that model.

  python pipeline/export_subjects.py OUT_DIR [subject ...]

Per subject with a calibration (<M2M_IK_DIR>/<subject>_offsets.npz):
  OUT_DIR/<subject>/model.xml     the model scaled to the subject: with M2M_SCALE=segments by its segment
                                  factors (<subject>_scale.json of the IK), else every body by the subject's
                                  height over the model's (the IK's scale); the markers as sites mk_<label> at
                                  their calibrated positions (the marker placement the IK solved with); mesh
                                  paths absolute
  OUT_DIR/<subject>/scale.json    those factors (mocap2myo.scaling.Scaling.load: the same model again)
  OUT_DIR/<subject>/<trial>.npz   qpos [T, nq] on that model (the IK's joint angles, the root translation in
                                  the subject's size), joint_names, rate, unsolved [T] (frames the IK did not
                                  solve), marker_err [T, n] (m, the subject's size; NaN: not seen or rejected),
                                  labels
  OUT_DIR/<subject>/markers.csv   label, body, x, y, z (m, in the body's frame): the calibrated placement
"""

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import config  # noqa: E402
from pipeline.kinetics import model_mass  # noqa: E402
from mocap2myo import scaling  # noqa: E402


def subject_scaling(subj, trials):
  """(Scaling of the subject, factor from the IK's frame to the subject's size)."""
  if config.SCALE == "segments":
    return scaling.Scaling.load(config.scale_file(subj)), 1.0
  s = {float(np.load(os.path.join(config.IK_DIR, f"{t}.npz"))["scale"]) for t in trials}
  if len(s) != 1:
    raise SystemExit(f"{subj}: its trials were solved at different scales {sorted(s)}")
  f = 1.0 / s.pop()  # the IK's markers are the subject's x model height / subject height
  return scaling.Scaling(dict(mode="uniform", factors={g: [f, f, f] for g in scaling.GROUP_NAMES}, uniform=f,
                              note="every body by the subject's height over the model's (M2M_SCALE=uniform)")), f


def export(subj, out):
  trials = [t for t in config.trials(config.IK_DIR) if config.subject_of(t) == subj]
  if not trials:
    return None
  cal = np.load(os.path.join(config.IK_DIR, f"{subj}_offsets.npz"))
  sc, f = subject_scaling(subj, trials)
  mm = config.marker_model(neck=config.NECK)
  active = cal["active"].astype(bool) if "active" in cal.files else mm.active
  off = cal["offsets"].astype(np.float64) * f
  d = os.path.join(out, subj)
  os.makedirs(d, exist_ok=True)
  scaling.write_mjcf(mm.profile, sc, os.path.join(d, "model.xml"), markers=(mm.ms, off, active),
                     mass_of=model_mass(subj, mm.profile))
  sc.save(os.path.join(d, "scale.json"))
  with open(os.path.join(d, "markers.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["label", "body", "x", "y", "z"])
    for l, o, a in zip(mm.ms.LABELS, off, active):
      body = mm.profile.segment_body(mm.ms.segment(l))
      if a and body is not None:
        w.writerow([l, body, *(f"{x:.6f}" for x in o)])
  for t in trials:
    K = np.load(os.path.join(config.IK_DIR, f"{t}.npz"))
    Q = K["qpos"].astype(np.float64).copy()
    Q[:, :3] *= f
    err = K["marker_err"].astype(np.float64) * f
    unsolved = np.isnan(K["marker_err"]).all(1)
    np.savez_compressed(os.path.join(d, f"{t}.npz"), qpos=Q.astype(np.float32), joint_names=K["joint_names"],
                        rate=K["rate"], unsolved=unsolved, marker_err=err.astype(np.float32), labels=K["labels"])
  return dict(trials=len(trials), factor=f, mode=config.SCALE)


def main():
  config.usage(__doc__)
  if len(sys.argv) < 2:
    raise SystemExit(__doc__)
  out = sys.argv[1]
  subs = sys.argv[2:] or sorted({config.subject_of(t) for t in config.trials(config.IK_DIR)})
  done = {}
  for s in subs:
    if not os.path.exists(os.path.join(config.IK_DIR, f"{s}_offsets.npz")):
      print(f"{s}: no calibration, skipped", flush=True)
      continue
    r = export(s, out)
    if r:
      done[s] = r
      print(f"{s}: {r['trials']} trials, scale {r['factor']:.4f} ({r['mode']})", flush=True)
  os.makedirs(out, exist_ok=True)
  json.dump(dict(model=config.MODEL, marker_set=config.MARKER_SET, subjects=done),
            open(os.path.join(out, "index.json"), "w"), indent=1)


if __name__ == "__main__":
  main()
