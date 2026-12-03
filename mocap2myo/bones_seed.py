"""BONES-SEED takes into study folders: virtual markers on each take's SOMA BVH skeleton.

  mocap2myo import bones-seed BONES_SEED_DIR OUT [--takes LIST ...] [--where COLUMN=VALUE ...]
                              [--exclude LIST ...] [--calibration-takes LIST ...] [--calibration-from DIR]
                              [--workers N]

BONES-SEED (Motion Data by Bones Studio (https://bones.studio/); licence: neither the motion nor motion
retargeted from it may be redistributed). BONES_SEED_DIR is the download
(huggingface.co/datasets/bones-studio/seed): the metadata
(metadata/seed_metadata_v*.csv, the newest is read), the base rig
(soma_shapes/soma_base_rig/soma_base_skel_minimal.bvh) and the motion, either as
soma_proportional.tar.gz (read as one stream, nothing extracted) or extracted
(soma_proportional/bvh/<date>/<take>.bvh).

The takes: those of the --takes lists (default: every take of the metadata), with --where only those whose
metadata column has that value (content_props=0: no props), without those of the --exclude lists. A take
list is a text file with one take per line -- the metadata's filename (walk_forward_relax_003__A005, or
walk_forward_relax_003__A005_M for the provider's mirrored copy of it) or the trial name it becomes
(A005_walk-forward-relax-003) -- or a CSV whose first column holds them (a header row and repeated names
are skipped); # starts a comment line. The takes are grouped into studies of whole actors (group()).
--calibration-takes LIST: the takes each subject is calibrated on (<study>/calibration_trials.txt, which the
profile's calib_trials names; a subject with none there is calibrated on 10 of its trials drawn at random,
calib_max_trials, so its calibration depends on the study's other takes); those not among the takes above
are converted only for the calibration. <study>/trials.txt lists the study's other trials: the ones to
export (mocap2myo export motion OUT ... $(cat <study>/trials.txt)).

Per take: the BVH's forward kinematics (mocap2myo.bvh; the file is Y up, cm, facing +z), the
50 markers of markersets/soma_bvh.toml on the BVH skeleton (see there: BVH joints, or the
model's landmark-to-joint-centre vectors carried by the BVH segment rotations; the segment
rotations at the SOMA base rig's T-pose are the rig's anatomical neutral, the arms brought
down by the rotation that takes the T-pose upper arm onto the model's), every
2nd frame (RATE, 60 Hz), written as OUT/<study>/raw/<subject>/<trial>.trc (Z up, metres,
the floor at z = 0: the 2nd percentile over frames of the lowest foot landmark below its
height in the model's neutral stance). Subject = the actor (A412; the mirrored takes are
subject A412M, calibrated on their own), trial = "<subject>_<motion name>" (letters, digits
and '-'). No static trial: the calibration uses quiet standing in the trials (most takes
start and end standing). Subject height in anthropometrics.csv: from the BVH skeleton
(finish()), not the metadata's stature. A study whose clips.json exists is skipped (rerun
to resume); the takes of one study must come in one import.
From there: mocap2myo run --dataset OUT/<study>/<study>.toml --gpu --to repair.

--calibration-from DIR: each subject's calibration is copied from the study DIR or the studies in it
(mocap2myo.study.copy_calibrations), so its new takes are solved with the marker offsets of
its takes there (e.g. an actor's box and seat takes on the calibration of its flat-ground takes).
"""

from __future__ import annotations

import csv
import glob
import json
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mocap2myo import bvh
from mocap2myo import study as st
from mocap2myo.study import NAME, Y_UP_TO_Z_UP, write_trc

BASE_RIG = os.path.join("soma_shapes", "soma_base_rig", "soma_base_skel_minimal.bvh")
SOURCE_RATE = 120.0  # Hz, every BONES-SEED BVH
RATE = 60.0  # Hz: every 2nd BVH frame
FLOOR_PCT = 2.0  # %: the floor under the lowest foot landmark, robust to a few frames of noise
# A take with frames whose forward kinematics is not finite (a few BVH files: A001
# rage_amateurl_003, frames 605-749 at 60 Hz) keeps its longest run of finite frames; a take
# whose run is shorter than this is not converted (a complete short take is kept)
MIN_VALID_S = 1.0
STUDY_HOURS = 2.5  # group(): studies of whole actors of about this much motion (the GPU IK solves a study at once)
SIDE = {"l": "Left", "r": "Right"}
M_C2B = Y_UP_TO_Z_UP.T  # canonical (z up, facing -y) -> BVH (y up, facing +z)

# label (side letter templated) -> ("joint", bvh joint) or ("frame", model anchor landmark, bvh anchor joint,
# bvh frame joint, arm)
RULES = {}
for s, S in SIDE.items():
  U = s.upper() + "_"
  RULES.update({
    U + "hip": ("joint", f"{S}Leg"), U + "knee": ("joint", f"{S}Shin"), U + "ankle": ("joint", f"{S}Foot"),
    U + "mtp": ("joint", f"{S}ToeBase"), U + "shoulder": ("joint", f"{S}Arm"), U + "elbow": ("joint", f"{S}ForeArm"),
    U + "wrist": ("joint", f"{S}Hand"), U + "mc2": ("joint", f"{S}HandIndex2"),
    U + "mc3": ("joint", f"{S}HandMiddle2"), U + "mc5": ("joint", f"{S}HandPinky2"),
    U + "ASIS": ("frame", f"hip_{s}", f"{S}Leg", "Hips", False),
    U + "PSIS": ("frame", f"hip_{s}", f"{S}Leg", "Hips", False),
    U + "knee_lat": ("frame", f"knee_{s}", f"{S}Shin", f"{S}Leg", False),
    U + "knee_med": ("frame", f"knee_{s}", f"{S}Shin", f"{S}Leg", False),
    U + "ankle_lat": ("frame", f"ankle_{s}", f"{S}Foot", f"{S}Shin", False),
    U + "ankle_med": ("frame", f"ankle_{s}", f"{S}Foot", f"{S}Shin", False),
    U + "heel": ("frame", f"ankle_{s}", f"{S}Foot", f"{S}Foot", False),
    U + "mt1": ("frame", f"ankle_{s}", f"{S}Foot", f"{S}Foot", False),
    U + "mt5": ("frame", f"ankle_{s}", f"{S}Foot", f"{S}Foot", False),
    U + "toe": ("frame", f"mtp_{s}", f"{S}ToeBase", f"{S}ToeBase", False),  # ToeEnd is ~5 cm past the model toe
    U + "elbow_lat": ("frame", f"elbow_{s}", f"{S}ForeArm", f"{S}Arm", True),
    U + "elbow_med": ("frame", f"elbow_{s}", f"{S}ForeArm", f"{S}Arm", True),
  })
RULES.update({"neck_base": ("joint", "Neck1"), "sacrum": ("frame", "hip_l", "LeftLeg", "Hips", False)})
for lab in ("C7", "jugular", "xiphoid", "T10"):
  RULES[lab] = ("frame", "neck_base", "Neck1", "Chest", False)
SOLE = ("L_heel", "L_mt1", "L_mt5", "L_toe", "R_heel", "R_mt1", "R_mt5", "R_toe")


def _rot_between(a, b):
  a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
  v, c = np.cross(a, b), float(a @ b)
  K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
  return np.eye(3) + K + K @ K / (1 + c)


class Model:
  """What the conversion needs from the model and the base rig, computed once per process."""

  def __init__(self, base_rig):
    from mocap2myo import landmarks
    from mocap2myo import markerset
    from mocap2myo import profile as prof
    res = landmarks.compute("myofullbody")
    lm = res.landmarks
    self.height_m = float(res.model_height) + prof.load("myofullbody").soft_tissue  # the pipeline's model height
    pos = {k: v.pos for k, v in lm.items()}
    pos["neck_base"] = 0.5 * (pos["c7"] + pos["jugular"])
    ms = markerset.load("soma_bvh")
    self.labels = ms.LABELS
    self.target = {}
    for lab in self.labels:
      mk = ms.markers[lab]
      p = pos[mk.landmark]
      if mk.along:
        p = p + mk.along[1] * (pos[mk.along[0]] - p)
      self.target[lab] = p
    self.pos = pos
    with open(base_rig) as f:
      base = bvh.parse(f.read())
    P0, G0 = bvh.fk(base, base.frames[:1])
    self.G0 = {n: G0[0, i] for i, n in enumerate(base.names)}
    P0c = {n: Y_UP_TO_Z_UP @ P0[0, i] for i, n in enumerate(base.names)}
    self.arm = {s: _rot_between(pos[f"elbow_{s}"] - pos[f"shoulder_{s}"], P0c[f"{S}ForeArm"] - P0c[f"{S}Arm"])
                for s, S in SIDE.items()}
    self.model_len = self._lengths(pos)
    self.neutral_z = {lab: self.target[lab][2] for lab in SOLE}

  @staticmethod
  def _lengths(p):
    return sum(np.linalg.norm(p[f"{a}_{s}"] - p[f"{b}_{s}"]) for s in "lr"
               for a, b in (("hip", "knee"), ("knee", "ankle"), ("shoulder", "elbow"), ("elbow", "wrist")))


_BASE_RIG = None
_MODEL = None


def _init(base_rig):
  global _BASE_RIG
  _BASE_RIG = base_rig


def _model():
  global _MODEL
  if _MODEL is None:
    _MODEL = Model(_BASE_RIG)
  return _MODEL


def _longest_run(mask):
  """(start, length) of the longest run of True in a 1-D boolean array."""
  best, start, cur = (0, 0), 0, 0
  for i, v in enumerate(mask):
    if v:
      if cur == 0:
        start = i
      cur += 1
      if cur > best[1]:
        best = (start, cur)
    else:
      cur = 0
  return best


def markers(text: str, step: int):
  """BVH text -> (labels, markers [T, n, 3] Z up m, floor offset m, size ratio, rate, (first kept frame, source
  frames))."""
  mo = _model()
  sk = bvh.parse(text)
  F = sk.frames[::step]
  P, G = bvh.fk(sk, F)
  J = {n: i for i, n in enumerate(sk.names)}
  Pc = {n: Y_UP_TO_Z_UP @ P[0, i] / 100.0 for i, n in enumerate(sk.names)}
  bvh_len = sum(np.linalg.norm(Pc[f"{S}{a}"] - Pc[f"{S}{b}"]) for S in SIDE.values()
                for a, b in (("Leg", "Shin"), ("Shin", "Foot"), ("Arm", "ForeArm"), ("ForeArm", "Hand")))
  k = bvh_len / mo.model_len
  X = np.zeros((len(F), len(mo.labels), 3))
  for i, lab in enumerate(mo.labels):
    r = RULES[lab]
    if r[0] == "joint":
      v = P[:, J[r[1]]]
    else:
      _, anchor, aj, fj, arm = r
      d = mo.target[lab] - mo.pos[anchor]
      if arm:
        d = mo.arm[lab[0].lower()] @ d
      d_local = mo.G0[fj].T @ (M_C2B @ d) * (100.0 * k)
      v = P[:, J[aj]] + np.einsum("tab,b->ta", G[:, J[fj]], d_local)
    X[:, i] = v
  X = X @ Y_UP_TO_Z_UP.T / 100.0
  ok = np.isfinite(X).all(axis=(1, 2))
  a0, n = _longest_run(ok)
  rate = round(1.0 / sk.dt) / step
  if n == 0 or (n < len(ok) and n < MIN_VALID_S * rate):
    raise ValueError(f"longest run of finite frames {n} < {MIN_VALID_S} s ({len(X)} frames)")
  X = X[a0:a0 + n]
  idx = [mo.labels.index(lab) for lab in SOLE]
  low = (X[:, idx, 2] - k * np.array([mo.neutral_z[lab] for lab in SOLE])).min(1)
  f = float(np.percentile(low, FLOOR_PCT))
  X[..., 2] -= f
  return mo.labels, X.astype(np.float32), f, k, rate, (a0, len(ok))


def mirrored(row):
  return str(row["is_mirror"]) in ("True", "1", "true")


def names_for(row):
  """(subject, trial) of a metadata row."""
  subject = row["take_actor"] + ("M" if mirrored(row) else "")
  stem = row["filename"].rsplit("__", 1)[0]  # some motion names contain "__" (idle_one_foot_left__001__A021)
  return subject, f"{subject}_{'-'.join(NAME.findall(stem))}"


def _convert(job):
  text, row, study, step = job
  subject, trial = names_for(row)
  try:
    labels, X, f, k, rate, (a0, n_all) = markers(text, step)
  except Exception as e:  # noqa: BLE001 (a broken file must not stop the others; listed in failed_clips.json)
    return trial, None, f"{type(e).__name__}: {e}"
  raw = os.path.join(study, "raw", subject)
  os.makedirs(raw, exist_ok=True)
  write_trc(os.path.join(raw, f"{trial}.trc"), labels, X, rate)
  info = dict(frames=len(X), rate=rate, source=row["move_soma_proportional_path"], subject=subject,
              mirrored=subject.endswith("M"), size_ratio=round(k, 4), floor_offset_m=round(f, 4),
              first_frame=int(a0), source_frames=int(n_all),
              height_cm=float(row["actor_height_cm"]), mass_kg=float(row["actor_weight_kg"]))
  return trial, info, None


def finish(study, rows, results, calibration_from=None):
  """The study's anthropometrics.csv, profile and clips.json (last: it marks the study done).
  Height in anthropometrics.csv = the model's height x the BVH skeleton's limb length over the
  model's (the pipeline scales the markers by model height / subject height, so the skeleton
  comes out at the model's size). The measured stature (metadata, in clips.json) differs from
  it by -4 to +8 % (A414 184 cm with a skeleton of 0.988 x the model, A504 188 cm / 1.037):
  scaled by stature, the shoulders were 5-8 cm off and A504's were rejected in every frame."""
  index, failed, ks = {}, {}, {}
  for trial, info, err in results:
    if info is None:
      failed[trial] = err
    else:
      index[trial] = info
      ks.setdefault(info["subject"], []).append(info["size_ratio"])
  h_model = _model().height_m
  anthro = {}
  for row in rows:
    subject, _ = names_for(row)
    if subject in ks:
      anthro[subject] = (f"{100 * h_model * float(np.median(ks[subject])):.1f}", f"{float(row['actor_weight_kg']):g}")
  st.write_anthropometrics(study, anthro)
  cal = sorted(names_for(r)[1] for r in rows if r.get("calibration") and names_for(r)[1] in index)
  with open(os.path.join(study, "calibration_trials.txt"), "w") as f:
    f.write("# the trials each subject is calibrated on (--calibration-takes; profile calib_trials)\n"
            + "".join(t + "\n" for t in cal))
  keep = sorted(names_for(r)[1] for r in rows if r["export"] and names_for(r)[1] in index)
  with open(os.path.join(study, "trials.txt"), "w") as f:  # every trial but the calibration-only ones
    f.write("".join(t + "\n" for t in keep))
  st.write_profile(study, "bones_seed", "Written by mocap2myo import bones-seed")
  if calibration_from:
    missing = st.copy_calibrations(study, anthro, calibration_from)
    if missing:
      print(f"  ! {os.path.basename(study)}: no calibration in {calibration_from} for {missing}: "
            "calibrated on their takes here", flush=True)
  if failed:
    with open(os.path.join(study, "failed_clips.json"), "w") as f:
      json.dump(failed, f, indent=1)
  with open(os.path.join(study, "clips.json"), "w") as f:
    json.dump(index, f, indent=1)
  print(f"{study}: {len(index)} trials ({sum(v['frames'] / v['rate'] for v in index.values()) / 3600:.2f} h), "
        f"{len(anthro)} subjects, {len(failed)} failed", flush=True)


def _read_json(path):
  if not os.path.exists(path):
    return {}
  with open(path) as f:
    return json.load(f)


def group(rows):
  """{study: rows}: studies of whole actors of about STUDY_HOURS of motion, the provider's
  original takes first (studies a000, a001, ...), then the mirrored ones (b000, ...). Actors in
  name order, their takes in the list's order."""
  out = {}
  for phase, mir in (("a", False), ("b", True)):
    by = {}
    for r in rows:
      if mirrored(r) == mir:
        by.setdefault(r["take_actor"], []).append(r)
    part, cur = 0, []
    for g in (by[actor] for actor in sorted(by)):
      cur += g
      if sum(int(r["move_duration_frames"]) for r in cur) / SOURCE_RATE / 3600 >= STUDY_HOURS:
        out[f"{phase}{part:03d}"], part, cur = cur, part + 1, []
    if cur:
      out[f"{phase}{part:03d}"] = cur
  return out


def metadata(root, columns=()):
  """{take: metadata row} of the newest metadata/seed_metadata_v*.csv under root (the columns the import
  needs and `columns`)."""
  found = sorted(glob.glob(os.path.join(root, "metadata", "seed_metadata_v*.csv")))
  if not found:
    raise SystemExit(f"no metadata/seed_metadata_v*.csv under {root}")
  keep = ("filename", "move_soma_proportional_path", "take_actor", "is_mirror", "move_duration_frames",
          "actor_height_cm", "actor_weight_kg", *columns)
  with open(found[-1], newline="") as f:
    rows = csv.DictReader(f)
    missing = [c for c in columns if c not in rows.fieldnames]
    if missing:
      raise SystemExit(f"{found[-1]}: no column {missing}")
    return {r["filename"]: {k: r[k] for k in keep} for r in rows}


def read_list(paths, meta):
  """The takes (metadata filenames) of take lists (module docstring), in the lists' order, each once."""
  by_trial = {names_for(r)[1]: t for t, r in meta.items()}
  out = {}
  for path in paths:
    lines = st.read_names(path)
    unknown = [x for x in lines if x not in meta and x not in by_trial]
    if unknown:
      raise SystemExit(f"{path}: {len(unknown)} names are no take of the metadata, e.g. {unknown[:3]}")
    out.update((by_trial.get(x, x), None) for x in lines)
  return list(out)


def choose(meta, takes=(), where=(), exclude=(), calibration_takes=()):
  """The metadata rows of the takes to convert (module docstring), each with "export" (one of the chosen
  takes) and "calibration" (a calibration take). where: [(column, value), ...]."""
  chosen = read_list(takes, meta) if takes else list(meta)
  chosen = [t for t in chosen if all(meta[t][c] == v for c, v in where)]
  gone = set(read_list(exclude, meta))
  chosen = [t for t in chosen if t not in gone]
  calib = read_list(calibration_takes, meta)
  cal_set, chosen_set = set(calib), set(chosen)
  return ([dict(meta[t], calibration=t in cal_set, export=True) for t in chosen]
          + [dict(meta[t], calibration=True, export=False) for t in calib if t not in chosen_set])


def run(root, out, takes=(), where=(), exclude=(), calibration_takes=(), calibration_from=None, workers=8):
  """takes, exclude, calibration_takes: take lists (paths); where: ["COLUMN=VALUE", ...] (module docstring)."""
  root, out = os.path.abspath(os.path.expanduser(root)), os.path.abspath(os.path.expanduser(out))
  base_rig = os.path.join(root, BASE_RIG)
  if not os.path.exists(base_rig):
    raise SystemExit(f"{base_rig}: the SOMA base rig is not there (download soma_shapes/soma_base_rig/)")
  tar = os.path.join(root, "soma_proportional.tar.gz")
  if not os.path.isdir(os.path.join(root, "soma_proportional")) and not os.path.exists(tar):
    raise SystemExit(f"neither {root}/soma_proportional/ nor {tar}")
  cond = [w.split("=", 1) for w in where]
  if any(len(c) != 2 for c in cond):
    raise SystemExit(f"--where {where}: expected COLUMN=VALUE")
  studies = group(choose(metadata(root, [c for c, _ in cond]), takes, cond, exclude, calibration_takes))
  step = max(1, round(SOURCE_RATE / RATE))
  todo, rows_by = {}, {}
  for name, rows in studies.items():
    study = os.path.join(out, name)
    trials = [names_for(r)[1] for r in rows]
    if os.path.exists(os.path.join(study, "clips.json")):  # done before: only if it holds these takes
      done = (set(_read_json(os.path.join(study, "clips.json")))
              | set(_read_json(os.path.join(study, "failed_clips.json"))))
      new = [t for t in trials if t not in done]
      if new:
        raise SystemExit(f"{study} exists without {len(new)} of these takes (e.g. {new[:2]}): import them into "
                         "another folder")
      continue
    if len(set(trials)) != len(trials):
      raise SystemExit(f"{name}: two takes with the same trial name: "
                       f"{sorted({t for t in trials if trials.count(t) > 1})[:3]}")
    rows_by[study] = rows
    todo.update((r["move_soma_proportional_path"], (r, study)) for r in rows)
  print(f"{len(todo)} takes into {len(rows_by)} studies ({len(studies) - len(rows_by)} done before), "
        f"every {step} frames of {SOURCE_RATE:g} Hz, {workers} workers", flush=True)
  if not todo:  # every study done: the 45 GB stream need not be read
    return
  _init(base_rig)

  def jobs():
    if os.path.isdir(os.path.join(root, "soma_proportional")):
      for path, (row, study) in todo.items():
        with open(os.path.join(root, path)) as f:
          yield f.read(), row, study, step
    else:
      left = set(todo)
      with tarfile.open(tar, "r|gz") as tf:
        for mem in tf:
          if mem.isfile() and mem.name in left:
            left.remove(mem.name)
            row, study = todo[mem.name]
            yield tf.extractfile(mem).read().decode(), row, study, step
            if not left:  # the rest of the file need not be read
              break

  results = {}
  n = 0
  with ProcessPoolExecutor(workers, initializer=_init, initargs=(base_rig,)) as ex:
    pending = []
    for job in jobs():
      pending.append((job[2], ex.submit(_convert, job)))
      if len(pending) >= 4 * workers:
        s, fu = pending.pop(0)
        results.setdefault(s, []).append(fu.result())
        n += 1
        if n % 2000 == 0:
          print(f"  {n} / {len(todo)}", flush=True)
    for s, fu in pending:
      results.setdefault(s, []).append(fu.result())
  for study, rows in rows_by.items():
    got = results.get(study, [])
    if len(got) < len(rows):
      print(f"{study}: {len(rows) - len(got)} takes not found in the source", flush=True)
    finish(study, rows, got, calibration_from)


def run_args(a):
  """run() with the command line's arguments."""
  run(a.bones_seed, a.out, a.takes, a.where, a.exclude, a.calibration_takes, a.calibration_from, a.workers)


def add_arguments(ap):
  ap.add_argument("bones_seed", help="the BONES-SEED download (metadata/, soma_shapes/, soma_proportional.tar.gz or "
                                     "soma_proportional/)")
  ap.add_argument("out", help="folder of the study folders (created)")
  ap.add_argument("--takes", nargs="+", default=[], help="take list(s) (default: every take of the metadata)")
  ap.add_argument("--where", nargs="+", default=[], metavar="COLUMN=VALUE",
                  help="only the takes whose metadata column has this value (e.g. content_props=0)")
  ap.add_argument("--exclude", nargs="+", default=[], help="take list(s) of takes to leave out")
  ap.add_argument("--calibration-takes", nargs="+", default=[],
                  help="take list(s): the takes each subject is calibrated on (converted also if not chosen)")
  ap.add_argument("--calibration-from", help="a study folder, or a folder of study folders, whose subject "
                                              "calibrations the new studies use")
  ap.add_argument("--workers", type=int, default=8, help="parallel processes (default 8)")
