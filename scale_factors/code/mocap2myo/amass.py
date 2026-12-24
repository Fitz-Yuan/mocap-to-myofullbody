"""AMASS clips into a study folder: virtual markers on the SMPL body.

  mocap2myo import amass AMASS_DIR STUDY --clips LIST.txt --smpl SMPL_DIR [--calibration-from STUDY] [--workers 8]

AMASS (amass.is.tue.mpg.de; SMPL+H parameters fitted to optical motion capture by MoSh++)
as downloaded: AMASS_DIR/<dataset>/<subject>/<clip>_poses.npz. LIST.txt: one AMASS-relative
clip path per line (KIT/3/walking_slow01_poses, with or without .npz; # starts a comment line).

1. Per clip (smpl_markers()): the 32 virtual markers of markersets/smpl_opencap.toml on the
   SMPL mesh (mocap2myo/smpl.py; SMPL_DIR/smpl/SMPL_NEUTRAL.pkl, smpl.is.tue.mpg.de), the
   mesh's lowest point per frame, and the same body standing in SMPL's zero pose
   (STUDY/smpl/<trial>.npz). The body is SMPL's neutral model driven by AMASS's root
   orientation, translation and 21 body joints (the hand joints at zero), as PHC and KINESIS
   use AMASS, with the neutral mean shape for every clip (KINESIS's choice: the clips' own
   SMPL+H shape coefficients on the neutral model gave implausible sizes, a "Female1" at
   1.83 m, and no less foot slide), so the study has one subject, "mean", calibrated once.
   The markers' vertices are smpl.MARKERS (OpenCapBench's choice). The pose parameters
   are rounded to float32 first, as SMPL's float32 implementations take them.
2. Per clip: STUDY/raw/mean/<trial>.trc at the clip's own rate (AMASS's world is Z up,
   metres; the floor moved to z = 0: the 2nd percentile of the mesh's lowest point); the
   static trial raw/mean/mean_static.trc (the standing pose, 1 s), the body's height and mass
   (the mesh's volume at 1000 kg/m^3) in STUDY/anthropometrics.csv; the dataset profile
   STUDY/<study>.toml (datasets/amass.toml). Trial = "mean_<dataset>-<AMASS subject
   folder>-<clip>" (letters, digits and '-' only: '_' separates the subject).
From there: mocap2myo run --dataset STUDY/<study>.toml --gpu --to repair.

--calibration-from STUDY: the body's calibration (ik/mean_offsets.npz) is taken from that
study instead of being made here: one calibration of the one body for several studies.
"""

import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from mocap2myo import smpl
from mocap2myo import study as st
from mocap2myo.smpl import MARKERS
from mocap2myo.study import NAME, Y_UP_TO_Z_UP, write_trc

SUBJECT = "mean"  # the one body (SMPL's neutral mean shape)
FLOOR_PCT = 2.0  # %: the floor is this percentile of the mesh's lowest point
DENSITY = 1000.0  # kg/m^3
STATIC_S = 1.0  # s
CHUNK = 256  # frames per pass through the mesh (memory: ~0.2 GB)


def clean(s):
  return "-".join(NAME.findall(s)) or "x"


def names_for(rel):
  """AMASS-relative path (e.g. KIT/3/walking_slow01_poses.npz) -> (AMASS subject "KIT-3", trial
  "mean_KIT-3-walking-slow01")."""
  parts = rel.split("/")
  folder = clean(f"{parts[0]}-{'-'.join(parts[1:-1])}")
  stem = clean(re.sub(r"_poses$", "", os.path.splitext(parts[-1])[0]))
  if re.fullmatch(r"[\d-]+", stem):  # "09-01" (CMU): a name ending in _<digits>-<digits> is
    stem = f"take{stem}"  # a cut piece to the pipeline (config._NOT_TRIAL), not a trial
  return folder, f"{SUBJECT}_{folder}-{stem}"


def select(amass, clips):
  """AMASS-relative paths of the clips of a list file (one path per line, with or without .npz;
  lines starting with # are comments)."""
  rel = [x if x.endswith(".npz") else x + ".npz" for x in st.read_names(clips)]
  missing = [r for r in rel if not os.path.exists(os.path.join(amass, r))]
  if missing:
    raise SystemExit(f"{len(missing)} clips not in {amass}: {missing[:3]}")
  return rel


def smpl_markers(model, src):
  """One AMASS clip (its npz path) -> the arrays of STUDY/smpl/<trial>.npz: names, markers [T, n, 3]
  (AMASS's world: Z up, metres), lowest [T, 3] (the mesh's lowest vertex per frame), static [n, 3]
  and static_lowest [3] (the body standing in SMPL's zero pose, Y up), stature (m), volume
  (m^3, the mesh's), betas [10] (zero: the mean shape), rate (Hz), source, gender, shape."""
  d = np.load(src)
  rate = float(d["mocap_framerate"] if "mocap_framerate" in d.files else d["mocap_frame_rate"])
  poses = d["poses"][:, :66].astype(np.float32).astype(np.float64)
  trans = d["trans"].astype(np.float32).astype(np.float64)
  idx = np.array(list(MARKERS.values()))
  markers, lowest = [], []
  for s in range(0, len(poses), CHUNK):
    p = poses[s:s + CHUNK]
    v = smpl.vertices(model, p[:, :3], np.concatenate([p[:, 3:66], np.zeros((len(p), 6))], 1), trans[s:s + CHUNK])
    markers.append(v[:, idx])
    lowest.append(v[np.arange(len(v)), v[..., 2].argmin(1)])
  v0 = smpl.vertices(model, np.zeros((1, 3)), np.zeros((1, 69)), np.zeros((1, 3)))[0]
  return dict(names=np.array(list(MARKERS)), markers=np.concatenate(markers).astype(np.float32),
              lowest=np.concatenate(lowest).astype(np.float32), static=v0[idx].astype(np.float32),
              static_lowest=v0[v0[:, 1].argmin()].astype(np.float32), stature=float(v0[:, 1].max() - v0[:, 1].min()),
              volume=smpl.mesh_volume(v0, model["faces"]), betas=np.zeros(10, np.float32), rate=rate,
              source=os.path.abspath(src), gender=str(d["gender"]) if "gender" in d.files else "", shape="mean")


def to_trial(npz):
  """smpl_markers()'s output (the npz) -> (names, trial markers [T, n, 3], static [n, 3], info);
  Z up, metres, the floor at z = 0."""
  d = np.load(npz)
  names = [str(x) for x in d["names"]]
  X = d["markers"].astype(np.float64)
  f = float(np.percentile(d["lowest"][:, 2], FLOOR_PCT))
  X[..., 2] -= f
  S = d["static"].astype(np.float64) @ Y_UP_TO_Z_UP.T
  S[:, 2] -= (d["static_lowest"].astype(np.float64) @ Y_UP_TO_Z_UP.T)[2]
  S[:, :2] -= S[[names.index(f"{s}_{a}SIS") for s in "lr" for a in "AP"], :2].mean(0)  # pelvis over the origin
  info = dict(frames=len(X), rate=float(d["rate"]), source=str(d["source"]), gender=str(d["gender"]),
              shape=str(d["shape"]), height_m=round(float(d["stature"]), 3),
              mass_kg=round(DENSITY * float(d["volume"]), 1), floor_offset_m=round(f, 4))
  return names, X, S, info


_MODEL = None  # the SMPL model of a worker process


def _init(smpl_dir):
  global _MODEL
  _MODEL = smpl.load(smpl_dir)


def _smpl_clip(job):
  """One clip's smpl_markers() into STUDY/smpl/<trial>.npz (job: the clip's path, the npz path)."""
  src, npz = job
  d = smpl_markers(_MODEL, src)
  np.savez(npz[:-4] + ".part.npz", **d)
  os.replace(npz[:-4] + ".part.npz", npz)
  return len(d["markers"]), d["rate"]


def run(amass, study, clips, smpl_dir, calibration_from=None, workers=8):
  amass, study = os.path.abspath(os.path.expanduser(amass)), os.path.abspath(os.path.expanduser(study))
  rel = select(amass, clips)
  smpl.load(smpl_dir)  # fails early on a missing or unreadable model file
  pairs, seen = [], set()
  for r in rel:
    folder, trial = names_for(r)
    t, k = trial, 1
    while t in seen:  # two clips that clean to the same name
      k += 1
      t = f"{trial}-{k}"
    seen.add(t)
    pairs.append((r, folder, t))
  out = os.path.join(study, "smpl")
  os.makedirs(out, exist_ok=True)
  with open(os.path.join(study, "clips.tsv"), "w") as f:
    f.writelines(f"{os.path.join(amass, r)}\t{t}\n" for r, _, t in pairs)
  print(f"{len(pairs)} clips -> {study}", flush=True)
  todo = [(os.path.join(amass, r), os.path.join(out, f"{trial}.npz")) for r, _, trial in pairs
          if not os.path.exists(os.path.join(out, f"{trial}.npz"))]
  with ProcessPoolExecutor(workers, initializer=_init, initargs=(smpl_dir,)) as ex:
    for i, ((_, npz), (frames, rate)) in enumerate(zip(todo, ex.map(_smpl_clip, todo))):
      print(f"[{i + 1}/{len(todo)}] {os.path.basename(npz)[:-4]}: {frames} frames at {rate:g} Hz", flush=True)
  index, anthro = {}, {}
  raw = os.path.join(study, "raw", SUBJECT)
  os.makedirs(raw, exist_ok=True)
  for r, folder, trial in pairs:
    names, X, S, info = to_trial(os.path.join(out, f"{trial}.npz"))
    write_trc(os.path.join(raw, f"{trial}.trc"), names, X, info["rate"])
    if not anthro:  # every clip is the same body: the static trial and its size from the first
      write_trc(os.path.join(raw, f"{SUBJECT}_static.trc"), names,
                np.repeat(S[None], int(STATIC_S * info["rate"]), 0), info["rate"])
      anthro[SUBJECT] = (f"{100 * info['height_m']:.1f}", f"{info['mass_kg']:g}")
    index[trial] = dict(info, amass=r, subject=SUBJECT, amass_subject=folder)
  st.write_anthropometrics(study, anthro)
  prof = st.write_profile(study, "amass", "Written by mocap2myo import amass")
  if calibration_from and st.copy_calibrations(study, [SUBJECT], calibration_from):
    raise SystemExit(f"{calibration_from}: no ik/{SUBJECT}_offsets.npz")
  with open(os.path.join(study, "clips.json"), "w") as f:
    json.dump(index, f, indent=1)
  print(f"{len(index)} trials, {sum(v['frames'] / v['rate'] for v in index.values()) / 3600:.2f} h\n"
        f"next: mocap2myo run --dataset {prof} --gpu --to repair", flush=True)


def add_arguments(ap):
  ap.add_argument("amass", help="the AMASS folder (<dataset>/<subject>/<clip>_poses.npz)")
  ap.add_argument("study", help="the study folder (created)")
  ap.add_argument("--clips", required=True, help="file: AMASS-relative clip paths, one per line")
  ap.add_argument("--smpl", required=True,
                  help="folder with smpl/SMPL_NEUTRAL.pkl (the SMPL model, smpl.is.tue.mpg.de)")
  ap.add_argument("--calibration-from", help="a study whose ik/mean_offsets.npz this study uses")
  ap.add_argument("--workers", type=int, default=8, help="parallel processes for the SMPL step (default 8)")


def run_args(a):
  """run() with the command line's arguments."""
  run(a.amass, a.study, a.clips, a.smpl, a.calibration_from, a.workers)
