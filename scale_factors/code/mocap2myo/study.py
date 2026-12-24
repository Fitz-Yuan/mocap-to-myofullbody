"""Writing study folders from a public dataset (mocap2myo import ...): the shared parts.

A study folder is what `mocap2myo run` reads: the dataset profile <study>/<study>.toml, the
trials under <study>/raw/, anthropometrics.csv. The importers (mocap2myo/bones_seed.py,
amass.py, gait120.py) write the profile from the dataset's documented profile in datasets/
of the repository, with its name and root set to the study, so that every setting the
dataset needs (marker set, naming, the calibration and IK settings) comes with it.

A study can also take its subjects' calibrations from another study (calibration_from):
each subject's <subject>_offsets.npz is copied into the new study's ik/ folder, where
pipeline/solve_ik.py uses it instead of calibrating again. That is how a subject's new takes
are solved with the same marker offsets as its earlier ones (BONES-SEED box and seat takes on
the actor's calibration from the flat takes; one SMPL body calibrated once for several
studies).
"""

from __future__ import annotations

import glob
import os
import re
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
Y_UP_TO_Z_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])  # (x, y, z) -> (x, -z, y)
NAME = re.compile(r"[A-Za-z0-9-]+")  # the characters of a subject or trial name ('_' separates the subject)


def write_trc(path, names, X, rate):
  """A TRC file of markers X [T, n, 3] (metres) at rate (Hz)."""
  from mocap2myo.tak import write_trc as _write
  _write(path, dict(names=names, xyz=X, rate=rate))


def write_profile(study, template, note):
  """<study>/<study>.toml: datasets/<template>.toml with name = the study's folder name and
  root = the study folder (the rest unchanged). note: one line saying who wrote it."""
  src = REPO / "datasets" / f"{template}.toml"
  if not src.exists():
    raise SystemExit(f"{src}: the dataset profile is not there (mocap2myo import runs from a clone)")
  study = os.path.abspath(study)
  name = os.path.basename(study)
  text = src.read_text()
  text, n_name = re.subn(r'(?m)^name = ".*"$', f'name = "{name}"', text, count=1)
  text, n_root = re.subn(r'(?m)^root = ".*?"', f'root = "{study}"', text, count=1)
  if not (n_name and n_root):
    raise SystemExit(f"{src}: needs a top-level name = \"...\" and a [paths] root = \"...\" line")
  path = os.path.join(study, f"{name}.toml")
  with open(path, "w") as f:
    f.write(f"# {note} from datasets/{template}.toml (name and root set to this study)\n" + text)
  return path


def read_names(path):
  """The names of a list file: one per line, or the first column of a CSV (a header row "take" or "trial" is
  skipped); # starts a comment line."""
  with open(path) as f:
    names = [x.split(",")[0].strip() for x in f if x.strip() and not x.startswith("#")]
  return names[1:] if names and names[0] in ("take", "trial") else names


def write_anthropometrics(study, rows):
  """<study>/anthropometrics.csv: rows = {subject: (height cm text, mass kg text)}."""
  with open(os.path.join(study, "anthropometrics.csv"), "w") as f:
    f.write("Subject,Height,Weight\n" + "\n".join(f"{s},{h},{m}" for s, (h, m) in sorted(rows.items())) + "\n")


def copy_calibrations(study, subjects, source):
  """Copy each subject's <subject>_offsets.npz from source (a study folder, or a folder of study
  folders: the first study in name order that has the subject) into <study>/ik/. Returns the
  subjects that had none."""
  found = {}
  for f in sorted(glob.glob(os.path.join(source, "ik", "*_offsets.npz")) +
                  glob.glob(os.path.join(source, "*", "ik", "*_offsets.npz"))):
    found.setdefault(os.path.basename(f)[:-len("_offsets.npz")], f)
  missing = []
  os.makedirs(os.path.join(study, "ik"), exist_ok=True)
  for s in sorted(subjects):
    if s not in found:
      missing.append(s)
      continue
    dst = os.path.join(study, "ik", f"{s}_offsets.npz")
    if not os.path.exists(dst):
      shutil.copyfile(found[s], dst)
  return missing
