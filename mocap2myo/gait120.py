"""Gait120 into study folders: each trial's gait cycles joined into one TRC per trial.

  mocap2myo import gait120 GAIT120_DIR OUT [--tasks TASK ...]

Gait120 (Boo et al. 2025, Scientific Data 12:1023, doi:10.1038/s41597-025-05391-0; figshare
27677016, CC BY 4.0): 120 men walking on level ground, a five-step stair and a 10.1 deg slope,
up and down, and sit-to-stand / stand-to-sit, barefoot; Vicon Plug-in-Gait full body (39 markers),
100 Hz. GAIT120_DIR holds the release: its zips (Gait120_001_to_010.zip, ...; read in place) or their extracted folders
(S001/MotionCapture/...), and Anthropometric_Data_Participants.xlsx.

The release stores each trial as one TRC per gait cycle (MotionCapture/<task>/TRC/Trial0k/
Step01.trc, Step02.trc, ...), cut from one recording (OrigDataStartFrame and Frame# are the
recording's frame numbers). Consecutive cycles whose frame numbers continue are joined (the
heel-strike frame two cycles share is kept once, after checking the two rows are the same); a
break starts a new piece (_p2, ...). Lab frame, units and rate are unchanged (Y up, mm,
100 Hz); the files keep the release's text (header and rows). Written per study:
  raw/<S>/<S>_<task>_T<k>[_p<j>].trc    the joined trials of every task of the release (LevelWalking,
                                         StairAscent, ..., SitToStand; --tasks: these only)
  raw/static/<S>_static.trc             MotionCapture/Static/TRC/Trial01.trc (S015 has none)
  anthropometrics.csv                   height (cm) and mass (kg) from the xlsx
  trials.csv                            per trial: subject, task, cycles, frames, first and last
                                         recording frame, pieces
  <study>.toml                          datasets/gait120.toml with name and root set
Studies of ten subjects in number order: S001-S010 -> g001, S011-S020 -> g002, ...
From there: mocap2myo run --dataset OUT/<study>/<study>.toml --gpu --to repair.
"""

from __future__ import annotations

import csv
import glob
import os
import re
import zipfile
import xml.etree.ElementTree as ET

from mocap2myo import study as st

STUDY_SIZE = 10  # subjects per study (the GPU IK solves a study in one batch)
ANTHRO_XLSX = "Anthropometric_Data_Participants.xlsx"
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class Release:
  """The release's files, from the zips or the extracted folders (paths "S001/MotionCapture/...")."""

  def __init__(self, root):
    self.root = root
    self.zips = {}
    for z in sorted(glob.glob(os.path.join(root, "Gait120_*.zip"))):
      zf = zipfile.ZipFile(z)
      for n in zf.namelist():
        if "/MotionCapture/" in n and n.endswith((".trc", ".TRC")):
          self.zips[n] = zf
    self.subjects = sorted({p.split("/")[0] for p in self.zips} |
                           {os.path.basename(d) for d in glob.glob(os.path.join(root, "S[0-9][0-9][0-9]"))})
    if not self.subjects:
      raise SystemExit(f"{root}: no Gait120_*.zip and no S###/ folders")

  def files(self, pattern):
    """Release paths matching a glob pattern ("S001/MotionCapture/Static/TRC/[Tt]rial01.trc")."""
    on_disk = [os.path.relpath(p, self.root).replace(os.sep, "/")
               for p in glob.glob(os.path.join(self.root, pattern))]
    rx = re.compile(_glob_regex(pattern))
    return sorted(set(on_disk) | {n for n in self.zips if rx.fullmatch(n)})

  def read(self, path):
    """The file's bytes (the extracted file if there is one, else the zip member)."""
    f = os.path.join(self.root, path)
    if os.path.exists(f):
      with open(f, "rb") as fh:
        return fh.read()
    return self.zips[path].read(path)


def _glob_regex(pattern):
  out = ""
  for part in re.split(r"(\*|\?|\[[^\]]*\])", pattern):
    out += "[^/]*" if part == "*" else "[^/]" if part == "?" else part if part.startswith("[") else re.escape(part)
  return out


def _trc_lines(data):
  lines = data.decode().splitlines()
  return lines[:5], [line for line in lines[5:] if line.strip()]


def _write_trc(path, head, rows, name):
  """The joined trial: the first cycle's header with the file name, the frame counts and the
  first recording frame of the joined rows."""
  h = list(head)
  h[0] = h[0].split("\t")[0] + "\t4\t(X/Y/Z)\t" + name
  v = h[2].split("\t")
  v[2] = str(len(rows))  # NumFrames
  v[7] = str(len(rows))  # OrigNumFrames
  v[6] = rows[0].split("\t")[0]  # OrigDataStartFrame
  h[2] = "\t".join(v)
  with open(path, "w") as f:
    f.write("\n".join(h + rows) + "\n")


def join_trial(cycles):
  """[(release path of a cycle, its bytes)] -> (header, [pieces: rows]) of one trial."""
  pieces, cur, head0 = [], [], None
  for path, data in cycles:
    head, rows = _trc_lines(data)
    if head0 is None:
      head0 = head
    if head[3] != head0[3]:
      raise SystemExit(f"{path}: marker labels differ from the trial's first cycle")
    if cur:
      f0, f1 = int(rows[0].split("\t")[0]), int(cur[-1].split("\t")[0])
      if f0 == f1:  # consecutive cycles share the heel-strike frame: kept once
        if rows[0] != cur[-1]:
          raise SystemExit(f"{path}: the frame it shares with the previous cycle differs")
        rows = rows[1:]
      elif f0 != f1 + 1:
        pieces.append(cur)
        cur = []
    cur += rows
  if cur:
    pieces.append(cur)
  return head0, pieces


def xlsx_rows(data):
  """The first sheet of an .xlsx file (bytes) as rows {column letter: text}, the cell text as
  stored (no third-party package)."""
  import io
  z = zipfile.ZipFile(io.BytesIO(data))
  shared = []
  if "xl/sharedStrings.xml" in z.namelist():
    for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
      shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
  out = []
  for r in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(f"{{{_NS['m']}}}row"):
    row = {}
    for c in r.findall("m:c", _NS):
      col = re.match(r"[A-Z]+", c.get("r")).group()
      v = c.find("m:v", _NS)
      if v is None:
        inline = c.find("m:is", _NS)
        row[col] = "".join(t.text or "" for t in inline.iter(f"{{{_NS['m']}}}t")) if inline is not None else ""
      else:
        row[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
    out.append(row)
  return out


def anthropometrics(root):
  """{subject: (height cm text, mass kg text)} from Anthropometric_Data_Participants.xlsx
  (columns Subject, Height(mm), Bodymass(Kg))."""
  path = next(iter(glob.glob(os.path.join(root, ANTHRO_XLSX)) + glob.glob(os.path.join(root, "*", ANTHRO_XLSX))), None)
  if path is None:
    raise SystemExit(f"{root}: {ANTHRO_XLSX} is not there (it is a separate file of the release)")
  with open(path, "rb") as f:
    rows = xlsx_rows(f.read())
  head = rows[0]
  col = {v: k for k, v in head.items()}
  try:
    s, h, m = col["Subject"], col["Height(mm)"], col["Bodymass(Kg)"]
  except KeyError as e:
    raise SystemExit(f"{path}: no column {e} (columns {list(col)})") from None
  return {r[s]: (f"{float(r[h]) / 10:.1f}", f"{float(r[m]):g}") for r in rows[1:] if r.get(s)}


def study_of(subject):
  return f"g{(int(subject[1:]) - 1) // STUDY_SIZE + 1:03d}"


def run(root, out, tasks=None):
  root, out = os.path.abspath(os.path.expanduser(root)), os.path.abspath(os.path.expanduser(out))
  rel = Release(root)
  anth = anthropometrics(root)
  have = sorted({p.split("/")[2] for p in rel.files("S*/MotionCapture/*/TRC/Trial*/Step*.trc")})
  unknown = sorted(set(tasks or ()) - set(have))
  if unknown:
    raise SystemExit(f"--tasks {unknown}: not in the release (its tasks: {have})")
  tasks = tasks or have
  by_study = {}
  for s in rel.subjects:
    by_study.setdefault(study_of(s), []).append(s)
  for name, subs in sorted(by_study.items()):
    study = os.path.join(out, name)
    os.makedirs(os.path.join(study, "raw", "static"), exist_ok=True)
    man = []
    for s in subs:
      static = rel.files(f"{s}/MotionCapture/Static/TRC/[Tt]rial01.trc")  # S020-S029, S048: trial01.trc
      if static:
        with open(os.path.join(study, "raw", "static", f"{s}_static.trc"), "wb") as f:
          f.write(rel.read(static[0]))
      else:
        print(f"  ! {s}: no static trial in the release (calibrated on quiet standing in its trials)", flush=True)
      os.makedirs(os.path.join(study, "raw", s), exist_ok=True)
      for task in tasks:
        trials = sorted({p.rsplit("/", 1)[0] for p in rel.files(f"{s}/MotionCapture/{task}/TRC/Trial*/Step*.trc")})
        for tdir in trials:
          k = int(tdir.rsplit("/", 1)[1][5:])
          steps = rel.files(f"{tdir}/Step*.trc")
          head, pieces = join_trial([(p, rel.read(p)) for p in steps])
          for j, rows in enumerate(pieces):
            trial = f"{s}_{task}_T{k:02d}" + (f"_p{j + 1}" if len(pieces) > 1 else "")
            _write_trc(os.path.join(study, "raw", s, f"{trial}.trc"), head, rows, trial)
            man.append(dict(trial=trial, subject=s, task=task, trial_no=k, cycles=len(steps), frames=len(rows),
                            first=rows[0].split("\t")[0], last=rows[-1].split("\t")[0], pieces=len(pieces)))
    missing = [s for s in subs if s not in anth]
    if missing:
      raise SystemExit(f"{missing}: no row in {ANTHRO_XLSX}")
    st.write_anthropometrics(study, {s: anth[s] for s in subs})
    with open(os.path.join(study, "trials.csv"), "w", newline="") as f:
      w = csv.DictWriter(f, fieldnames=list(man[0]) if man else ["trial"])
      w.writeheader()
      w.writerows(man)
    st.write_profile(study, "gait120", "Written by mocap2myo import gait120")
    print(f"{study}: {len(subs)} subjects, {len(man)} trials ({sum(1 for r in man if r['pieces'] > 1)} from trials "
          f"with a frame break), {sum(r['frames'] for r in man) / 100 / 60:.1f} min at 100 Hz", flush=True)


def add_arguments(ap):
  ap.add_argument("gait120", help="the release: Gait120_*.zip or the extracted S###/ folders, and "
                                  f"{ANTHRO_XLSX}")
  ap.add_argument("out", help="folder of the study folders (created)")
  ap.add_argument("--tasks", nargs="+", help="only these tasks (StairAscent ...; default every task of the release)")


def run_args(a):
  """run() with the command line's arguments."""
  run(a.gait120, a.out, a.tasks)
