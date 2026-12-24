"""Van Criekinge et al. 2023 (138 able-bodied adults, 50 stroke survivors) into two study folders.

  mocap2myo import vancriekinge2023 SRC OUT [--copy]

The release (figshare doi:10.6084/m9.figshare.c.6503791.v1, CC0; the article: Scientific Data 10:852,
doi:10.1038/s41597-023-02767-y, CC BY 4.0): barefoot walking at the preferred speed over a 12 m walkway,
Vicon Nexus, Plug-in-Gait full body, 100 Hz, four AMTI force plates (1 kHz), 14 EMG channels; per subject
one static trial and three or more walking trials. SRC holds the two C3D archives extracted (any depth):
138_HealthyPiG/.../SUBJ<n>/ (SUBJ<n> (0).c3d the static, SUBJ<n> (<k>).c3d walking) and 50_StrokePiG/TVC<n>/
(TVC-<n> Cal <k>.c3d the static; the walking trials BWA<k>.c3d, spelled BWA_6, BWA 02, bwa1, BWA (1), ...).

Written: OUT/healthy/ (the able-bodied adults) and OUT/stroke/, each
  raw/<S>/<S>_<k>.c3d        the walking trials (symbolic links to the release's files; --copy: copies):
                             SUBJ01/SUBJ01_1.c3d from "SUBJ1 (1).c3d", TVC04/TVC04_BWA6.c3d from BWA_6.c3d
  raw/static/<S>_static.c3d  the subject's static trial, if it has one (see below)
  anthropometrics.csv        Subject, Height (cm), Weight (kg), Sex (M / F), LegLength (mm: ASIS to medial
                             malleolus, tape; pipeline/validate/pig_accuracy.py compares the model's with it)
  subjects.csv               per subject: the values used and where each came from, the subject's code in
                             the C3D files, the static trial taken, and every inconsistency found (notes)
  trials.csv                 per trial: subject, the release's file, frames
  scale_jc_from_trials.txt   the subjects whose static Nexus processed with a session template's measurements
                             (their scaling takes Plug-in-Gait's joint centres from the walking trials)
  <study>.toml               datasets/vancriekinge2023_<healthy|stroke>.toml with name and root set
From there: mocap2myo run --dataset OUT/healthy/healthy.toml (and the same for stroke).

The release's metadata are not consistent, so the importer checks them:
  identity  each C3D names its Nexus subject (SUBJECTS:NAMES, or the prefix of its labels "<code>:LASI"):
            a birth date and a sex letter (19290829m; m man, v vrouw = woman), in the 2019 recordings after
            the recording date (20191109_19360518v). A folder's subject is the one its walking trials name.
  static    a static trial that names another subject is not the folder's (seven able-bodied folders:
            SUBJ11, 45, 58, 66, 67, 69, 120; their marker distances differ from the walking trials' by
            2-12 cm too); a static of another folder that names this folder's subject is taken instead
            (SUBJ67 gets SUBJ66 (0).c3d). A subject without one is calibrated from its walking trials.
            pipeline/solve_ik.py also checks each static's marker geometry against the trials
            (M2M_STATIC_CHECK): the stroke statics were taken with a knee alignment device, and their
            knee markers are where Nexus put a virtual one, not where the walking trials' knee marker is.
  values    height, mass, sex, age, leg length: Supplementary Tables 1 and 2 of the article
            (datasets/vancriekinge2023_subjects.csv). The able-bodied table's IDs do not follow the
            folder numbers (folder SUBJ15 = table row SUBJ16, ..., SUBJ117 = SUBJ131, SUBJ124 = SUBJ80):
            each folder is matched to its row by the values Nexus stored with its walking trials
            (PROCESSING:Height, Bodymass, LLegLength), else with its own static, which equal the row's;
            values that several subjects' files share (a session template, e.g. 1740 mm / 58.9 kg /
            880 mm in four statics) identify no one. A folder with no values (SUBJ100 and 18 of the 2019
            recordings) is matched by the sex and age of its subject code among the rows no other folder
            took, the leg length closest to its markers' (ASIS - lateral malleolus); subjects.csv says how
            each was matched. Stroke survivors: by their ID (the C3D values agree). A height that neither the
            leg length nor the head markers support is replaced by the head markers' estimate (SUBJ75: 1915 mm
            in the table and its files, 1626 mm by its head markers and its 830 mm leg).
  copies    SUBJ101/SUBJ101.c3d is a byte copy of SUBJ101 (0).c3d: left out.
"""

from __future__ import annotations

import collections
import csv
import datetime
import filecmp
import glob
import os
import re
import warnings

from mocap2myo import study as st

SUBJECTS_CSV = st.REPO / "datasets" / "vancriekinge2023_subjects.csv"
STUDIES = {"healthy": ("SUBJ", "able-bodied", "vancriekinge2023_healthy"),
           "stroke": ("TVC", "stroke", "vancriekinge2023_stroke")}
CODE = re.compile(r"(?:(?P<rec>\d{8})_)?(?P<birth>\d{8})_*(?P<sex>[mMvV])?(?:_.*)?")
PIG_BODY = ("LASI", "RASI", "LKNE", "RKNE", "LANK", "RANK", "LHEE", "RHEE")
# matching a folder to a table row by the values Nexus stored (the table rounds the mass to 1 kg)
TOL_H_MM, TOL_M_KG, TOL_LL_MM = 5.0, 0.55, 5.0


def subject_code(code):
  """A Nexus subject code -> dict(birth, recorded (date or None), sex "M" / "F" / None); None if it is no
  such code (TVC-21, New Subject)."""
  m = CODE.fullmatch(code or "")
  if m is None:
    return None
  try:
    birth = datetime.datetime.strptime(m["birth"], "%Y%m%d").date()
    rec = datetime.datetime.strptime(m["rec"], "%Y%m%d").date() if m["rec"] else None
  except ValueError:
    return None
  sex = {"m": "M", "v": "F"}.get((m["sex"] or "").lower())
  return dict(birth=birth, recorded=rec, sex=sex)


def age_at(birth, day):
  return day.year - birth.year - ((day.month, day.day) < (birth.month, birth.day))


def file_kind(folder, name):
  """("static" | "trial", tag) of a release file name in its subject folder, or None for a file that is
  neither (SUBJ101.c3d). The tag is the trial's part of its new name: 1 of SUBJ1 (1).c3d, BWA6 of BWA_6.c3d."""
  stem = os.path.splitext(name)[0]
  if folder.startswith("SUBJ"):
    m = re.fullmatch(r"SUBJ\d+ \((\d+)\)", stem)
    if m is None:
      return None
    return ("static", "static") if m[1] == "0" else ("trial", m[1])
  if re.search(r"\bcal\b", stem, re.I) or re.fullmatch(r"BWA \(0\)", stem, re.I):
    return "static", "static"
  tag = re.sub(r"[^A-Za-z0-9]", "", stem).upper()
  return ("trial", tag) if tag.startswith("BWA") else None


def scan(path):
  """What the importer needs of one C3D: the subject code it names, the values Nexus stored, frames,
  and the 95th percentile ASIS - ankle marker distance (a leg length, m)."""
  import ezc3d
  import numpy as np
  c = ezc3d.c3d(path)
  P = c["parameters"]
  raw = [str(x) for x in P["POINT"]["LABELS"]["value"]] + [str(x) for x in P["POINT"].get("LABELS2", {}).get("value", [])]
  prefixes = collections.Counter(x.rsplit(":", 1)[0] for x in raw if ":" in x and x.rsplit(":", 1)[1] in PIG_BODY)
  names = [str(x) for x in P.get("SUBJECTS", {}).get("NAMES", {}).get("value", [])]
  code = prefixes.most_common(1)[0][0] if prefixes else (names[0] if len(names) == 1 else None)
  proc = {}
  for k, v in P.get("PROCESSING", {}).items():
    if isinstance(v, dict) and "value" in v:
      val = np.ravel(v["value"])
      if len(val) and np.issubdtype(np.asarray(val).dtype, np.number):
        proc[k] = float(val[0])
  labels = [x.rsplit(":", 1)[-1].strip() for x in raw]
  X = np.asarray(c["data"]["points"][:3], float).transpose(2, 1, 0)
  res = np.asarray(c["data"]["meta_points"]["residuals"], float)[0].T
  X[res < 0] = np.nan
  X[(X == 0).all(-1)] = np.nan
  head = [labels.index(x) for x in ("LFHD", "RFHD", "LBHD", "RBHD") if x in labels]
  with np.errstate(all="ignore"), warnings.catch_warnings():  # frames without a head marker: NaN
    warnings.simplefilter("ignore", RuntimeWarning)
    hz = np.nanmean(X[:, head, 2], 1) if head else np.full(len(X), np.nan)
  legs = []
  for s in "LR":
    if f"{s}ASI" in labels and f"{s}ANK" in labels:
      d = np.linalg.norm(X[:, labels.index(f"{s}ASI")] - X[:, labels.index(f"{s}ANK")], axis=1)
      if np.isfinite(d).any():
        legs.append(float(np.nanpercentile(d, 95)) / 1000.0)
  return dict(path=path, code=code, names=names, proc=proc, frames=int(X.shape[0]),
              n_body=sum(x in labels for x in PIG_BODY), leg_m=float(np.mean(legs)) if legs else None,
              head_m=float(np.nanmedian(hz)) / 1000.0 if np.isfinite(hz).any() else None)


def read_table(path=SUBJECTS_CSV):
  """{subject: row} of datasets/vancriekinge2023_subjects.csv (# lines are comments)."""
  with open(path) as f:
    return {r["subject"]: r for r in csv.DictReader(x for x in f if not x.startswith("#"))}


def nexus_values(info):
  """(height mm, mass kg, leg length mm) Nexus stored in a file, or None. A height below 300 is taken as
  centimetres entered as millimetres (SUBJ47: 164, SUBJ102: 173)."""
  p = info["proc"]
  h, m = p.get("Height") or 0.0, p.get("Bodymass") or 0.0
  if not (h > 0 and m > 0):
    return None
  if h < 300:
    h *= 10
  return round(h), round(m, 1), round(p.get("LLegLength") or 0.0)


def match_values(vals, rows, sex=None):
  """The table row whose height, mass and leg length equal these Nexus values (within the table's
  rounding), the closest if several; None if none."""
  h, m, ll = vals
  best = None
  for sid, r in rows.items():
    dh, dm, dl = abs(float(r["height_mm"]) - h), abs(float(r["mass_kg"]) - m), abs(float(r["leg_length_mm"]) - ll)
    if dh <= TOL_H_MM and dm <= TOL_M_KG and (not ll or dl <= TOL_LL_MM):
      cost = dh / TOL_H_MM + dm / TOL_M_KG + (dl / TOL_LL_MM if ll else 0) + (0 if sex in (None, r["sex"]) else 10)
      if best is None or cost < best[0]:
        best = (cost, sid)
  return None if best is None else best[1]


def resolve(folders, infos, table, group):
  """Per folder: its subject code, static trial, table row and how each was decided.
  folders = {folder: {"static": [paths], "trial": [(tag, path)]}}; infos = {path: scan()}."""
  rows = {k: r for k, r in table.items() if r["group"] == group}
  out = {}
  # a set of Nexus values that files of several subject codes carry is a template: it identifies no one
  owners = collections.defaultdict(set)
  for info in infos.values():
    v = nexus_values(info)
    if v and info["code"]:
      owners[v].add(info["code"])
  statics = {p: f for f, d in folders.items() for p in d["static"]}
  for f, d in sorted(folders.items()):
    walk = collections.Counter(infos[p]["code"] for _, p in d["trial"] if infos[p]["code"])
    code = walk.most_common(1)[0][0] if walk else None
    notes = []
    if len(walk) > 1:
      notes.append(f"walking trials name several subjects {dict(walk)}")
    # the static trial
    static, how = None, ""
    own = [p for p in d["static"] if infos[p]["n_body"] >= 6]
    if d["static"] and not own:
      notes.append(f"static {os.path.basename(d['static'][0])} has {infos[d['static'][0]]['n_body']} of "
                   f"{len(PIG_BODY)} pelvis / leg markers labelled: not used")
    for p in own:
      sc = infos[p]["code"]
      if code is None or sc is None or sc == code:
        static, how = p, "its own"
        break
      notes.append(f"its static {os.path.basename(p)} names another subject ({sc}, the walking trials {code})")
    if static is None and code is not None:
      other = [p for p, g in statics.items() if g != f and infos[p]["code"] == code and infos[p]["n_body"] >= 6]
      if other:
        static, how = other[0], f"from folder {statics[other[0]]} (it names this subject, {code})"
        notes.append(f"static taken from folder {statics[other[0]]}: {os.path.basename(other[0])} names {code}")
    # the Nexus values: walking trials first, then the static (if it is this subject's)
    cand = collections.Counter()
    for _, p in d["trial"]:
      v = nexus_values(infos[p])
      if v:
        cand[("walking trials", v)] += 1
    if static is not None:
      v = nexus_values(infos[static])
      if v:
        cand[("static", v)] += 1
    usable = [(src, v) for (src, v), _ in cand.most_common() if len(owners[v]) <= 1]
    for (src, v), _ in cand.most_common():
      if len(owners[v]) > 1:
        notes.append(f"Nexus values {v[0]} mm / {v[1]} kg / {v[2]} mm in the {src} are those of "
                     f"{len(owners[v])} subject codes (a session template): not used")
    if len({v for _, v in usable}) > 1:
      notes.append(f"Nexus values differ between files: {sorted({v for _, v in usable})}")
    leg = sorted(infos[p]["leg_m"] for _, p in d["trial"] if infos[p]["leg_m"])
    head = sorted(infos[p]["head_m"] for _, p in d["trial"] if infos[p].get("head_m"))
    # Nexus processed the static with a session template's measurements: its Plug-in-Gait joint centres are not
    # this subject's (SUBJ04's thigh 75 mm longer than in its walking trials)
    sv = nexus_values(infos[static]) if static is not None else None
    template = sv is not None and len(owners[sv]) > 1
    if template:
      notes.append("its static was processed with a session template's measurements: the scaling takes "
                   "Plug-in-Gait's joint centres from its walking trials (scale_jc_from_trials.txt)")
    out[f] = dict(folder=f, code=code, static=static, static_how=how, nexus=usable, notes=notes, row=None, row_how="",
                  leg_mm=round(leg[len(leg) // 2] * 1000) if leg else None,
                  head_mm=round(head[len(head) // 2] * 1000) if head else None, static_template=template)
  # stroke survivors: the table's ID is the folder's
  if group == "stroke":
    for f, o in out.items():
      if f in rows:
        o["row"], o["row_how"] = f, "by ID"
        r = rows[f]
        for src, v in o["nexus"]:
          if match_values(v, {f: r}) is None:
            o["notes"].append(f"Nexus values in the {src} ({v[0]} mm, {v[1]} kg, LL {v[2]} mm) differ from the "
                              f"table's ({r['height_mm']} mm, {r['mass_kg']} kg, LL {r['leg_length_mm']} mm)")
    return out
  # able-bodied: by the Nexus values
  claimed = {}
  for f, o in out.items():
    info = subject_code(o["code"]) or {}
    for src, v in o["nexus"]:
      sid = match_values(v, rows, info.get("sex"))
      if sid is not None and sid not in claimed:
        o["row"], o["row_how"] = sid, f"by the Nexus values of its {src} ({v[0]} mm, {v[1]} kg, LL {v[2]} mm)"
        claimed[sid] = f
        break
      if sid is not None:
        o["notes"].append(f"its Nexus values match row {sid}, already taken by folder {claimed[sid]}")
  # the rest: sex and age of the subject code, among the rows left; the leg length decides
  years = []  # recording year of the codes without one: from the folders matched by values (2015)
  for o in out.values():
    info = subject_code(o["code"])
    if o["row"] and info and info["recorded"] is None:
      years.append(info["birth"].year + int(rows[o["row"]]["age_y"]))
  year = sorted(years)[len(years) // 2] if years else None
  for o in out.values():
    info = subject_code(o["code"])
    if o["row"] and info:
      age = int(rows[o["row"]]["age_y"])
      fits = (abs(age_at(info["birth"], info["recorded"]) - age) <= 1 if info["recorded"] else
              year is None or abs(info["birth"].year + age - year) <= 1)
      if not fits:
        o["notes"].append(f"its subject code's birth date ({info['birth']}) does not fit the row's age ({age} y)")
  cands = []
  for f, o in out.items():
    if o["row"]:
      continue
    info = subject_code(o["code"])
    if info is None:
      o["notes"].append(f"no subject code ({o['code']}) to identify it by")
      continue
    leg = o["leg_mm"]
    if info["recorded"] is not None:
      ages = {age_at(info["birth"], info["recorded"])}
    elif year is not None:  # recorded in `year`, before or after the birthday
      ages = {year - info["birth"].year - 1, year - info["birth"].year}
    else:
      o["notes"].append(f"its subject code {o['code']} has no recording date to tell its age by")
      continue
    for sid, r in rows.items():
      if sid in claimed or (info["sex"] and r["sex"] != info["sex"]):
        continue
      da = min(abs(int(r["age_y"]) - a) for a in ages)
      if da <= 1:
        dl = abs(float(r["leg_length_mm"]) - leg) if leg else 0.0
        cands.append((da * 50 + dl, f, sid, dl, leg))
  # the assignment of least total cost (each row to one folder at most)
  import numpy as np
  from scipy.optimize import linear_sum_assignment
  fs, ss = sorted({c[1] for c in cands}), sorted({c[2] for c in cands})
  C = np.full((len(fs), len(ss)), 1e6)
  for cost, f, sid, dl, leg in cands:
    C[fs.index(f), ss.index(sid)] = cost
  pick = {}
  if len(fs):
    for i, j in zip(*linear_sum_assignment(C)):
      if C[i, j] < 1e6:
        pick[fs[i]] = ss[j]
  legs = {c[1]: c[4] for c in cands}
  for f, sid in sorted(pick.items()):
    o, leg = out[f], legs[f]
    info = subject_code(o["code"])
    o["row"], claimed[sid] = sid, f
    o["row_how"] = (f"by sex and age of its code {o['code']} among the rows left; leg length {leg:.0f} mm "
                    f"(markers) vs {rows[sid]['leg_length_mm']} mm" if leg else f"by sex and age of its code {o['code']}")
    same = [g for g, p in out.items() if g != f and p["code"] and subject_code(p["code"])
            and subject_code(p["code"])["birth"] == info["birth"] and subject_code(p["code"])["sex"] == info["sex"]]
    if same:
      o["notes"].append(f"folder(s) {same} name a subject of the same birth date and sex: the row is the one "
                        "closest in leg length")
  for o in out.values():  # the markers' leg length (ASIS - lateral malleolus) vs the row's (tape: ASIS - medial)
    if o["row"] and o["leg_mm"] and abs(o["leg_mm"] - float(rows[o["row"]]["leg_length_mm"])) > 60:
      what = "uncertain match: its" if o["row_how"].startswith("by sex") else "its"
      o["notes"].append(f"{what} markers' leg length ({o['leg_mm']} mm) is far from the row's "
                        f"({rows[o['row']]['leg_length_mm']} mm; markers and tape differ by 28 mm SD)")
  return out


def _link(src, dst, copy):
  if os.path.lexists(dst):
    os.remove(dst)
  if copy:
    import shutil
    shutil.copyfile(src, dst)
  else:
    os.symlink(os.path.abspath(src), dst)


def find_folders(src, prefix):
  """{folder name: {"static": [paths], "trial": [(tag, path)]}} of the subject folders under src, and the
  files left out (neither static nor trial, or a copy of another file of the folder)."""
  out, skipped = {}, []
  for d in sorted(glob.glob(os.path.join(src, "**", f"{prefix}[0-9]*"), recursive=True)):
    if not os.path.isdir(d):
      continue
    f = os.path.basename(d)
    if not re.fullmatch(rf"{prefix}\d+", f):
      continue
    if f in out:
      raise SystemExit(f"{src}: two folders {f}")
    e = out[f] = {"static": [], "trial": []}
    files = sorted(glob.glob(os.path.join(d, "*.c3d")))
    for p in files:
      k = file_kind(f, os.path.basename(p))
      if k is None:
        twin = [q for q in files if q != p and file_kind(f, os.path.basename(q)) and filecmp.cmp(p, q, shallow=False)]
        skipped.append((p, f"a copy of {os.path.basename(twin[0])}" if twin else "neither a static nor a walking trial"))
      elif k[0] == "static":
        e["static"].append(p)
      else:
        if k[1] in {t for t, _ in e["trial"]}:
          raise SystemExit(f"{d}: two walking trials give the name {f}_{k[1]}")
        e["trial"].append((k[1], p))
  return out, skipped


def height_check(res, rows):
  """(offset, spread, ratio median, ratio spread): stature - the head markers' height in the walking trials
  over the matched folders, and leg length / stature over the table's rows (medians and robust SDs), for
  plausible_height."""
  import numpy as np
  d = np.array([float(rows[o["row"]]["height_mm"]) - o["head_mm"] for o in res.values() if o["row"] and o["head_mm"]])
  q = np.array([float(r["leg_length_mm"]) / float(r["height_mm"]) for r in rows.values()])
  mad = lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x))))  # noqa: E731
  return float(np.median(d)), mad(d), float(np.median(q)), mad(q)


def plausible_height(h_mm, ll_mm, head_mm, chk):
  """None if the height fits, else the head markers' estimate (mm): the height is far from what both the head
  markers (> 6 robust SD) and the leg length (its ratio > 4 robust SD off) say (SUBJ75: 1915 mm in the table and
  its files, a leg length of 830 mm and head markers at 1513 mm: 1626 mm)."""
  off, sd, qm, qsd = chk
  if not (head_mm and ll_mm and sd > 0 and qsd > 0):
    return None
  est = head_mm + off
  if abs(h_mm - est) > 6 * sd and abs(ll_mm / h_mm - qm) > 4 * qsd:
    return round(est)
  return None


def write_study(study, kind, folders, res, infos, table, copy, src):
  prefix, group, template = STUDIES[kind]
  rows = {k: r for k, r in table.items() if r["group"] == group}
  os.makedirs(os.path.join(study, "raw", "static"), exist_ok=True)
  anth, subj_rows, trial_rows = [], [], []
  # the head markers tell the stature of people walking upright (not of the stroke survivors' stooped gait)
  hchk = height_check(res, rows) if group == "able-bodied" else None
  for f in sorted(folders, key=lambda x: int(x[len(prefix):])):
    o, d = res[f], folders[f]
    os.makedirs(os.path.join(study, "raw", f), exist_ok=True)
    for tag, p in d["trial"]:
      name = f"{f}_{tag}"
      _link(p, os.path.join(study, "raw", f, f"{name}.c3d"), copy)
      trial_rows.append(dict(trial=name, subject=f, frames=infos[p]["frames"], code=infos[p]["code"] or "",
                             source=os.path.relpath(p, src)))
    if o["static"]:
      _link(o["static"], os.path.join(study, "raw", "static", f"{f}_static.c3d"), copy)
    r = rows.get(o["row"]) if o["row"] else None
    info = subject_code(o["code"]) or {}
    if r is None:
      o["notes"].append("no table row: height and mass from its Nexus values" if o["nexus"] else
                        "no table row and no Nexus values: left out of anthropometrics.csv (fill it in)")
      h_mm, m_kg, sex = (o["nexus"][0][1][0], o["nexus"][0][1][1], info.get("sex") or "") if o["nexus"] else (None, None, "")
    else:
      h_mm, m_kg, sex = float(r["height_mm"]), float(r["mass_kg"]), r["sex"]
      if info.get("sex") and info["sex"] != sex:
        o["notes"].append(f"the code's sex ({info['sex']}) is not the table row's ({sex})")
      est = plausible_height(h_mm, float(r["leg_length_mm"]), o["head_mm"], hchk) if hchk else None
      if est is not None:
        o["notes"].append(f"the table's height {h_mm:.0f} mm does not fit its leg length ({r['leg_length_mm']} mm) "
                          f"nor the head markers ({o['head_mm']} mm in walking): {est} mm (head markers + "
                          f"{hchk[0]:.0f} mm) used instead")
        h_mm = float(est)
    if h_mm:
      ll = r["leg_length_mm"] if r else (o["nexus"][0][1][2] or "" if o["nexus"] else "")
      anth.append((f, f"{h_mm / 10:.1f}", f"{m_kg:g}", sex, ll))
    nx = o["nexus"][0][1] if o["nexus"] else ("", "", "")
    subj_rows.append(dict(
      subject=f, group=group, table_row=o["row"] or "", matched=o["row_how"],
      height_cm=f"{h_mm / 10:.1f}" if h_mm else "", mass_kg=f"{m_kg:g}" if m_kg else "", sex=sex,
      age_y=r["age_y"] if r else "", leg_length_mm=r["leg_length_mm"] if r else "",
      code=o["code"] or "", code_sex=info.get("sex") or "", code_birth=str(info.get("birth") or ""),
      code_recorded=str(info.get("recorded") or ""),
      static=os.path.basename(o["static"]) if o["static"] else "", static_from=o["static_how"],
      nexus_height_mm=nx[0], nexus_mass_kg=nx[1], nexus_leg_length_mm=nx[2],
      marker_leg_length_mm=o["leg_mm"] or "", head_marker_height_mm=o["head_mm"] or "",
      static_processed_with_template=int(o["static_template"]),
      walking_trials=len(d["trial"]), notes="; ".join(o["notes"])))
  with open(os.path.join(study, "anthropometrics.csv"), "w") as fh:
    fh.write("Subject,Height,Weight,Sex,LegLength\n" + "".join(f"{s},{h},{m},{x},{ll}\n" for s, h, m, x, ll in anth))
  with open(os.path.join(study, "scale_jc_from_trials.txt"), "w") as fh:
    fh.write("# subjects whose static trial Nexus processed with a session template's measurements: their scaling takes\n"
             "# Plug-in-Gait's joint centres from the walking trials (M2M_SCALE_JC_TRIALS_FOR); mocap2myo import vancriekinge2023\n"
             + "".join(f"{f}\n" for f in sorted(res) if res[f]["static_template"]))
  for name, rws in (("subjects.csv", subj_rows), ("trials.csv", trial_rows)):
    with open(os.path.join(study, name), "w", newline="") as fh:
      w = csv.DictWriter(fh, fieldnames=list(rws[0]))
      w.writeheader()
      w.writerows(rws)
  st.write_profile(study, template, "Written by mocap2myo import vancriekinge2023")
  n_static = sum(1 for o in res.values() if o["static"])
  n_notes = sum(1 for r in subj_rows if r["notes"])
  print(f"{study}: {len(folders)} subjects, {len(trial_rows)} walking trials, {n_static} static trials; "
        f"{len(anth)} with height and mass; {n_notes} with notes (subjects.csv)", flush=True)
  return subj_rows


def run(src, out, copy=False, studies=("healthy", "stroke"), workers=8):
  from multiprocessing import Pool
  src, out = os.path.abspath(os.path.expanduser(src)), os.path.abspath(os.path.expanduser(out))
  table = read_table()
  for kind in studies:
    prefix, group, _ = STUDIES[kind]
    folders, skipped = find_folders(src, prefix)
    if not folders:
      print(f"  ! {src}: no {prefix}<n>/ folders (the {kind} archive extracted?)", flush=True)
      continue
    for p, why in skipped:
      print(f"  {os.path.relpath(p, src)}: left out ({why})", flush=True)
    paths = [p for d in folders.values() for p in d["static"] + [q for _, q in d["trial"]]]
    with Pool(workers) as pool:
      infos = dict(zip(paths, pool.map(scan, paths)))
    res = resolve(folders, infos, table, group)
    write_study(os.path.join(out, kind), kind, folders, res, infos, table, copy, src)


def add_arguments(ap):
  ap.add_argument("src", help="the release: the folder with 138_HealthyPiG/ and 50_StrokePiG/ extracted")
  ap.add_argument("out", help="folder of the two study folders, healthy/ and stroke/ (created)")
  ap.add_argument("--copy", action="store_true", help="copy the C3D files (default: symbolic links)")
  ap.add_argument("--only", choices=sorted(STUDIES), help="one of the two studies")


def run_args(a):
  """run() with the command line's arguments."""
  run(a.src, a.out, copy=a.copy, studies=(a.only,) if a.only else tuple(STUDIES))
