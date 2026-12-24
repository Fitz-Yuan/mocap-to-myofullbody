"""Where the pipeline reads and writes, how the dataset names its files, and the
stage settings: every environment variable of the pipeline is read here.

Each setting is taken from, in this order: its environment variable (named next to
it), the dataset profile, the default here. The defaults are the layout and
settings of a box-lifting dataset recorded as OptiTrack .tak takes (the box_lift
task); they apply with no profile and no variable set.

Dataset profile (M2M_DATASET=path/to/profile.toml; examples in datasets/ of the
repository): a TOML file with the settings of one dataset. Its keys are the setting
names below without "M2M_", in lower case (trial_glob = "S*_NE" is M2M_TRIAL_GLOB);
tables ([input], [naming], ...) only group them, and a key may appear once. "name"
and "description" are free text. Values: strings, numbers, true / false (= 1 / 0),
lists (joined with commas). A relative path in a profile is relative to M2M_ROOT
(root itself: to the profile's folder). An unknown key stops the run.

Input (M2M_INPUT): OptiTrack .tak (mocap2myo.tak), C3D or TRC (mocap2myo.readers).
Trial files: M2M_RAW_TRIALS (a glob under M2M_RAW_DIR, ** allowed); a trial's name is
M2M_TRIAL_NAME filled with {stem} (the file name without extension) and the named
groups of M2M_TRIAL_REGEX (matched against the whole path relative to M2M_RAW_DIR,
"/" separated; files it does not match are skipped). The subject is the trial name
up to the first M2M_SUBJECT_SEP, so the name must start with it, and the names must
match M2M_TRIAL_GLOB (how the later stages find them). Static trials: M2M_RAW_STATIC
and M2M_STATIC_REGEX (a group "subject"), one per subject at most, cached and named
M2M_STATIC_NAME. Defaults (no profile):

  $M2M_ROOT/
    raw_tak/<trial>.tak                    trial takes (M2M_RAW_DIR, M2M_RAW_TRIALS);
                                           trials match M2M_TRIAL_GLOB
    raw_tak/static/<static name>.tak       one static standing trial per subject
                                           (M2M_STATIC_NAME, M2M_RAW_STATIC), optional
    meta/anthropometrics.csv               subject, height (cm), mass (kg) per subject
                                           (M2M_ANTHRO_CSV, M2M_ANTHRO_COLUMNS; with
                                           M2M_ANTHRO=c3d read from the C3D files)
    opensim_setup/                         OpenSim model, marker set and scale setup,
                                           only for the optional OpenSim comparison
                                           (M2M_OSIM_SETUP_DIR, M2M_OSIM_SCALE_SETUP)
    raw_daq/                               box-lifting task only: the analog recordings
                                           (tasks/box_lift/force_plates.py, emg.py)
  written by the stages:
    tak_cache/   pipeline/read_raw.py            the raw files as arrays (static/ too;
                                                 M2M_CACHE_DIR, default raw_cache/ for
                                                 C3D / TRC)
    markers/     pipeline/prepare_markers.py     conditioned markers per trial, and
                                                 static/<subject>.npz (M2M_NPZ_DIR)
    ik/          pipeline/solve_ik.py            <subject>_offsets.npz, <trial>.npz (with
                                                 M2M_SCALE=segments also <subject>_scale.json
                                                 and <subject>_model.xml);
                                                 qa.py, report.py and validate/lomo.py
                                                 add qa.json, report.json / .md,
                                                 lomo.json (M2M_IK_DIR); the post-IK stage
                                                 (pipeline/ik_post.py) adds its keys to the
                                                 trial files (M2M_POST)
    repair/      pipeline/repair.py              <trial>.json, and <trial>.npz for a trial
                                                 it changed (M2M_REPAIR, M2M_REPAIR_DIR)
    ref/         tasks/<task>/build_reference.py (M2M_REF_DIR)
    kin/         pipeline/kinetics.py            joint loads per trial (M2M_KIN_DIR)
    kin/muscles/ pipeline/muscles.py (optional)  muscle forces per trial (M2M_MUSCLE_DIR)
    opensim_ik/, opensim_id/, compare_osim/   validate/opensim_ik.py,
                                                 pipeline/opensim_id.py,
                                                 validate/opensim_compare.py
                                                 (optional OpenSim comparison)
  and the motion dataset in data/<M2M_DATA>/ of the repository.

Model and marker set: M2M_MODEL names the model profile (mocap2myo/profiles/<name>.toml,
default myofullbody; the others need models/fetch.py first, M2M_MODELS_DIR), and
M2M_MARKER_SET the marker set (mocap2myo/markersets/<name>.toml, default plug_in_gait),
M2M_MARKER_ALIASES which of its alias label sets apply. Both are written back to the
environment, where the library reads them (mocap2myo.profile.selected,
mocap2myo.markerset.selected). Read elsewhere (they belong to the library, not to the
stages): MYOFULLBODY_MODEL (mocap2myo/model.py, the MyoFullBody profile's variants),
M2M_MODELS_DIR (mocap2myo/profile.py). run_all.sh also reads PY and OSIM_PY (the Python
interpreters it runs the stages with). IK_WORKERS is not a dataset setting (no profile key).

Settings with a fixed set of values fail at import on anything else (a typo would
otherwise quietly fall back to another behaviour).
"""

import glob
import importlib
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _text(v, where):
  """A profile value as the text its environment variable would hold."""
  if isinstance(v, bool):
    return "1" if v else "0"
  if isinstance(v, (int, float, str)):
    return str(v)
  if isinstance(v, list) and all(isinstance(x, (int, float, str)) and not isinstance(x, bool)
                                 for x in v):
    return ",".join(str(x) for x in v)
  raise SystemExit(f"{where}: {v!r} is not a string, number, true / false or list")


def _load_profile(path):
  """{M2M_<KEY>: text} from a dataset profile (TOML; see the module docstring)."""
  try:
    import tomllib
  except ModuleNotFoundError:  # Python 3.10
    try:
      import tomli as tomllib
    except ModuleNotFoundError:
      raise SystemExit("M2M_DATASET: a profile needs Python >= 3.11 or tomli (pip install tomli)")
  try:
    with open(os.path.expanduser(path), "rb") as f:
      data = tomllib.load(f)
  except (OSError, tomllib.TOMLDecodeError) as e:
    raise SystemExit(f"M2M_DATASET={path}: {e}")
  out = {}

  def walk(table, where):
    for k, v in table.items():
      if isinstance(v, dict):
        walk(v, f"{where}{k}.")
      elif not (where == "" and k in ("name", "description")):
        name = "M2M_" + k.upper()
        if name in out:
          raise SystemExit(f"{path}: {k} is given twice")
        out[name] = _text(v, f"{path}: {where}{k}")
  walk(data, "")
  return out, str(data.get("name", os.path.splitext(os.path.basename(path))[0]))


# the dataset profile: settings that no environment variable sets
PROFILE = os.environ.get("M2M_DATASET", "")
_PROFILE, PROFILE_NAME = _load_profile(PROFILE) if PROFILE else ({}, "")
_USED = set()  # settings read (a profile key that is none of them stops the run)


def _env(name, default):
  _USED.add(name)
  if name in os.environ:
    return os.environ[name]
  return _PROFILE.get(name, default)


def _path(name, default):
  """A folder / file setting: the variable as given (~ expanded), a profile path
  (relative to ROOT), or the default."""
  _USED.add(name)
  if name in os.environ:
    return os.path.expanduser(os.environ[name])
  if name in _PROFILE:
    p = os.path.expanduser(_PROFILE[name])
    return p if os.path.isabs(p) else os.path.join(ROOT, p)
  return default


def _regex(name, default, groups=()):
  """A regular-expression setting; must compile (and have the named groups)."""
  v = _env(name, default)
  try:
    rx = re.compile(v)
  except re.error as e:
    raise SystemExit(f"{name}={v!r}: {e}")
  missing = [g for g in groups if g not in rx.groupindex]
  if missing:
    raise SystemExit(f"{name}={v!r}: needs the named group(s) {missing}, e.g. (?P<subject>...)")
  return v


def _choice(name, default, allowed):
  """An enum setting: its value must be one of `allowed`."""
  v = _env(name, default)
  if v not in allowed:
    raise SystemExit(f"{name}={v!r}: expected one of {', '.join(allowed)}")
  return v


def _flag(name, default):
  """An on / off setting: "1" or "0"."""
  return _choice(name, default, ("0", "1")) == "1"


# --- data folders --------------------------------------------------------------

_USED.add("M2M_ROOT")
if "M2M_ROOT" in os.environ or "M2M_ROOT" not in _PROFILE:
  ROOT = os.path.expanduser(os.environ.get("M2M_ROOT", "~/data/mocap2myo"))
else:  # a relative root in a profile: relative to the profile's folder
  ROOT = os.path.join(os.path.dirname(os.path.abspath(os.path.expanduser(PROFILE))),
                      os.path.expanduser(_PROFILE["M2M_ROOT"]))
# input: the raw recordings (M2M_RAW_DIR -> read_raw.py -> M2M_CACHE_DIR)
INPUT = _choice("M2M_INPUT", "tak", ("tak", "c3d", "trc", "b3d", "csv", "tsv"))  # kind of the raw files (csv: Motive, tsv: QTM)
RAW_DIR = _path("M2M_RAW_DIR", os.path.join(ROOT, "raw_tak"))
CACHE_DIR = _path("M2M_CACHE_DIR",
                  os.path.join(ROOT, "tak_cache" if INPUT == "tak" else "raw_cache"))
NPZ_DIR = _path("M2M_NPZ_DIR", os.path.join(ROOT, "markers"))
IK_DIR = _path("M2M_IK_DIR", os.path.join(ROOT, "ik"))
REF_DIR = _path("M2M_REF_DIR", os.path.join(ROOT, "ref"))
DATA_NAME = _env("M2M_DATA", "box_lift")  # dataset folder in data/ of the repository
DATA_DIR = os.path.join(REPO, "data", DATA_NAME)
DATA_STEM = _env("M2M_DATA_STEM", "box_lift")  # motion_<stem>[_ok]_100hz.npz

# --- dataset naming ------------------------------------------------------------

TRIAL_GLOB = _env("M2M_TRIAL_GLOB", "S*_NE")  # trial names (in every stage folder)
SUBJECT_SEP = _env("M2M_SUBJECT_SEP", "_")  # subject = trial name up to the first one
STATIC_NAME = _env("M2M_STATIC_NAME", "{subject}_Anatomy")  # static trial of a subject
if STATIC_NAME.count("{subject}") != 1:
  raise SystemExit(f"M2M_STATIC_NAME={STATIC_NAME!r}: needs {{subject}} once")
_EXT = "." + INPUT
# trial files: a glob under RAW_DIR (** = any folders); their names, see the docstring
RAW_TRIALS = _env("M2M_RAW_TRIALS", TRIAL_GLOB + _EXT)
TRIAL_REGEX = _regex("M2M_TRIAL_REGEX", "")  # "" = every file the glob finds
TRIAL_NAME = _env("M2M_TRIAL_NAME", "{stem}")
# static trial files and the subject of each (the regex's group "subject")
_pre, _post = STATIC_NAME.split("{subject}")
RAW_STATIC = _env("M2M_RAW_STATIC", "static/" + _pre + "*" + _post + _EXT)
STATIC_REGEX = _regex("M2M_STATIC_REGEX", "static/" + re.escape(_pre) + "(?P<subject>.+)"
                      + re.escape(_post + _EXT), groups=("subject",))
# read_raw.py: the raw files' up axis ("y" for a Motive take, whose world is Y-up and which
# prepare_markers.py turns Z-up; C3D / TRC: "auto" = from the head and foot markers, or
# x / y / z, optionally with a sign) and length unit ("" = the file's own)
UP = _choice("M2M_UP", "y" if INPUT == "tak" else "auto",
             ("y",) if INPUT == "tak" else ("auto", "x", "y", "z", "-x", "-y", "-z"))
UNITS = _choice("M2M_UNITS", "", ("", "m", "cm", "mm"))
# frame rate: "native" = the file's; a number = keep every k-th frame, k = native / it
# (an integer, e.g. 200 Hz -> 100 Hz; the plates come along, the analog channels keep
# their own rate)
_rate = _env("M2M_RATE", "native")
try:
  RATE = None if _rate == "native" else float(_rate)
except ValueError:
  raise SystemExit(f"M2M_RATE={_rate!r}: expected native or a rate in Hz")
if RATE is not None and not RATE > 0:
  raise SystemExit(f"M2M_RATE={_rate!r}: expected native or a rate > 0 Hz")
# C3D: point labels that are not markers although no POINT type group lists them (kept
# with the model outputs), e.g. Plug-in-Gait's segment points; analog channels to keep
# (EMG, ...; force-plate channels never: they become the plates)
POINTS_EXCLUDE = _regex("M2M_POINTS_EXCLUDE", "")
ANALOG = _regex("M2M_ANALOG", ".*")  # "" = none
# C3D force plates: sign of ezc3d's force and moment ("auto": the vertical force on a
# loaded plate points up) and the vertical force (N) below which there is no centre of
# pressure
FP_SIGN = _choice("M2M_FP_SIGN", "auto", ("auto", "1", "-1"))
FP_MIN_FZ = float(_env("M2M_FP_MIN_FZ", 20.0))
# the marker set the dataset uses (mocap2myo/markersets/<name>.toml; see marker_set()) and
# which of its alias label sets a recording may use ("auto": the one that matches its labels
# best, if it beats the set's own labels; "none"; or names, comma separated)
_SETS = sorted(f[:-5] for f in os.listdir(os.path.join(REPO, "mocap2myo", "markersets"))
               if f.endswith(".toml"))
MARKER_SET = _choice("M2M_MARKER_SET", "plug_in_gait", _SETS)
MARKER_ALIASES = _env("M2M_MARKER_ALIASES", "auto")
# the model (mocap2myo/profiles/<name>.toml; see model_profile())
_MODELS = sorted(f[:-5] for f in os.listdir(os.path.join(REPO, "mocap2myo", "profiles"))
                 if f.endswith(".toml") and f != "sources.toml")
MODEL = _choice("M2M_MODEL", "myofullbody", _MODELS)
# the library reads the same two (mocap2myo.markerset.selected, mocap2myo.profile.selected;
# also in the stages' worker processes)
os.environ["M2M_MARKER_SET"] = MARKER_SET
os.environ["M2M_MODEL"] = MODEL
# subject heights and masses: "csv" (ANTHRO_CSV) or "c3d" (C3D parameters, "GROUP:NAME":
# the entry NAME of the group's LABELS / VALUES / UNITS, or a parameter NAME; collected by
# read_raw.py into <M2M_CACHE_DIR>/anthropometrics.csv, which is then ANTHRO_CSV)
ANTHRO = _choice("M2M_ANTHRO", "csv", ("csv", "c3d"))
ANTHRO_C3D_HEIGHT = _env("M2M_ANTHRO_C3D_HEIGHT", "SUBJECT:height")
ANTHRO_C3D_MASS = _env("M2M_ANTHRO_C3D_MASS", "SUBJECT:weight")
if ANTHRO == "c3d" and INPUT not in ("c3d", "b3d"):  # .b3d: the subject's height, mass and sex
  raise SystemExit("M2M_ANTHRO=c3d needs M2M_INPUT=c3d (or b3d)")
ANTHRO_CSV = _path("M2M_ANTHRO_CSV", os.path.join(CACHE_DIR, "anthropometrics.csv")
                   if ANTHRO == "c3d" else os.path.join(ROOT, "meta", "anthropometrics.csv"))
# CSV columns: subject, height (cm), mass (kg)
SEX_COLUMN = _env("M2M_SEX_COLUMN", "")  # optional: the subject's sex (kinetics.py, M2M_KIN_BSIP)
ANTHRO_COLUMNS = tuple(c.strip() for c in
                       _env("M2M_ANTHRO_COLUMNS", "Subject,Height,Weight").split(","))
# the CSV's subject cell -> the subject as in the file names (1 -> "S01"); a cell that
# is not a number (e.g. already "S01") is taken as it is (and every cell with
# M2M_ANTHRO=c3d)
ANTHRO_SUBJECT = _env("M2M_ANTHRO_SUBJECT", "S{:02d}")


def subject_of(trial):
  """Subject of a trial (or static trial) name."""
  return trial.split(SUBJECT_SEP)[0]


# files the stages write next to the trials: <subject>_offsets.npz (solve_ik.py),
# <trial>_<a>-<b>.npz (solve_ik.py with M2M_IK_FRAMES), <name>.part.npz (being written)
_NOT_TRIAL = re.compile(r"(_offsets|_\d+-\d+|\.part)$")


def _raw_files(pattern, regex):
  """[(path, stem, regex groups)] of the files under RAW_DIR matching the glob (and the
  regex, on the "/"-separated path relative to RAW_DIR), and the paths it skipped."""
  out, skipped = [], []
  for p in sorted(glob.glob(os.path.join(RAW_DIR, pattern), recursive=True)):
    if not os.path.isfile(p):
      continue
    rel = os.path.relpath(p, RAW_DIR).replace(os.sep, "/")
    entries = [(p, rel, os.path.splitext(os.path.basename(p))[0])]
    if p.lower().endswith(".tsv"):  # QTM: the plates, analog channels, ... of a trial are files beside it
      from mocap2myo.readers import qtm_tsv_content
      if qtm_tsv_content(p) != "3D":
        continue
    if p.lower().endswith(".b3d"):  # one entry per trial in the file: "<path>#<trial>"
      from mocap2myo.readers import b3d_trials
      entries = [(f"{p}#{t}", f"{rel}#{t}", t) for t in b3d_trials(p)]
    for path, rp, stem in entries:
      m = re.fullmatch(regex, rp) if regex else None
      if regex and m is None:
        skipped.append(rp)
        continue
      out.append((path, stem, m.groupdict() if m else {}))
  return out, skipped


def raw_trials():
  """({trial name: path}, skipped paths) of the trial files (sorted by name)."""
  import fnmatch
  found, skipped = _raw_files(RAW_TRIALS, TRIAL_REGEX)
  out = {}
  for p, stem, g in found:
    try:
      name = TRIAL_NAME.format(stem=stem, **g)
    except (KeyError, IndexError, ValueError) as e:
      raise SystemExit(f"M2M_TRIAL_NAME={TRIAL_NAME!r} for {p}: {e!r} (fields: stem and the "
                       f"named groups of M2M_TRIAL_REGEX {sorted(g)})")
    if _NOT_TRIAL.search(name):
      skipped.append(os.path.relpath(p, RAW_DIR))
      continue
    if "subject" in g and subject_of(name) != g["subject"]:
      raise SystemExit(f"{p}: trial name {name!r} does not start with its subject "
                       f"{g['subject']!r} + M2M_SUBJECT_SEP {SUBJECT_SEP!r}")
    if not fnmatch.fnmatchcase(name, TRIAL_GLOB):
      raise SystemExit(f"{p}: trial name {name!r} does not match M2M_TRIAL_GLOB "
                       f"{TRIAL_GLOB!r}, which the later stages find trials by")
    if name in out:
      raise SystemExit(f"two files give the trial name {name!r}: {out[name]}, {p}")
    out[name] = p
  return dict(sorted(out.items())), skipped


def raw_statics():
  """({subject: path}, skipped paths) of the static trial files."""
  found, skipped = _raw_files(RAW_STATIC, STATIC_REGEX)
  out = {}
  for p, stem, g in found:
    s = g["subject"]
    if s in out:
      raise SystemExit(f"two static trials for subject {s}: {out[s]}, {p} "
                       "(M2M_RAW_STATIC / M2M_STATIC_REGEX must pick one)")
    out[s] = p
  return dict(sorted(out.items())), skipped


def trials(folder, ext=".npz"):
  """Sorted trial names with a file <name><ext> in folder (matching M2M_TRIAL_GLOB)."""
  names = (os.path.basename(p)[:-len(ext)]
           for p in glob.glob(os.path.join(folder, TRIAL_GLOB + ext)))
  return sorted(n for n in names if not _NOT_TRIAL.search(n))


def static_name(subject):
  return STATIC_NAME.format(subject=subject)


def static_files(folder, ext):
  """Sorted (subject, path) of the static trials in folder."""
  pre, post = STATIC_NAME.split("{subject}")
  pat = re.compile(re.escape(pre) + "(.+)" + re.escape(post + ext) + "$")
  out = []
  for p in sorted(glob.glob(os.path.join(folder, static_name("*") + ext))):
    m = pat.match(os.path.basename(p))
    if m:
      out.append((m.group(1), p))
  return out


def _anthro_subject(cell):
  """The CSV's subject cell -> the subject as in the file names (ANTHRO_SUBJECT)."""
  if ANTHRO == "c3d":
    return cell  # read_raw.py wrote the subjects as named in the trials
  try:
    num = float(cell)
  except ValueError:
    return cell  # already a name, e.g. "S01"
  return ANTHRO_SUBJECT.format(int(num))


def _col_key(name):
  """A header's comparable form: case, spaces and a unit in brackets ignored, mass = weight
  ("Height (cm)" = "height", "Mass [kg]" = "weight")."""
  k = re.sub(r"[\(\[].*?[\)\]]", "", name).strip().lower().replace(" ", "")
  return "weight" if k == "mass" else k


def _anthro_rows():
  """(subject, row dict) per CSV row with a subject; the row's keys are ANTHRO_COLUMNS (and
  CARRIED_COLUMN, SEX_COLUMN) whatever the header writes (_col_key)."""
  import csv
  with open(ANTHRO_CSV, newline="", encoding="utf-8-sig") as f:
    raw = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
  have = list(raw[0]) if raw else []
  by_key = {_col_key(h): h for h in have}
  want = list(ANTHRO_COLUMNS) + [c for c in (CARRIED_COLUMN, SEX_COLUMN) if c]
  missing = [c for c in ANTHRO_COLUMNS if _col_key(c) not in by_key]
  if missing:
    raise SystemExit(f"{ANTHRO_CSV}: no column {missing} (its columns: {have}); name them "
                     f"{', '.join(ANTHRO_COLUMNS)} (height in cm, mass in kg), or set anthro_columns "
                     "in the profile (M2M_ANTHRO_COLUMNS)")
  rows = [{c: r[by_key[_col_key(c)]] for c in want if _col_key(c) in by_key} for r in raw]
  sc = ANTHRO_COLUMNS[0]
  return [(_anthro_subject(r[sc]), r) for r in rows if r.get(sc)]


def anthropometrics():
  """{subject: {"height_cm", "mass_kg"}} from ANTHRO_CSV."""
  _, hc, mc = ANTHRO_COLUMNS
  out = {}
  for s, r in _anthro_rows():
    try:
      out[s] = {"height_cm": float(r[hc]), "mass_kg": float(r[mc])}
    except ValueError:  # a blank cell (mocap2myo init's template) or no number: not given yet
      continue
  return out


def usage(doc):
  """-h / --help on a stage script: print its docstring and exit."""
  if any(a in ("-h", "--help") for a in sys.argv[1:]):
    print(doc.strip())
    sys.exit(0)


def workers():
  """Parallel processes of every parallel stage (IK_WORKERS, default 12); ~1-2 GB each
  for the IK."""
  return int(os.environ.get("IK_WORKERS", 12))


# --- task ----------------------------------------------------------------------

# tasks/<M2M_TASK>/: the task-specific parts (objects, scene, reference, dataset);
# "none" = body motion only
TASK = _env("M2M_TASK", "box_lift")


def task():
  """The task package (tasks/<TASK>/), or None. A task that needs something of the model
  (box_lift: hands) checks M2M_MODEL here (its check_model) and stops the run if it lacks it."""
  if TASK in ("", "none"):
    return None
  if not os.path.exists(os.path.join(REPO, "tasks", TASK, "__init__.py")):
    raise SystemExit(f"M2M_TASK={TASK!r}: no package tasks/{TASK}/ (or 'none' for the body only)")
  mod = importlib.import_module(f"tasks.{TASK}")
  if hasattr(mod, "check_model"):
    mod.check_model(model_profile())
  return mod


# --- IK (solve_ik.py; lomo.py repeats the tracking settings) ----------------------

OUTLIER = 0.05  # m, subject calibration: 1-3 markers farther than this = mislabelled
# tracking IK: marker error beyond which 1-3 markers count as mislabelled (0 = none;
# the calibration keeps OUTLIER)
TRACK_OUTLIER = float(_env("M2M_OUTLIER", OUTLIER))
# ik.ik_trial root_init ("prev" or "pelvis"); "pelvis" keeps the root on the pelvis
# markers in deep stoops, where a warm start from the previous frame can slide away (the
# frames past the model's joint limits are left to the dataset QA, tasks/box_lift/build_dataset.py)
ROOT_INIT = _choice("M2M_ROOT_INIT", "pelvis", ("prev", "pelvis"))
MTP_PRIOR = float(_env("M2M_MTP_PRIOR", 0.1))
ANCHOR_CENTROID = _flag("M2M_ANCHOR_CENTROID", "1")  # ik.ik_trial, see ik.MarkerModel.solve
# ik.ik_trial pelvis_gap ("carry" or "solve"): frames with a pelvis marker missing
# (the carried box hides it)
PELVIS_GAP = _choice("M2M_PELVIS_GAP", "solve", ("carry", "solve"))
# ik.MarkerModel.solve: Cauchy marker loss (m) instead of the outlier re-solve
# (markers flipping in / out at the threshold made the root jump); 0 = re-solve.
# Tracking IK only (the subject calibration keeps the re-solve, see solve_ik.calib)
ROBUST = float(_env("M2M_ROBUST", 0.025))
LOWPASS_HZ = float(_env("M2M_LOWPASS_HZ", 6.0))  # ik.load_trial: marker low-pass (0 = raw)
if LOWPASS_HZ < 0:
  raise SystemExit(f"M2M_LOWPASS_HZ={LOWPASS_HZ}: expected >= 0 (0 = no filter)")
# ik.load_trial: gaps of a marker up to M2M_MAX_GAP_S seen on both sides are filled by a cubic
# spline (Howarth & Callaghan 2010: spline for short gaps; longer ones are left to the IK);
# "linear" was the default before 2026-10
GAP_FILL = _choice("M2M_GAP_FILL", "spline", ("spline", "linear"))
MAX_GAP_S = float(_env("M2M_MAX_GAP_S", 0.2))
# anchor the subject calibration on the static standing trial (ik.calibrate static=...;
# <M2M_NPZ_DIR>/static/<subject>.npz from prepare_markers.py). A subject without one
# uses quiet-standing frames of its trials. Off by default here; run_all.sh and
# mocap2myo run turn it on when no profile is given (M2M_STATIC=1).
STATIC = _flag("M2M_STATIC", "0")
STATIC_SHARE = float(_env("M2M_STATIC_SHARE", 0.5))
STATIC_W = float(_env("M2M_STATIC_W", 1.0))
# the pose the static trial's joints are pulled toward (weight M2M_STATIC_W): "neutral" = the
# model's neutral pose (hips, knees and ankles at 0: the subject stands upright); "c3d" = the
# subject's own standing pose as the static trial's C3D model outputs measured it (Vicon
# Plug-in-Gait: LHipAngles, LKneeAngles): hip and knee flexion, for subjects who do not stand
# upright (after a stroke, in old age); the other joints stay neutral (pipeline/solve_ik.py,
# STATIC_POSE_C3D). A static trial without them falls back to neutral.
STATIC_POSE = _choice("M2M_STATIC_POSE", "neutral", ("neutral", "c3d"))
# markers of the static trial that are not the trials' markers, left out of its frames (comma
# separated labels): with a knee alignment device (Plug-in-Gait's KAD) the static trial's knee
# markers are the device's, 1-3 cm from where the knee markers of the trials sit
STATIC_EXCLUDE = tuple(l.strip() for l in _env("M2M_STATIC_EXCLUDE", "").split(",") if l.strip())
# "legs": the static trial places only pelvis / leg markers (arm and trunk markers
# from the trials alone); "legs_only": leg markers only (pelvis from the trials);
# "all": every marker
STATIC_MARKERS = _choice("M2M_STATIC_MARKERS", "legs", ("legs", "legs_only", "all"))
# calibration: how far (m) a foot marker may move from its anatomical guess: foot
# markers on footwear (TOE on the toe box) can sit further from their landmark than the
# 6 cm cap of the other markers allows with the flat-foot calibration -> 10 cm
FOOT_CAP = float(_env("M2M_FOOT_CAP", 0.10))
# ... and any other marker (not "loose", not "foot"): the bony-landmark markers. 6 cm leaves
# the pelvis tilt and the knee angle of the static pose free within ~20 deg (then the static
# trial's near-neutral joints decide them, M2M_STATIC_W). A marker palpated on the skin over a
# bony landmark sits within ~2.5 cm of it (RMS spread of palpated landmarks 6-21 mm within and
# 13-25 mm between examiners, Della Croce et al. 1999, Med Biol Eng Comput 37:155) when the
# model's landmarks are the subject's (M2M_SCALE=segments)
MARKER_CAP = float(_env("M2M_MARKER_CAP", 0.06))
FLAT_W = float(_env("M2M_FLAT_W", 30.0))
# a subject with no static trial and no standing: calibrate the feet on mid-stance frames, one
# foot flat (solve_ik.standing_frames)
CALIB_MID_STANCE = _flag("M2M_CALIB_MID_STANCE", "1")
# calibrate a subject on at most this many of its trials (a fixed random subset; 0 = all), for a subject with
# hundreds of trials (one SMPL body for every AMASS clip): the calibration samples 40 frames of each trial
CALIB_MAX_TRIALS = int(_env("M2M_CALIB_MAX_TRIALS", 0))
if CALIB_MAX_TRIALS < 0:
  raise SystemExit(f"M2M_CALIB_MAX_TRIALS={CALIB_MAX_TRIALS}: expected >= 0 (0 = every trial)")
CALIB_UPRIGHT = _flag("M2M_CALIB_UPRIGHT", "0")  # that subset from the upright trials (solve_ik.upright_pick)
# a file of trial names (one per line, # comments): a subject with trials in it is calibrated on exactly those
# (pipeline/solve_ik.py; M2M_CALIB_MAX_TRIALS and M2M_CALIB_UPRIGHT do not apply to it); "" = none
CALIB_TRIALS = _path("M2M_CALIB_TRIALS", "") if _env("M2M_CALIB_TRIALS", "") else ""
# frame-to-frame smoothing of the profile's smooth_heavy joints (ankle, subtalar), per frame at
# 100 Hz (ik.ik_trial ankle_smooth). 0.08: chosen on walking (ramp dataset, leave-one-subject-out
# against Vicon Plug-in-Gait); 0.3, the earlier value, lagged fast ankle motion
# frame-to-frame smoothing of every other joint (ik.ik_trial smooth), per frame at 100 Hz
IK_SMOOTH = float(_env("M2M_IK_SMOOTH", 0.05))
# tracking-loss recovery (ik.ik_trial recover, ik.LOST_DIST): a frame that leaves 2+ body
# markers > 6 cm off is solved again from scratch and the better fit kept. The CPU IK's: the GPU
# IK runs without it when it is on by default, and stops when it was asked for (the GPU IK has its
# own recovery, M2M_IK_GPU_RECOVER)
IK_RECOVER = _flag("M2M_IK_RECOVER", "1")
IK_RECOVER_GIVEN = "M2M_IK_RECOVER" in os.environ or "M2M_IK_RECOVER" in _PROFILE
# how far (m) 2+ body markers must be from the model to try the recovery: 10 cm, 2.5 times the
# largest marker error OpenSim's IK guidelines accept (the QA's lost-limb check keeps 6 cm,
# ik.LOST_DIST). AddBiomechanics walking, where the arm markers fit loosely: 5 one-frame
# pose jumps with 10 cm instead of 24 with 6 cm
IK_RECOVER_DIST = float(_env("M2M_IK_RECOVER_DIST", 0.10))
IK_ANKLE_SMOOTH = float(_env("M2M_IK_ANKLE_SMOOTH", 0.08))
IK_CHART_SWITCH = _flag("M2M_IK_CHART_SWITCH", "0")  # the shoulder chart switch (ik.CHART_TOL; CPU and GPU IK)
IK_FLOOR = _choice("M2M_IK_FLOOR", "first", ("first", "trial"))  # the IK's floor (ik.FLOOR_DEADBAND)
IK_GPU_RECOVER = _flag("M2M_IK_GPU_RECOVER", "0")  # the GPU IK's tracking-loss recovery (ik_gpu.ik_trials_gpu)

# opt-in: a 3-hinge neck in the IK model (ik.NECK), so the head follows its markers; the
# IK output keeps the plain model's qpos layout plus neck_qpos [T, 3]
NECK = _flag("M2M_NECK", "0")
# How the model and the subject are brought to one size (mocap2myo/scaling.py).
# "uniform" (default): the markers are scaled to the model by model height / subject height
# (ik.load_trial); the model keeps its proportions. "segments" (opt-in): the model is scaled
# to each subject, segment by segment, from the static trial (as OpenSim's Scale: marker
# distances against the model's marker guesses; pelvis width and depth, trunk length and
# shoulder width, thigh, shank, foot, upper arm, forearm, hand; the head and any segment no
# marker pair measures at subject height / model height), and the markers stay in the
# subject's own size (the IK files' "scale" is 1). solve_ik.py measures each subject once
# (<M2M_IK_DIR>/<subject>_scale.json, cached like the offsets) and writes the scaled model
# with the subject's markers (<subject>_model.xml); every later stage rebuilds the subject's
# model from the factors, and an IK run of the other mode stops them. The factors come from
# the subject's static trial when there is one (whether or not M2M_STATIC calibrates on it),
# else from quiet standing in its trials.
SCALE = _choice("M2M_SCALE", "uniform", ("uniform", "segments"))
# segments: scaling groups kept at the uniform factor anyway (mocap2myo.scaling.GROUP_NAMES,
# comma separated; e.g. "foot" when the heel and toe markers sit on thick shoes)
SCALE_UNIFORM = tuple(g.strip() for g in _env("M2M_SCALE_UNIFORM", "").split(",") if g.strip())
_bad = [g for g in SCALE_UNIFORM if g not in ("pelvis", "torso", "thigh", "shank", "foot",
                                               "upper_arm", "forearm", "hand", "head")]
if _bad:
  raise SystemExit(f"M2M_SCALE_UNIFORM: unknown scaling group(s) {_bad}; expected pelvis, torso, "
                   "thigh, shank, foot, upper_arm, forearm, hand, head")
IK_FRAMES = _env("M2M_IK_FRAMES", "")  # "a:b": tracking IK on that frame range only (pilot / timing)
LOMO_EVERY_S = float(_env("M2M_LOMO_EVERY_S", 1.0))  # validate/lomo.py: one frame per this many s
# pipeline/confidence.py (optional): per-joint, per-frame standard deviation of the IK from
# how firmly the markers pin each joint (with lomo.json when there is one); written to
# M2M_CONF_DIR, computed every M2M_CONF_STEP_S seconds and interpolated
CONF_DIR = _path("M2M_CONF_DIR", os.path.join(IK_DIR, "confidence"))
CONF_STEP_S = float(_env("M2M_CONF_STEP_S", 0.04))

# --- post-IK, scenes, repair, motion export (docs: pipeline/repair, pipeline/scenes) --------

POST = _flag("M2M_POST", "0")  # mocap2myo run includes the post-IK stage (pipeline/ik_post.py)
# the boxes each trial stands on: a box table (mocap2myo.scenes.read_box_table; "" = level ground everywhere)
SCENE_TABLE = _path("M2M_SCENE_TABLE", "")
# a ramp with force plates in it: the trials are solved in the plates' frame (mocap2myo.scenes.to_plate_frame)
SCENE_PLATE_FRAME = _flag("M2M_SCENE_PLATE_FRAME", "0")
REPAIR = _flag("M2M_REPAIR", "0")  # mocap2myo run includes the repair stage (pipeline/repair.py)
REPAIR_DIR = _path("M2M_REPAIR_DIR", os.path.join(ROOT, "repair"))
# the repair also holds the left and right leg geoms apart (mocap2myo.repair.LEG_TRIG)
REPAIR_LEG_SEPARATION = _flag("M2M_REPAIR_LEG_SEPARATION", "0")
# the rate of the exported clips (export motion --fps), which the repair previews them at
EXPORT_FPS = float(_env("M2M_EXPORT_FPS", 100.0))
if not EXPORT_FPS > 0:
  raise SystemExit(f"M2M_EXPORT_FPS={EXPORT_FPS}: expected > 0")
# the shortest clip the export keeps (export motion --min-s), the repair's pieces and the quality checks' E1
EXPORT_MIN_S = float(_env("M2M_EXPORT_MIN_S", 1.0))

# --- inverse dynamics (kinetics.py) and the OpenSim comparison ---------------------

KIN_DIR = _path("M2M_KIN_DIR", os.path.join(ROOT, "kin"))
# low-pass (Hz) of the body (and carried object) positions before they are
# differentiated twice; also the OpenSim ID's filter (pipeline/opensim_id.py)
KIN_LOWPASS_HZ = float(_env("M2M_KIN_LOWPASS_HZ", 6.0))
if not KIN_LOWPASS_HZ > 0:
  raise SystemExit(f"M2M_KIN_LOWPASS_HZ={KIN_LOWPASS_HZ}: the inverse dynamics needs a "
                   "low-pass above 0 Hz (default 6)")
# force plates in the inverse dynamics (C3D inputs): low-passed with the body positions'
# filter (KIN_LOWPASS_HZ, mocap2myo.kinetics.lowpass_plates), so that force and motion carry
# the same frequencies; filtered differently they put impact artefacts into the joint
# moments around heel strike (Kristianslund et al. 2012, J Biomech 45:666). "0": the plates
# unfiltered (as before; for comparison)
KIN_FILTER_PLATES = _flag("M2M_KIN_FILTER_PLATES", "1")
# the ground reaction shared between the feet off the plates (mocap2myo.kinetics
# Kinetics.ground_split): "lever" = the lever rule along the line between the feet, every
# component in the vertical's proportion; "vpp" = graded sole contact (a heel landing fast
# counts) and the feet's forces converging 0.35 m above the centre of mass, so the trailing
# foot pushes forward while the leading one brakes. Against the plates of two public gait
# datasets (double support, the plates left out): hip / knee / ankle moment RMS error
# 59 / 66 / 88 -> 23 / 36 / 53 N m (level walking, 36 trials) and 49 / 41 / 39 -> 13 / 17 /
# 20 N m (Moissenet, 40 trials)
KIN_SPLIT = _choice("M2M_KIN_SPLIT", "lever", ("lever", "vpp"))
# segment masses: "deleva" (de Leva 1996, by sex with M2M_SEX_COLUMN, else the mean of the
# male and female tables; the default), "dempster" (Dempster 1955 as Winter 2009 tabulates it,
# as Vicon Plug-in-Gait) or "model" (the model's own distribution scaled to the body mass, as
# OpenSim's Scale tool keeps it; MyoFullBody's head and neck are 2.8 % of the body against
# 6.7-8.1 % in the tables). The total ground force and the leg moments in stance barely
# change between them; L5/S1 does, with the trunk's share. mocap2myo.kinetics.bsip_factors
KIN_BSIP = _choice("M2M_KIN_BSIP", "deleva", ("deleva", "dempster", "model"))
# the inverse dynamics' body mass: "plates" (default): the static trial's force plates where they read within 0.8-1.25
# of the anthropometrics' mass, else that mass; "table": always the anthropometrics' mass (a table already checked)
BODY_MASS = _choice("M2M_BODY_MASS", "plates", ("plates", "table"))
# masses in the subject models that are written out (<subject>_model.xml, export subjects): "model" (default: the
# model's own, whatever the subject weighs) or "subject": the body mass and segment masses the inverse dynamics
# uses (kinetics.py body_mass, M2M_KIN_BSIP), the inertias with them (helper bodies under 10 g keep
# their placeholder inertias, which kinetics.py leaves out)
MODEL_MASS = _choice("M2M_MODEL_MASS", "model", ("model", "subject"))
# Mass while recorded, if the subjects wore equipment (a backpack, a measuring system):
# a column of the anthropometrics CSV with the total mass; the
# difference to the body mass is lumped at CARRIED_BODY's centre of mass. "" = none.
CARRIED_COLUMN = _env("M2M_CARRIED_COLUMN", "" if PROFILE else "Wgt+K5")  # no profile: the default layout's column
CARRIED_BODY = _env("M2M_CARRIED_BODY", "torso")


def sexes():
  """{subject: "m" / "f" / None} from SEX_COLUMN of the anthropometrics CSV (m, male, M /
  f, female, w, F); empty without the column."""
  if not SEX_COLUMN:
    return {}
  code = lambda v: "m" if v[:1].lower() == "m" else "f" if v[:1].lower() in ("f", "w") else None
  return {s: code(r.get(SEX_COLUMN, "")) for s, r in _anthro_rows()}


def carried_mass():
  """{subject: kg of equipment worn} from CARRIED_COLUMN (empty if there is none)."""
  if not CARRIED_COLUMN:
    return {}
  mc = ANTHRO_COLUMNS[2]
  return {s: float(r[CARRIED_COLUMN]) - float(r[mc]) for s, r in _anthro_rows()
          if r.get(CARRIED_COLUMN)}


# --- muscle forces (muscles.py, optional): static optimisation on the joint loads ------

MUSCLE_DIR = _path("M2M_MUSCLE_DIR", os.path.join(KIN_DIR, "muscles"))
# the joints whose net moments the muscles must match: "auto" = the top-down ones (L5/S1,
# shoulders, elbows) and, when the trial's kinetics used force plates, hips, knees and
# ankles; "top_down"; "all"; or joint names of the kinetics, comma separated
MUSCLE_JOINTS = _env("M2M_MUSCLE_JOINTS", "auto")
# reserve torques: weight 1 / R^2 in the cost, R in N m (small: a reserve shows where the
# muscles cannot supply the moment)
MUSCLE_RESERVE = float(_env("M2M_MUSCLE_RESERVE", 1.0))
if not MUSCLE_RESERVE > 0:
  raise SystemExit(f"M2M_MUSCLE_RESERVE={MUSCLE_RESERVE}: expected > 0 N m")
# cost: sum of squared activations ("none"), or each weighted by the muscle's fibre volume
# ("volume": independent of how many slips a muscle is split into)
MUSCLE_WEIGHT = _choice("M2M_MUSCLE_WEIGHT", "none", ("none", "volume"))
MUSCLE_FV = _flag("M2M_MUSCLE_FV", "1")  # force-velocity curve (0: isometric)
MUSCLE_PASSIVE = _flag("M2M_MUSCLE_PASSIVE", "1")  # passive muscle forces
# factor on every muscle's maximum isometric force (active and passive); 1 = the model's
MUSCLE_STRENGTH = float(_env("M2M_MUSCLE_STRENGTH", 1.0))
if not MUSCLE_STRENGTH > 0:
  raise SystemExit(f"M2M_MUSCLE_STRENGTH={MUSCLE_STRENGTH}: expected > 0")
# the subject's muscles: "none" (the model's forces) or "mass": every maximum isometric force
# x subject mass / model mass (muscle volume grows with mass x height, Handsfield et al. 2014,
# J Biomech 47:631, and fibre length with height, so the cross-section with mass)
MUSCLE_SCALE = _choice("M2M_MUSCLE_SCALE", "none", ("none", "mass"))
# validate/emg_compare.py: EMG channel -> model muscles, "channel=muscle+muscle,..." (C3D
# analog labels; a task with its own EMG reader brings its own map)
EMG_MAP = _env("M2M_EMG_MAP", "")
# validate/pig_compare.py: a trial whose plates measure a vertical force above this many body weights is left out of
# the moments and powers (broken plate channels); 0: no limit. Walking peaks at ~1.2, running 2.5-3, jumps and
# landings higher: raise it for those
PIG_MAX_BW = float(_env("M2M_PIG_MAX_BW", 3.0))
if not PIG_MAX_BW >= 0:
  raise SystemExit(f"M2M_PIG_MAX_BW={PIG_MAX_BW}: expected >= 0 body weights (0: no limit)")


# --- validation inputs ---------------------------------------------------------

XSENS_TRIAL = _env("M2M_XSENS_TRIAL", "S11_Spring_NE")  # trial with a usable Xsens c3d
XSENS_C3D = _path("M2M_XSENS_C3D", os.path.join(ROOT, "xsens_s11", f"{XSENS_TRIAL}.c3d"))
# validate/opensim_ik.py: Model.osim, markers.xml and the ScaleTool setup (see README)
OSIM_SETUP_DIR = _path("M2M_OSIM_SETUP_DIR", os.path.join(ROOT, "opensim_setup"))
OSIM_SCALE_SETUP = os.path.join(OSIM_SETUP_DIR, os.path.expanduser(
  _env("M2M_OSIM_SCALE_SETUP", "Sub_09__Scalingsetup_09.xml")))
OSIM_DIR = os.path.join(ROOT, "opensim_ik")  # validate/opensim_ik.py output
OSIM_ID_DIR = os.path.join(ROOT, "opensim_id")  # opensim_id.py output
OSIM_COMPARE_DIR = os.path.join(ROOT, "compare_osim")  # validate/opensim_compare.py output


def marker_set():
  """The dataset's marker set (M2M_MARKER_SET; a mocap2myo.markerset.MarkerSet), with
  M2M_MARKER_ALIASES checked against its alias sets."""
  from mocap2myo import markerset as ms
  s = ms.load(MARKER_SET)
  if MARKER_ALIASES not in ("auto", "none"):
    bad = [a for a in MARKER_ALIASES.split(",") if a.strip() not in s.ALIASES]
    if bad:
      raise SystemExit(f"M2M_MARKER_ALIASES={MARKER_ALIASES!r}: {MARKER_SET} has no alias set(s) {bad} "
                       f"(it has {sorted(s.ALIASES) or 'none'})")
  return s


def marker_aliases(s):
  """{name: alias map} of the marker set's alias sets a recording may use."""
  if MARKER_ALIASES == "none":
    return {}
  if MARKER_ALIASES == "auto":
    return dict(s.ALIASES)
  return {a.strip(): s.ALIASES[a.strip()] for a in MARKER_ALIASES.split(",")}


def model_profile():
  """The model (M2M_MODEL; a mocap2myo.profile.Profile)."""
  from mocap2myo import profile
  return profile.load(MODEL)


def scale_file(subject, ik_dir=None):
  """<ik_dir or M2M_IK_DIR>/<subject>_scale.json: the subject's segment scale factors."""
  return os.path.join(ik_dir or IK_DIR, f"{subject}_scale.json")


def marker_model(neck=False, subject=None, ik_dir=None, scale=None):
  """ik.MarkerModel of the dataset's model and marker set. With M2M_SCALE=segments (or
  scale="segments") and a subject: the model scaled to that subject (its factors from
  scale_file(subject, ik_dir), written by solve_ik.py); without a subject, the model as it
  is (for its layout)."""
  from mocap2myo import ik
  if (scale or SCALE) == "segments" and subject is not None:
    from mocap2myo import scaling
    f = scale_file(subject, ik_dir)
    if not os.path.exists(f):
      raise SystemExit(f"M2M_SCALE=segments: no scale factors for {subject} ({f}); "
                       "pipeline/solve_ik.py writes them")
    return ik.MarkerModel(model_profile(), marker_set(), neck=neck, scaling=scaling.Scaling.load(f))
  return ik.MarkerModel(model_profile(), marker_set(), neck=neck)


def scale_mode(data):
  """M2M_SCALE an IK file or a subject calibration (npz data) was written with."""
  return str(data["scale_mode"]) if "scale_mode" in data.files else "uniform"


def check_scale(path, data):
  """Stop if an IK file (its npz data) was written with the other M2M_SCALE."""
  mode = scale_mode(data)
  if mode != SCALE:
    raise SystemExit(f"{path}: solved with M2M_SCALE={mode}, not M2M_SCALE={SCALE}")


def calibrated_model(subject):
  """The IK's model of a subject as the tracking solved it: marker_model with the subject's marker offsets
  (<M2M_IK_DIR>/<subject>_offsets.npz) and without the markers its calibration switched off."""
  import numpy as np
  mm = marker_model(neck=NECK, subject=subject)
  cal = np.load(os.path.join(IK_DIR, f"{subject}_offsets.npz"))
  mm.set_offsets(cal["offsets"])
  if "active" in cal.files:
    mm.active &= cal["active"].astype(bool)
    mm.w = np.where(mm.active, mm.w, 0.0)
  return mm


def trial_markers(name, mm):
  """A trial's data markers as the IK sees them (mocap2myo.ik.load_trial with the run's settings): P, rate, scale."""
  from mocap2myo import ik
  return ik.load_trial(os.path.join(NPZ_DIR, f"{name}.npz"), lowpass_hz=LOWPASS_HZ or None, mm=mm,
                       max_gap_s=MAX_GAP_S, gap_fill=GAP_FILL)


def check_calibrated(names):
  """Stop unless every subject of the trials has its calibration (and with M2M_SCALE=segments its scale factors):
  the stages after the IK read them in their worker processes (calibrated_model)."""
  for subject in sorted({subject_of(n) for n in names}):
    need = [os.path.join(IK_DIR, f"{subject}_offsets.npz")] + ([scale_file(subject)] if SCALE == "segments" else [])
    missing = [f for f in need if not os.path.exists(f)]
    if missing:
      raise SystemExit(f"{subject}: no {missing[0]} (pipeline/solve_ik.py writes it)")


def run_marker_model(ik_dir, subject, neck=False):
  """The model an IK run (ik_dir) solved this subject on, whatever M2M_SCALE is now: scaled
  to the subject if that run's calibration says so (validation scripts comparing runs)."""
  import numpy as np
  cal = np.load(os.path.join(ik_dir, f"{subject}_offsets.npz"))
  return marker_model(neck=neck, subject=subject, ik_dir=ik_dir, scale=scale_mode(cal))


# a profile key that is no setting (a typo would otherwise be ignored quietly)
_unknown = sorted(set(_PROFILE) - _USED)
if _unknown:
  raise SystemExit(f"{PROFILE}: unknown setting(s) {[k[4:].lower() for k in _unknown]}; "
                   f"known: {sorted(k[4:].lower() for k in _USED if k.startswith('M2M_'))}")
