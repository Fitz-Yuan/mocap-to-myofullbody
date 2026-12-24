"""Marker IK of every trial onto the model: subject calibration, then per-frame IK.

The model is M2M_MODEL (mocap2myo/profiles/, default MyoFullBody), the markers the
dataset's marker set (M2M_MARKER_SET, mocap2myo/markersets/).

Input: <M2M_NPZ_DIR>/<trial>.npz (prepare_markers.py), and with M2M_STATIC=1 the
  static standing trials <M2M_NPZ_DIR>/static/<subject>.npz.
Stage A (per subject): marker-offset calibration (mocap2myo.ik.calibrate) on frames
  drawn from all of the subject's trials -- 40 frames, because one trial mixes
  stooping, walking, turning and overhead reaching. With M2M_SCALE=segments, first
  the subject's segment scale factors (mocap2myo.scaling.measure, from the static
  trial, else quiet standing): <subject>_scale.json; the calibration and the IK then
  run on the model scaled to the subject, and <subject>_model.xml is that model (MJCF,
  with the subject's markers as sites mk_<label>).
Stage B (per trial): per-frame IK with the contact terms (floor, stance sole
  lock, joint speed limit), mocap2myo.ik.ik_trial(contact=True).
Output: <M2M_IK_DIR>/<subject>_offsets.npz, <trial>.npz with
  qpos [T, nq] (scaled-subject frame: markers x scale, model not scaled; with
  M2M_SCALE=segments the subject's own frame, scale 1, on the subject's model),
  marker_err [T, n] (m; NaN = marker missing or rejected), unsolved_frames [T] bool
  (frames the IK did not solve: before the first frame with all its pelvis markers,
  or no marker at all; their qpos repeats a solved pose and marker_err is all NaN),
  unsolved (their count), scale, rate, labels, joint_names, model (the model file),
  model_profile, marker_set and the settings; with M2M_NECK=1 also neck_qpos [T, 3] and
  neck_joints; with M2M_SCALE=segments also scale_mode ("segments", as in the offsets).
Settings (env): see the IK section of config.py.

  python pipeline/solve_ik.py [--calib-only] [trial ...]
M2M_IK_FRAMES=a:b restricts stage B to a frame range (pilot / timing).
"""

import multiprocessing as mp
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from pipeline import config  # noqa: E402

NPZ = config.NPZ_DIR
OUT = config.IK_DIR
OUTLIER = config.OUTLIER
TRACK_OUTLIER = config.TRACK_OUTLIER
ROOT_INIT = config.ROOT_INIT
MTP_PRIOR = config.MTP_PRIOR
ANCHOR_CENTROID = config.ANCHOR_CENTROID
PELVIS_GAP = config.PELVIS_GAP
ROBUST = config.ROBUST
LOWPASS_HZ = config.LOWPASS_HZ
STATIC = config.STATIC
STATIC_SHARE = config.STATIC_SHARE
STATIC_W = config.STATIC_W
STATIC_MARKERS = config.STATIC_MARKERS
FOOT_CAP = config.FOOT_CAP
MARKER_CAP = config.MARKER_CAP
FLAT_W = config.FLAT_W
MID_STANCE = config.CALIB_MID_STANCE
# Stage B on the GPU (mocap2myo/ik_gpu.py, needs torch with CUDA and warp): "gpu" solves
# the same per-frame problem with the same frame-to-frame recursion, the frames of all
# trials in parallel in one batch. The subject calibration (stage A) and each trial's
# first frame stay on the CPU (worker processes). Default "cpu". (Read here for now;
# its place is config.py's IK section.)
IK_DEVICE = os.environ.get("M2M_IK_DEVICE", "cpu")
if IK_DEVICE not in ("cpu", "gpu"):
  raise SystemExit(f"M2M_IK_DEVICE={IK_DEVICE!r}: expected one of cpu, gpu")


# Standing frames are calibrated with flat feet (ik.calibrate `stand`): the
# TOE marker sits on the shoe's toe box, which otherwise tilts the model foot
# toes-up.
# Placement varies most for wand / mid-segment markers, the trunk markers (placed
# around other equipment on the back and abdomen) and the head markers (on a band):
# a 6 cm cap for every marker pinned them, so
# these may move up to 15 cm ("loose" in the marker set), foot markers (on footwear,
# TOE on the toe box; "foot") FOOT_CAP (M2M_FOOT_CAP, 10 cm), the others MARKER_CAP
# (M2M_MARKER_CAP, 6 cm).


def max_shift(ms):
  """Calibration cap per marker (m) from the marker set's groups."""
  return np.where(ms.LOOSE, 0.15, np.where(ms.FOOT, FOOT_CAP, MARKER_CAP))


def standing_frames(loaded, ms, per_trial=12, seed=0, min_s=0.3, mid_stance=False):
  """Flat-foot frames: all four sole markers (both heels and toes) slow and on
  the floor (ik.sole_stance) for >= min_s -- standing, turning on the spot,
  lifting. The whole body need not be still (quiet standing can be short in a task,
  and a pelvis-speed test missed it entirely in some subjects).
  mid_stance: if there are none, the frames where one foot's heel and toe are slow
  and on the floor for >= min_s (the stance foot is flat in mid-stance of walking),
  flat for that foot only -- for a subject with no static trial and no standing,
  whose foot markers' height on the foot is fixed by nothing else (an ankle offset
  of ~16 deg on a Motive Baseline recording with two markers per foot). Returns
  (frames, sides) or None."""
  from mocap2myo import ik as mk
  rng = np.random.default_rng(seed)
  out, sides = [], []
  for P, rate in loaded:
    ok = np.all(list(mk.sole_stance(P, rate, ms=ms).values()), 0)
    k = int(min_s * rate)
    ok = np.convolve(ok, np.ones(k), "same") >= k  # inside >= min_s runs
    idx = np.flatnonzero(ok)
    if len(idx):
      out += [P[i] for i in rng.choice(idx, min(per_trial, len(idx)), replace=False)]
      sides += ["lr"] * min(per_trial, len(idx))
  if not out and mid_stance:
    for P, rate in loaded:
      st = mk.sole_stance(P, rate, ms=ms)
      k = int(min_s * rate)
      for sd in "lr":
        ok = np.convolve(st[(sd, "heel")] & st[(sd, "toe")], np.ones(k), "same") >= k
        idx = np.flatnonzero(ok)
        if len(idx):
          n = min(per_trial // 2, len(idx))
          out += [P[i] for i in rng.choice(idx, n, replace=False)]
          sides += [sd] * n
    print(f"  flat-foot calibration frames: {len(out)} (one foot flat in mid-stance: no standing)", flush=True)
  else:
    print(f"  flat-foot calibration frames: {len(out)}", flush=True)
  return (np.array(out), sides) if out else None


STATIC_SOURCE = {}  # subject -> where static_frames took its frames from


def static_frames(subj, loaded, mm, n=10):
  """[n, n_markers, 3] quietest frames of the subject's static trial (scaled like
  the trials), else quiet upright standing frames from its trials."""
  from mocap2myo import ik as mk
  f = os.path.join(NPZ, "static", f"{subj}.npz")
  if os.path.exists(f):
    P, _, _ = mk.load_trial(f, lowpass_hz=LOWPASS_HZ or None, mm=mm,
                            max_gap_s=config.MAX_GAP_S, gap_fill=config.GAP_FILL)
    sp = np.r_[np.inf, np.nanmax(np.linalg.norm(np.diff(P, axis=0), axis=-1), 1)]
    idx = np.sort(np.argsort(sp)[:max(5 * n, 50)])
    src = "static trial"
  else:
    cand = [(P, np.flatnonzero(mk.standing(P, rate, ms=mm.ms))) for P, rate in loaded]
    P = np.concatenate([P[i] for P, i in cand])
    idx = np.arange(len(P))
    src = "quiet standing in the trials (no static trial)"
  out = P[idx[:: max(1, len(idx) // n)][:n]]
  unknown = [l for l in config.STATIC_EXCLUDE if l not in mm.ms.LABELS]
  if unknown:
    print(f"  ! M2M_STATIC_EXCLUDE: {unknown} not in the marker set {mm.ms.key}", flush=True)
  gone = [l for l in mm.ms.LABELS if l in config.STATIC_EXCLUDE]
  if gone and src == "static trial":  # not the trials' markers (M2M_STATIC_EXCLUDE)
    out = out.copy()
    out[:, [mm.ms.LABELS.index(l) for l in gone]] = np.nan
    src += f" without {', '.join(gone)}"
  STATIC_SOURCE[subj] = src
  print(f"  {subj} static frames: {len(out)} from {src}", flush=True)
  if not len(out):
    print(f"  ! {subj}: no static trial and no quiet standing in the trials: the calibration has no "
          "standing pose, so the joint angles may be offset (record a few seconds of standing still)", flush=True)
  return out


# M2M_STATIC_POSE=c3d: the angles taken from the static trial's model outputs, as
# profile [angles] name -> (C3D point without the side letter, axis). Hip and knee flexion only: both
# Plug-in-Gait and the model define them by the joint centres, so their zeros agree. Plug-in-Gait's ankle
# zero is its foot axis, heel marker to toe marker (it moves with where they sit), and its frontal and
# transverse angles carry its hip-centre regression and knee-axis errors: those joints stay neutral.
STATIC_POSE_C3D = {"hip_flex": ("HipAngles", 0), "knee_flex": ("KneeAngles", 0)}


def static_pose(subj, mm):
  """M2M_STATIC_POSE=c3d: {joint: qpos (rad)} of the subject's standing pose from its static
  trial's model outputs (the median over the trial; the profile's [angles] give the joints and
  signs), or None (neutral: the setting is "neutral", or the static trial has no such outputs)."""
  if config.STATIC_POSE != "c3d":
    return None
  from mocap2myo.readers import strip_prefix
  f = os.path.join(config.CACHE_DIR, "static", f"{config.static_name(subj)}.npz")
  z = np.load(f) if os.path.exists(f) else None
  out = {}
  if z is not None and "other_labels" in z.files:
    labels = [strip_prefix(str(l)) for l in z["other_labels"]]
    units = [str(u).strip().lower() for u in z["other_units"]] if "other_units" in z.files else []
    for side, S in (("l", "L"), ("r", "R")):
      for name, (lab, ax) in STATIC_POSE_C3D.items():
        a = mm.profile.angle(f"{name}_{side}")
        if a is None or a[0] not in mm.static_neutral or f"{S}{lab}" not in labels:
          continue
        k = labels.index(f"{S}{lab}")
        v = z["other_data"][:, k, ax].astype(np.float64)
        v = v[np.isfinite(v) & (v != 0)]
        if len(v) < 5:
          continue
        rad = k < len(units) and units[k].startswith("rad")
        out[a[0]] = a[1] * float(np.median(v) if rad else np.radians(np.median(v)))
  if not out:
    print(f"  ! {subj}: M2M_STATIC_POSE=c3d but its static trial has no joint angles: "
          "calibrated on the neutral standing pose", flush=True)
    return None
  print(f"  {subj} static pose from the C3D: "
        + ", ".join(f"{j} {np.degrees(q):+.1f}" for j, q in sorted(out.items())), flush=True)
  return out


def scale_subject(subj, mm0):
  """M2M_SCALE=segments: the subject's scale factors (mocap2myo.scaling) from its static
  frames (static_frames, here in the subject's own size), and the scaled model."""
  from mocap2myo import ik as mk
  from mocap2myo import landmarks
  from mocap2myo import scaling
  loaded = [mk.load_trial(os.path.join(NPZ, f"{t}.npz"), lowpass_hz=LOWPASS_HZ or None, mm=mm0,
                          max_gap_s=config.MAX_GAP_S, gap_fill=config.GAP_FILL)
            for t in config.trials(NPZ) if config.subject_of(t) == subj]
  s = loaded[0][2]  # model height / subject height: the frames back to the subject's size
  P = static_frames(subj, [(P, rate) for P, rate, _ in loaded], mm0) / s
  data = scaling.measure(mm0, P, mm0.model_height / s, keep_uniform=config.SCALE_UNIFORM)
  data["source"] = ("static trial" if os.path.exists(os.path.join(NPZ, "static", f"{subj}.npz"))
                    else "quiet standing in the trials")
  sc = scaling.Scaling(data)
  mm = mk.MarkerModel(mm0.profile, mm0.ms, neck=config.NECK, scaling=sc)
  h = landmarks.compute(mm.profile, m=mm.m).model_height
  data["scaled_model_height_m"] = None if h is None else round(float(h), 4)
  sc.save(config.scale_file(subj))
  print(f"  {subj} scale factors (lateral, anterior, superior): "
        + ", ".join(f"{g} {np.round(f, 3).tolist() if len(set(f)) > 1 else round(f[0], 3)}"
                    for g, f in data["factors"].items())
        + f"; uniform {data['uniform']:.3f}; scaled model height {data['scaled_model_height_m']} m "
        f"(subject {data['height_m']:.3f} m)", flush=True)
  return mm


# Upright calibration trials (M2M_CALIB_UPRIGHT with M2M_CALIB_MAX_TRIALS): the offsets are fitted on
# standing frames, so a random subset dominated by crawling, kneeling or sitting trials (knees on the floor)
# misplaced the leg markers and raised that subject's error in every trial. A trial is upright when the hip
# markers are above 0.45 x the subject's height in >= 80 % of its frames. The random subset is kept when it
# is all upright; otherwise the subset is drawn again (same seed) from the upright trials, topped up, when
# there are too few, by the trials with the highest knees (10th percentile of the knee height).
UPRIGHT_HIP, UPRIGHT_SHARE = 0.45, 0.8
UPRIGHT_MARKERS = ("R_hip", "L_hip", "R_knee_lat", "L_knee_lat")  # posture(): the soma_bvh marker set's


def posture(name):
  """(upright share, 10th-percentile knee height / height) of a trial, from its marker file."""
  z = np.load(os.path.join(NPZ, f"{name}.npz"), allow_pickle=True)
  L, M, h = list(z["marker_labels"]), z["markers"], float(z["height_m"])
  hip = np.nanmean(M[:, [L.index("R_hip"), L.index("L_hip")], 2], 1) / h
  knee = np.nanmean(M[:, [L.index("R_knee_lat"), L.index("L_knee_lat")], 2], 1) / h
  return float(np.mean(hip > UPRIGHT_HIP)), float(np.nanpercentile(knee, 10))


def upright_pick(names, picked, n):
  """The calibration subset of n trials of names (picked: the random subset), upright trials first."""
  pos = {t: posture(t) for t in names}
  if all(pos[t][0] >= UPRIGHT_SHARE for t in picked):
    return picked
  up = [t for t in names if pos[t][0] >= UPRIGHT_SHARE]
  if len(up) >= n:
    return [up[i] for i in sorted(np.random.default_rng(0).choice(len(up), n, replace=False))]
  rest = sorted((t for t in names if t not in up), key=lambda t: (-pos[t][0], -pos[t][1]))
  return sorted(up + rest[:n - len(up)])


def calib_list():
  """{subject: its calibration trials, in name order} of the M2M_CALIB_TRIALS file ({} without one)."""
  from mocap2myo.study import read_names
  out = {}
  for t in sorted(read_names(config.CALIB_TRIALS)) if config.CALIB_TRIALS else []:
    out.setdefault(config.subject_of(t), []).append(t)
  return out


def calib(subj):
  from mocap2myo import ik as mk
  f = os.path.join(OUT, f"{subj}_offsets.npz")
  if os.path.exists(f):
    z = np.load(f)
    config.check_scale(f, z)
    now = dict(static_pose=config.STATIC_POSE, static_exclude=",".join(config.STATIC_EXCLUDE),
               marker_cap=config.MARKER_CAP)
    was = dict(static_pose=str(z["static_pose"]) if "static_pose" in z.files else "neutral",
               static_exclude=str(z["static_exclude"]) if "static_exclude" in z.files else "",
               marker_cap=float(z["marker_cap"]) if "marker_cap" in z.files else 0.06)
    if now != was:
      raise SystemExit(f"{f}: calibrated with {was}, the settings now are {now}: delete it to calibrate again")
    return subj, "cached"
  mm = config.marker_model(neck=config.NECK)
  if config.SCALE == "segments":
    mm = (config.marker_model(neck=config.NECK, subject=subj)
          if os.path.exists(config.scale_file(subj)) else scale_subject(subj, mm))
  names = [t for t in config.trials(NPZ) if config.subject_of(t) == subj]
  listed = calib_list().get(subj)
  if listed:  # the subject's calibration trials named by M2M_CALIB_TRIALS (all in NPZ: main)
    names = listed
    print(f"  {subj}: calibrating on its {len(names)} trials in M2M_CALIB_TRIALS", flush=True)
  elif config.CALIB_MAX_TRIALS and len(names) > config.CALIB_MAX_TRIALS:
    keep = np.random.default_rng(0).choice(len(names), config.CALIB_MAX_TRIALS, replace=False)
    picked = [names[i] for i in sorted(keep)]
    if config.CALIB_UPRIGHT:
      picked = upright_pick(names, picked, config.CALIB_MAX_TRIALS)
    names = picked
    print(f"  {subj}: calibrating on {len(names)} of its trials (M2M_CALIB_MAX_TRIALS)", flush=True)
  loaded = [mk.load_trial(os.path.join(NPZ, f"{t}.npz"), lowpass_hz=LOWPASS_HZ or None, mm=mm,
                          max_gap_s=config.MAX_GAP_S, gap_fill=config.GAP_FILL)[:2]
            for t in names]
  trials = [P for P, _ in loaded]
  static = static_frames(subj, loaded, mm) if STATIC else None
  stand = standing_frames(loaded, mm.ms, mid_stance=MID_STANCE and (static is None or not len(static)))
  # the measured standing pose belongs to the static trial: not without it
  pose = static_pose(subj, mm) if STATIC_SOURCE.get(subj, "").startswith("static trial") else None
  off = mk.calibrate(mm, trials, n_frames=40, iters=8, max_shift=max_shift(mm.ms),
                     outlier=OUTLIER, stand=stand, flat=FLAT_W,
                     static=static, static_pose=pose,
                     static_share=STATIC_SHARE, static_w=STATIC_W,
                     static_segments={"legs": mk.STATIC_SEGMENTS_LEGS,
                                      "legs_only": mk.STATIC_SEGMENTS_LEGS_ONLY}.get(STATIC_MARKERS))
  # no robust loss here: in the offset fit it let the pose ignore a misfitting
  # marker, then moved that marker's offset to where it was (the offsets drifted and
  # the tracking error grew); robust is for tracking only
  extra = {}
  if config.SCALE == "segments":
    from mocap2myo import scaling
    from pipeline.kinetics import model_mass
    extra["scale_mode"] = config.SCALE
    scaling.write_mjcf(mm.profile, mm.scaling, os.path.join(OUT, f"{subj}_model.xml"),
                       markers=(mm.ms, off, mm.active), mass_of=model_mass(subj, mm.profile))
  np.savez(f[:-4] + ".part.npz", offsets=off, labels=np.array(mm.ms.LABELS), static=STATIC,
           static_frames=-1 if static is None else len(static),
           static_source="static trial" if os.path.exists(os.path.join(NPZ, "static", f"{subj}.npz")) else "trials",
           static_share=STATIC_SHARE, static_w=STATIC_W, static_markers=STATIC_MARKERS,
           static_pose=config.STATIC_POSE, static_exclude=",".join(config.STATIC_EXCLUDE),
           marker_cap=config.MARKER_CAP, static_pose_joints=np.array(sorted(pose or {}), dtype=str),
           static_pose_q=np.array([pose[j] for j in sorted(pose or {})], dtype=float),
           neck=config.NECK, model_profile=mm.profile.name, marker_set=mm.ms.key,
           active=mm.active, calib_trials=np.array(names), calib_upright=config.CALIB_UPRIGHT, **extra)
  os.replace(f[:-4] + ".part.npz", f)
  return subj, "done"


def load(name):
  """Stage B input of one trial: the marker model with its subject's offsets and active
  markers, the markers (frame range M2M_IK_FRAMES), rate, scale and the output file; None
  if that file exists."""
  rng = config.IK_FRAMES
  f = os.path.join(OUT, f"{name}{'_' + rng.replace(':', '-') if rng else ''}.npz")
  if os.path.exists(f):
    return None
  calf = os.path.join(OUT, f"{config.subject_of(name)}_offsets.npz")
  cal = np.load(calf)
  mm = config.calibrated_model(config.subject_of(name))
  if "model_profile" in cal.files and str(cal["model_profile"]) != mm.profile.name:
    raise SystemExit(f"{name}: the subject's calibration is for {cal['model_profile']}, "
                     f"not M2M_MODEL={mm.profile.name}")
  config.check_scale(calf, cal)
  P, rate, s = config.trial_markers(name, mm)
  if rng:
    a, b = (int(x) for x in rng.split(":"))
    P = P[a:b]
  return dict(name=name, f=f, mm=mm, P=P, rate=rate, s=s)


def track_args():
  """The tracking IK's settings (ik.ik_trial's keyword arguments; the GPU takes the same).
  5 cm outlier rejection: label swaps (a marker jumping onto another one) and a
  differently placed marker."""
  return dict(contact=True, outlier=TRACK_OUTLIER or None, mtp_prior=MTP_PRIOR,
              anchor_centroid=ANCHOR_CENTROID, pelvis_gap=PELVIS_GAP, robust=ROBUST or None,
              root_init=ROOT_INIT, smooth=config.IK_SMOOTH, ankle_smooth=config.IK_ANKLE_SMOOTH,
              recover=config.IK_RECOVER, recover_dist=config.IK_RECOVER_DIST,
              chart_switch=config.IK_CHART_SWITCH, floor=config.IK_FLOOR)


def save(t, mm, active, Q, E, device="cpu", recover=None):
  """Write one trial's IK (t from load(); mm its model, active its active markers)."""
  from mocap2myo import ik as mk
  P, f, rng = t["P"], t["f"], config.IK_FRAMES
  tmp = f[:-4] + ".part.npz"
  Q, neck = mm.split_qpos(Q)  # the plain model's layout; the neck angles apart
  extra = dict(neck_qpos=neck.astype(np.float32), neck_joints=np.array(mk.NECK)) if mm.neck else {}
  if device == "gpu":
    extra["ik_device"] = "gpu"
  if config.SCALE == "segments":
    extra["scale_mode"] = config.SCALE
  if config.IK_CHART_SWITCH:
    extra["chart_switch"] = True
  if config.IK_FLOOR != "first":
    extra["floor_mode"] = config.IK_FLOOR
  solved = ~np.isnan(E).all(1)  # ik_trial leaves the error of unsolved frames all NaN
  rejected = np.isnan(E) & ~np.isnan(P[..., 0]) & solved[:, None] & active
  np.savez_compressed(tmp, qpos=Q.astype(np.float32), marker_err=E.astype(np.float32),
                      rejected=rejected, outlier=TRACK_OUTLIER, mtp_prior=MTP_PRIOR,
                      anchor_centroid=ANCHOR_CENTROID, pelvis_gap=PELVIS_GAP,
                      robust=ROBUST, robust_pelvis=False, root_init=ROOT_INIT,
                      lowpass_hz=LOWPASS_HZ, recover=config.IK_RECOVER if recover is None else recover,
                      recover_dist=config.IK_RECOVER_DIST,
                      unsolved=int((~solved).sum()), unsolved_frames=~solved,
                      scale=t["s"], rate=t["rate"], labels=np.array(mm.ms.LABELS),
                      frame0=int(rng.split(":")[0]) if rng else 0,
                      model=str(mm.profile.xml), model_profile=mm.profile.name,
                      marker_set=mm.ms.key, active=active,
                      joint_names=np.array([mm.m.joint(j).name for j in range(mm.m.njnt)
                                            if mm.m.joint(j).name not in mk.NECK]), **extra)
  os.replace(tmp, f)
  return (f"median err {1e3 * np.nanmedian(E):.1f} mm, rejected "
          f"{rejected.mean():.4f}, unsolved {int((~solved).sum())}")


def ik(name):
  """Stage B of one trial on the CPU (load, ik.ik_trial, save)."""
  from mocap2myo import ik as mk
  t0 = time.time()
  t = load(name)
  if t is None:
    return name, "cached", 0.0
  mm = t["mm"]
  Q, E = mk.ik_trial(mm, t["P"], rate=t["rate"], **track_args(),
                     progress=lambda k, T: print(f"  {name}: {round(100 * k / T)} % of {T} frames, "
                                                 f"{time.time() - t0:.0f} s", flush=True))
  return name, save(t, mm, mm.active, Q, E), time.time() - t0


def load_gpu(name):
  """load() in a worker process for the GPU path, with the trial's first solved frame (the
  first with all pelvis markers) solved there as ik_trial does (ik.first_frame); the marker
  model stays behind (its offsets and active markers come along)."""
  from mocap2myo import ik as mk
  t = load(name)
  if t is None:
    return name, None
  mm, P = t.pop("mm"), t["P"]
  ok = np.flatnonzero(~np.isnan(P[:, mm.ms.PELVIS]).any((1, 2)))
  a = track_args()
  t.update(offsets=mm.m.site_pos[mm.sid].copy(), active=mm.active.copy(),
           first=mk.first_frame(mm, P[ok[0]], outlier=a["outlier"], mtp_prior=a["mtp_prior"],
                                robust=a["robust"]) if len(ok) else None)
  return name, t


def ik_gpu(names, ctx, workers):
  """Stage B on the GPU: every trial in one batch (mocap2myo.ik_gpu.ik_trials_gpu), the
  inputs and first frames prepared in worker processes."""
  from mocap2myo.ik_gpu import ik_trials_gpu
  t0 = time.time()
  with ctx.Pool(min(len(names), workers)) as pool:
    loaded = pool.map(load_gpu, names)
  todo = [(n, t) for n, t in loaded if t is not None]
  for n, t in loaded:
    if t is None:
      print("ik", n, "cached", flush=True)
  if not todo:
    return
  t1 = time.time()
  print(f"ik: {len(todo)} trials loaded ({t1 - t0:.0f}s); solving on the GPU", flush=True)
  mm = config.marker_model(neck=config.NECK)
  st = {}
  args = track_args()
  if config.IK_GPU_RECOVER:  # the GPU's own recovery (mocap2myo.ik_gpu.ik_trials_gpu)
    args["recover"] = True
  elif args["recover"]:
    if config.IK_RECOVER_GIVEN:
      raise SystemExit("M2M_IK_RECOVER=1: that is the CPU IK's tracking-loss recovery (M2M_IK_DEVICE=cpu); "
                       "the GPU IK has its own, M2M_IK_GPU_RECOVER=1")
    print("ik: the GPU IK runs without a tracking-loss recovery (M2M_IK_GPU_RECOVER=1 turns its own on); "
          "limbs it loses are flagged by the QA (limb_lost_s)", flush=True)
    args["recover"] = False
  out = ik_trials_gpu(mm, [t["P"] for _, t in todo], rate=[t["rate"] for _, t in todo],
                      offsets=[t["offsets"] for _, t in todo], active=[t["active"] for _, t in todo],
                      first=[t["first"] for _, t in todo], stats=st, **args)
  for (n, t), (Q, E) in zip(todo, out):
    print("ik", n, save(t, mm, t["active"], Q, E, device="gpu", recover=bool(args["recover"])), flush=True)
  print(f"ik: GPU {time.time() - t1:.0f}s for {sum(len(t['P']) for _, t in todo)} frames "
        f"({st['passes']} passes), {time.time() - t0:.0f}s in all"
        + (f", {st['chart_switches']} shoulder chart switches" if "chart_switches" in st else "")
        + (f", recovery tried {st['recover_tried']} kept {st['recover_kept']}" if "recover_tried" in st else ""),
        flush=True)


def main():
  config.usage(__doc__)
  # --calib-only: the subject calibrations (<subject>_offsets.npz in OUT) without
  # the IK, to check them before a full run
  calib_only = "--calib-only" in sys.argv
  args = [a for a in sys.argv[1:] if a != "--calib-only"]
  os.makedirs(OUT, exist_ok=True)
  names = args or config.trials(NPZ)
  subjects = sorted({config.subject_of(n) for n in names})
  todo = [s for s in subjects if not os.path.exists(os.path.join(OUT, f"{s}_offsets.npz"))]  # to calibrate
  have, listed = set(config.trials(NPZ)), calib_list()
  missing = [t for s in todo for t in listed.get(s, []) if t not in have]
  if missing:
    raise SystemExit(f"M2M_CALIB_TRIALS: calibration trials not in {NPZ}: {missing[:3]}")
  lacking = [x for x in UPRIGHT_MARKERS if x not in config.marker_set().LABELS]
  if config.CALIB_UPRIGHT and config.CALIB_MAX_TRIALS and todo and lacking:
    raise SystemExit(f"M2M_CALIB_UPRIGHT: the posture test needs the markers {lacking} (hip joint centres and "
                     "lateral knees, as in the soma_bvh marker set)")
  ctx = mp.get_context("spawn")
  workers = config.workers()  # ~1-2 GB each
  with ctx.Pool(min(len(subjects), workers)) as pool:
    for r in pool.imap_unordered(calib, subjects):
      print("calib", *r, flush=True)
  if calib_only:
    return
  if IK_DEVICE == "gpu":  # every trial in one batch on the GPU
    if config.SCALE == "segments":  # each subject's own scaled model: one batch per subject
      for subj in subjects:
        ik_gpu([n for n in names if config.subject_of(n) == subj], ctx, workers)
    else:
      ik_gpu(names, ctx, workers)
    return
  with ctx.Pool(min(len(names), workers)) as pool:
    for name, msg, dt in pool.imap_unordered(ik, names):
      print("ik", name, msg, f"{dt:.0f}s", flush=True)


if __name__ == "__main__":
  main()
