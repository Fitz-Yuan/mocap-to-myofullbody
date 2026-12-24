"""Motion clips for training (imitation learning): every trial's IK as clips at a fixed rate, the
quality checks' verdict per clip, and the trials' scenes.

  python pipeline/export_motion.py OUT_DIR [trial ...] [--fps F] [--stem NAME] [--min-s S]

Per trial (the repaired IK with M2M_REPAIR=1, pipeline/repair.py; else the IK): the frames the IK solved,
cut where it lost a limb for LOST_CUT_S or longer (good_frames) and where it did not solve a frame
(with the repair, also where a physical check fails, mocap2myo.quality.check, against the trial's scene);
stretches of at least --min-s seconds (default M2M_EXPORT_MIN_S) are the clips. A trial whose scene could
not be determined (mocap2myo.scenes) gives none. Trials solved in their force plates' frame
(M2M_SCENE_PLATE_FRAME) are checked as level ground and their clips are rotated back to the lab frame
(mocap2myo.scenes.from_plate_frame), where their boxes are, before the quality checks.

Each clip is resampled at --fps (default M2M_EXPORT_FPS: joint angles and the root position linearly,
the root orientation by slerp, at k / fps; resample) and lowered so that its floor is z = 0: the
floor of the trial's scene, else the post-IK stage's floor_m (where the body rests), else the median
height under the still feet (mocap2myo.kinetics.floor_from_soles). Velocities (root_vel, gvs) are
central differences over one frame interval centred on the frame -- the motion resampled at 2 fps the
same way, np.gradient there, every second sample kept (at the clip's ends the half-interval one-sided
difference). Positions are the model's (the subject scaled to the model's size, as the IK solves them).
With the repair, --fps and --min-s must be the repair's (M2M_EXPORT_FPS, M2M_EXPORT_MIN_S).

Quality: every clip is checked as written (mocap2myo.quality: the kinematic criteria on the IK's model with
the float32 arrays and the clip's boxes, the marker criteria from the post-IK stage's marker distances over
the clip's IK frames, left out without them). With the repair (the training-data recipe), a clip failing a
criterion is left out (index.json "dropped"); without it every clip is written with its verdict (a plain
conversion of the IK: unrepaired IK fails many clips, e.g. D3's joint-acceleration limit at 100 Hz).

Writes OUT_DIR/motion_<stem>_<fps>hz.npz: gts [N, bodies, 3] (tracked bodies' positions), gvs
(their velocities), root_pos, root_vel, root_quat (w, x, y, z), motion_num_frames,
length_starts, motion_fps, motion_dt, motion_lengths ((frames - 1) / fps per clip),
tracked_bodies, clip_file; OUT_DIR/initial_poses_<stem>_<fps>hz.npz: qpos_joints [N, nq - 7],
joint_names; OUT_DIR/index.json: per clip the trial, its subject, its IK frames [first, last)
and times, frames, the quality verdict (passed, the failed criteria, the metrics), the trial's
verdict in ik/report.json (PASS / WARN / FAIL) and QA numbers, and the clips left out ("dropped");
OUT_DIR/scenes.json (clips with boxes): {"clips": {clip: {"boxes": [{"pos", "size", "yaw",
"pitch"}]}}} in the clip's frame.
"""

import argparse
import json
import os
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import config  # noqa: E402
from mocap2myo import ik as mk  # noqa: E402
from mocap2myo import postik as pk  # noqa: E402
from mocap2myo import quality as qc  # noqa: E402
from mocap2myo import scenes  # noqa: E402
from mocap2myo.kinematics import foot_bodies  # noqa: E402
from mocap2myo.kinetics import floor_from_soles  # noqa: E402
from tasks.box_lift.body import tracked_bodies  # noqa: E402

LOST_CUT_S = 0.2  # s: a limb lost this long or longer splits the trial


def good_frames(K, ms, rate):
  """Frames to keep: solved, and not inside a lost-limb stretch of LOST_CUT_S or longer: with the post-IK stage's
  keys a stretch lost by a solver failure (ik.LOST_N or more of the limb's markers farther than ik.LOST_DIST in its
  marker_dist, not a range gap; chart-transition frames count), else mocap2myo.ik.limb_lost."""
  E = K["marker_err"]
  ok = ~np.isnan(E).all(1)
  labels = [str(x) for x in K["labels"]]
  if "range_gap" in K.files:
    lost = pk.lost_from(K["marker_dist"], pk.limb_markers(labels, K["active"], ms))
    lost = {k: v & ~K["range_gap"][:, pk.LIMB_NAMES.index(k)] for k, v in lost.items()}
  else:
    lost = mk.limb_lost(E, K["rejected"] if "rejected" in K.files else None, labels, ms)
  for v in lost.values():
    for a, b in qc.runs(v):
      if (b - a) / rate >= LOST_CUT_S:
        ok[a:b] = False
  return ok


def phys_masks(mm, groups, Q, rate, floor, ok, P, scene=None):
  """P1 / P2 / P4 per frame (mocap2myo.quality.check) and the lowest sole / hand / any geom heights, checked on
  each stretch of ok frames (mm: the subject's model with its offsets; scene: mocap2myo.scenes.Support or None).
  The P4 joint test is on the IK's free joints: the equality-coupled ones follow them with gains up to ~1.7
  (knee_angle_beta_rotation1), so a knee at the IK's speed bound legitimately moves them faster."""
  hinge = np.asarray(mm.adr)  # the IK's joints (the coupled ones are functions of them)
  T = len(Q)
  out = {k: np.zeros(T, bool) for k in ("p1", "p2", "p4")}
  for k in ("low_sole", "low_hand", "low_all"):
    out[k] = np.full(T, np.nan)
  for s0, s1 in qc.runs(ok):
    Qs = Q[s0:s1]
    M = np.stack([mm.markers(q) for q in Qs])
    r = qc.check(mm.m, Qs, rate, floor, groups, M, P[s0:s1], list(mm.ms.PELVIS), hinge, scene=scene)
    for k in ("p1", "p2", "p4", "low_sole", "low_hand", "low_all"):
      out[k][s0:s1] = r[k]
  return out


def resample(Q, rate, fps):
  """qpos [T, nq] at rate -> fps: root position and joints linearly, root orientation by slerp."""
  T = len(Q)
  t0 = np.arange(T) / rate
  # every 1/fps up to the last frame; the last time can land 1 ulp past t0[-1] (k / fps vs
  # (T - 1) / rate), which np.interp clamps and Slerp rejects
  t1 = np.minimum(np.arange(int(np.floor(t0[-1] * fps + 1e-6)) + 1) / fps, t0[-1])
  out = np.empty((len(t1), Q.shape[1]))
  for j in [0, 1, 2, *range(7, Q.shape[1])]:
    out[:, j] = np.interp(t1, t0, Q[:, j])
  rot = Rotation.from_quat(Q[:, [4, 5, 6, 3]])
  q = Slerp(t0, rot)(t1).as_quat()
  out[:, 3:7] = q[:, [3, 0, 1, 2]]
  return out


def clip_motion(Q, rate, fps, floor, m=None, bodies=()):
  """IK frames Q [T, nq] (rate) resampled at 2 fps (module docstring), the floor at z = 0: qpos [L2, nq], the
  root velocity [L2, 3] and, with a model m, the positions and velocities of its bodies [L2, n, 3]. The clip
  at fps is every second sample ([::2])."""
  q2 = resample(Q, rate, 2 * fps)
  q2[:, 2] -= floor
  dt2 = 1 / (2 * fps)
  out = dict(qpos=q2, root_vel=np.gradient(q2[:, :3], dt2, axis=0))
  if m is not None:
    d = mujoco.MjData(m)
    G = np.zeros((len(q2), len(bodies), 3))
    for i in range(len(q2)):
      d.qpos[:] = q2[i]
      mujoco.mj_kinematics(m, d)
      G[i] = d.xpos[bodies]
    out.update(body_pos=G, body_vel=np.gradient(G, dt2, axis=0))
  return out


def ik_file(n):
  """The trial's IK result the export reads: the repair stage's (M2M_REPAIR=1) or the IK's."""
  if config.REPAIR:
    rec = os.path.join(config.REPAIR_DIR, f"{n}.json")
    if not os.path.exists(rec):
      raise SystemExit(f"{n}: not repaired yet (M2M_REPAIR=1; mocap2myo run --only repair)")
    f = os.path.join(config.REPAIR_DIR, f"{n}.npz")
    if os.path.exists(f):
      return f
  return os.path.join(config.IK_DIR, f"{n}.npz")


def main():
  ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  ap.add_argument("out_dir")
  ap.add_argument("trials", nargs="*")
  ap.add_argument("--fps", type=float, default=config.EXPORT_FPS)
  ap.add_argument("--stem", default=config.PROFILE_NAME or "motion")
  ap.add_argument("--min-s", type=float, default=config.EXPORT_MIN_S)
  a = ap.parse_intermixed_args()  # the trials may come before or after the options
  if not a.fps > 0:
    raise SystemExit(f"--fps {a.fps}: expected > 0")
  if config.REPAIR and (a.fps, a.min_s) != (config.EXPORT_FPS, config.EXPORT_MIN_S):
    raise SystemExit(f"--fps {a.fps:g} --min-s {a.min_s:g}: the repair previewed the clips at M2M_EXPORT_FPS="
                     f"{config.EXPORT_FPS:g}, M2M_EXPORT_MIN_S={config.EXPORT_MIN_S:g} (set those instead)")
  os.makedirs(a.out_dir, exist_ok=True)
  names = a.trials or config.trials(config.IK_DIR)
  qa_p, rep_p = os.path.join(config.IK_DIR, "qa.json"), os.path.join(config.IK_DIR, "report.json")
  qa = json.load(open(qa_p)) if os.path.exists(qa_p) else {}
  rep = json.load(open(rep_p)) if os.path.exists(rep_p) else {}
  ms = config.marker_set()
  lab = config.SCENE_PLATE_FRAME  # trials solved in the plates' frame: level ground until rotated back
  models = {}
  clips, index, dropped, scenes_out = [], [], [], {}

  def long_enough(r, rate):  # a clip: >= 2 frames and >= --min-s
    return r[1] - r[0] >= 2 and (r[1] - r[0]) / rate >= a.min_s

  for n in names:
    K = np.load(ik_file(n))
    subj = config.subject_of(n)
    if subj not in models:
      mm = config.run_marker_model(config.IK_DIR, subj)
      tb = tracked_bodies(mm.profile, mm.m, partial=True)
      models[subj] = (mm, tb, [mm.m.body(b).id for b in tb], qc.Body(mm.m))
    mm, tb, bid, body = models[subj]
    m, d = mm.m, mm.d
    rate = float(K["rate"])
    Q = K["qpos"].astype(np.float64)
    scn = scenes.read_scene(n, config.SCENE_TABLE)
    if scn is not None and scn["fail"]:
      print(f"{n}: {len(Q) / rate:.1f} s, no scene ({scn['fail']}), 0 clips", flush=True)
      continue
    ok = good_frames(K, ms, rate)
    if not any(long_enough(r, rate) for r in qc.runs(ok)):  # no clip: no floor needed
      print(f"{n}: {len(Q) / rate:.1f} s, no usable stretch >= {a.min_s} s, 0 clips", flush=True)
      continue
    if scn is not None and not lab and scn["floor_m"] is not None:  # the scene's measured floor
      floor = scn["floor_m"]
    elif "floor_m" in K.files:  # the post-IK stage's: where the body rests
      floor = float(K["floor_m"])
    elif scn is not None:
      raise SystemExit(f"{n}: a scene's boxes stand on the post-IK stage's floor_m (M2M_POST=1)")
    else:  # the floor under the still feet, over the whole trial (model units)
      sole = np.zeros((len(Q), len(mm.fp_kind), 3))
      for t in np.flatnonzero(ok):
        d.qpos[:] = Q[t]
        mujoco.mj_kinematics(m, d)
        sole[t] = mm.foot_points()
      feet = [np.array([i for i, k in enumerate(mm.fp_kind) if k[0] == s]) for s in "lr"]
      floor = float(np.median(floor_from_soles(sole[ok], feet, rate)))
    boxes = np.zeros((0, 8)) if scn is None else scn["boxes"]
    if config.REPAIR:  # cut the frames failing P1 / P2 / P4 (mocap2myo.quality.check), as the repair did
      mm.set_offsets(np.load(os.path.join(config.IK_DIR, f"{subj}_offsets.npz"))["offsets"])
      ph = phys_masks(mm, qc.geom_groups(mm.m, foot_bodies(mm.profile)), Q, rate, floor, ok,
                      config.trial_markers(n, mm)[0], scenes.Support(boxes, floor) if len(boxes) and not lab else None)
      ok &= ~(ph["p1"] | ph["p2"] | ph["p4"])
      if not any(long_enough(r, rate) for r in qc.runs(ok)):
        print(f"{n}: {len(Q) / rate:.1f} s, no usable stretch >= {a.min_s} s after the physical checks, 0 clips",
              flush=True)
        continue
    boxes32 = np.asarray(boxes, np.float32).astype(np.float64)  # the precision a training set holds
    D = K["marker_dist"] if "marker_dist" in K.files else None
    if lab:  # the rotation back to the lab frame (mocap2myo.scenes.from_plate_frame)
      mkz = np.load(os.path.join(config.NPZ_DIR, f"{n}.npz"))
      if "plate_frame_R" not in mkz.files:
        raise SystemExit(f"{n}: its markers are not in the plates' frame (M2M_SCENE_PLATE_FRAME=1 in the markers "
                         "stage)")
    kept = 0
    for c, (s0, s1) in enumerate(qc.runs(ok)):
      if not long_enough((s0, s1), rate):
        continue
      cm = clip_motion(Q[s0:s1], rate, a.fps, floor, m, bid)
      q = cm["qpos"]
      arr = dict(gts=cm["body_pos"], gvs=cm["body_vel"], root_pos=q[:, :3], root_vel=cm["root_vel"],
                 root_quat=q[:, 3:7], qpos_joints=q[:, 7:])
      arr = {k: v.astype(np.float32) for k, v in arr.items()}
      if lab:  # rotated as written (float32), with the floor as the index records it (0.1 mm)
        arr = scenes.from_plate_frame(arr, mkz["plate_frame_R"], mkz["plate_frame_c"], float(K["scale"]),
                                      round(floor, 4))
      arr = {k: v[::2] for k, v in arr.items()}
      q = q[::2]
      met, _ = qc.clip_checks(body, arr["root_pos"], arr["root_quat"], arr["qpos_joints"], a.fps, boxes32)
      if D is not None:
        met.update(qc.marker_metrics(D, K["labels"], K["active"], K["range_gap"], K["chart_transition"], rate,
                                     s0, s1, ms))
      fail = qc.failed(met, a.min_s)
      row = dict(file=f"{n}_c{c + 1}", trial=n, subject=subj, ik_first=int(s0), ik_last=int(s1),
                 start_s=round(s0 / rate, 3), end_s=round(s1 / rate, 3), frames=len(q),
                 seconds=round((len(q) - 1) / a.fps, 2), floor_m=round(floor, 4),
                 quality=dict(passed=not fail, failed=fail, marker_criteria=D is not None,
                              metrics={k: None if isinstance(v, float) and np.isnan(v) else v for k, v in met.items()}),
                 trial_verdict=rep.get(n, {}).get("verdict", "-"),
                 **{k: qa[n][k] for k in ("marker_err_body_mm", "limb_lost_s") if k in qa.get(n, {})})
      if fail and config.REPAIR:
        dropped.append(row)
        continue
      row["clip"] = len(index)
      index.append(row)
      clips.append(arr)
      kept += 1
      if len(boxes):
        scenes_out[row["file"]] = dict(boxes=[dict(pos=b[0:3].tolist(), size=b[3:6].tolist(), yaw=float(b[6]),
                                                   pitch=float(b[7])) for b in np.asarray(boxes, float)])
    usable = sum((b - a_) for a_, b in qc.runs(ok)) / rate
    left = sum(1 for x in dropped if x["trial"] == n)
    print(f"{n}: {len(Q) / rate:.1f} s, {usable:.1f} s usable, {kept} clips"
          + (f" ({left} failing the quality checks left out)" if left else ""), flush=True)
  if not clips:
    raise SystemExit("no clip long enough" + (" and passing the quality checks" if dropped else ""))
  fps = a.fps
  nfr = np.array([len(c["root_pos"]) for c in clips])
  tag = f"{a.stem}_{fps:g}hz"
  m0 = next(iter(models.values()))[0].m
  cat = lambda k: np.concatenate([c[k] for c in clips])  # noqa: E731
  np.savez(os.path.join(a.out_dir, f"motion_{tag}.npz"),
           gts=cat("gts"), gvs=cat("gvs"), root_pos=cat("root_pos"), root_vel=cat("root_vel"),
           root_quat=cat("root_quat"), motion_num_frames=nfr.astype(np.int64),
           length_starts=np.r_[0, np.cumsum(nfr)[:-1]].astype(np.int64),
           motion_fps=np.full(len(nfr), fps, np.float32), motion_dt=np.full(len(nfr), 1 / fps, np.float32),
           motion_lengths=((nfr - 1) / fps).astype(np.float32),
           tracked_bodies=np.array(next(iter(models.values()))[1]),
           clip_file=np.array([x["file"] for x in index]))
  np.savez(os.path.join(a.out_dir, f"initial_poses_{tag}.npz"), qpos_joints=cat("qpos_joints"),
           joint_names=np.array([m0.joint(j).name for j in range(1, m0.njnt)]))
  if scenes_out:
    json.dump(dict(clips=scenes_out), open(os.path.join(a.out_dir, "scenes.json"), "w"), indent=1)
  json.dump(dict(fps=fps, min_s=a.min_s, model=config.MODEL, repaired=config.REPAIR, clips=index, dropped=dropped),
            open(os.path.join(a.out_dir, "index.json"), "w"), indent=1)
  print(f"{len(clips)} clips, {nfr.sum() / fps:.1f} s at {fps:g} Hz -> {a.out_dir}/motion_{tag}.npz"
        + (f"; {len(dropped)} clips failing the quality checks left out" if dropped else ""))


if __name__ == "__main__":
  main()
