"""Post-IK stage (M2M_POST=1, after the IK): mocap2myo.postik on every IK result of the run.

  python pipeline/ik_post.py [trial ...]

Per trial <M2M_IK_DIR>/<trial>.npz (solve_ik.py output) without a "post" key: the chart transitions (the IK's
own qpos kept as qpos_ik), floor_m, the floor repair (floor_repair, floor_repairs), marker_dist, range_gap and
relax_beyond, chart_transition and transitions (mocap2myo.postik), and post. The npz is rewritten in place
(atomic); marker_err of re-solved frames is recomputed with the IK's rule. The repair and the export read these
keys.

floor_m is the floor of the trial's scene when its box table measures one (the floor_m column of M2M_SCENE_TABLE;
not for trials solved in the plates' frame), as in the repair and the export, else where the body rests
(mocap2myo.postik.floor_estimate). On stairs and slopes that rest level is often a step or the top platform,
not the ground (Gait120: 0.1-0.3 m up), and the floor repair then lifted the feet that stood on the ground.
"""

import json
import multiprocessing as mp
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from mocap2myo import postik as pk  # noqa: E402
from mocap2myo import quality as qc  # noqa: E402
from mocap2myo import scenes  # noqa: E402
from mocap2myo.kinematics import foot_bodies  # noqa: E402
from pipeline import config  # noqa: E402
from pipeline import solve_ik as S  # noqa: E402


def post(name):
  t0 = time.time()
  f = os.path.join(config.IK_DIR, f"{name}.npz")
  K = dict(np.load(f, allow_pickle=True))
  if "post" in K:
    return name, "done before", 0.0
  mm = config.calibrated_model(config.subject_of(name))
  P, rate, _ = config.trial_markers(name, mm)
  Q0 = K["qpos"].astype(np.float64)
  solved = ~K["unsolved_frames"].astype(bool)
  args = S.track_args()
  args["floor"] = str(K["floor_mode"]) if "floor_mode" in K else "first"
  logs = []
  Q, trans, recs = pk.chart_transitions(mm, P, Q0, rate, args, solved, log=logs.append)
  groups = qc.geom_groups(mm.m, foot_bodies(mm.profile))
  scn = scenes.read_scene(name, config.SCENE_TABLE)
  if scn is not None and scn["floor_m"] is not None and not config.SCENE_PLATE_FRAME:
    floor = float(scn["floor_m"])  # the scene's measured floor (module docstring)
  else:
    floor = pk.floor_estimate(mm.m, Q, groups, solved, rate)  # where the body rests (not the IK's first-frame soles)
  Q, frep, frecs = pk.floor_repair(mm, P, Q, rate, args, solved, floor, groups, log=logs.append)
  D = pk.distances(mm, Q, P)
  D[~solved] = np.nan
  lost = pk.lost_from(D, pk.limb_markers(mm.ms.LABELS, mm.active, mm.ms))
  skip = np.zeros((len(Q), len(pk.LIMB_NAMES)), bool)
  skip[:, pk.LIMB_NAMES.index("arm_l")] = trans[:, 0]
  skip[:, pk.LIMB_NAMES.index("arm_r")] = trans[:, 1]
  gap, beyond = pk.range_gaps(mm, P, Q, lost, skip=skip, rate=rate)
  E = K["marker_err"]
  changed = np.flatnonzero(np.abs(Q - Q0).max(1) > 0)
  if len(changed):  # marker_err of the re-solved frames, with the IK's rule
    E, K["rejected"] = pk.marker_errors(mm, E, D, P, solved, changed, args["outlier"])
  out = dict(K)
  if len(changed):
    out["qpos_ik"] = Q0.astype(np.float32)
  out.update(qpos=Q.astype(np.float32), marker_err=E.astype(np.float32), marker_dist=D.astype(np.float32),
             range_gap=gap, relax_beyond=beyond.astype(np.float16), chart_transition=trans,
             transitions=np.array(json.dumps(recs)), floor_repair=frep, floor_repairs=np.array(json.dumps(frecs)),
             floor_m=np.float64(floor), post=np.bool_(True))
  tmp = f[:-4] + ".post.npz"
  np.savez_compressed(tmp, **out)
  os.replace(tmp, f)
  L = np.stack([lost[k] for k in pk.LIMB_NAMES], 1)
  fail = L & ~gap & ~skip
  msg = (f"{len(recs)} chart transitions (max body dev {max([r['max_body_dev_m'] for r in recs], default=0):.3f} m), "
         f"{len(frecs)} floor repairs ({int(frep.sum())} frames, lowest before "
         f"{min([r['low_before_m'] for r in frecs], default=0):.3f} m), lost frames {int(L.any(1).sum())}, "
         f"range gap {int(gap.any(1).sum())}, failure {int(fail.any(1).sum())}"
         + ("; " + "; ".join(logs) if logs else ""))
  return name, msg, time.time() - t0


def main():
  config.usage(__doc__)
  names = sys.argv[1:] or config.trials(config.IK_DIR)
  if config.NECK or config.IK_FRAMES:
    raise SystemExit("ik_post.py: not with M2M_NECK=1 or M2M_IK_FRAMES")
  config.check_calibrated(names)
  with mp.get_context("spawn").Pool(min(len(names), config.workers())) as pool:
    for name, msg, dt in pool.imap_unordered(post, names, chunksize=1):
      print("post", name, msg, f"{dt:.0f}s", flush=True)


if __name__ == "__main__":
  main()
