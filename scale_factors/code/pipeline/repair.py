"""Repair stage (M2M_REPAIR=1, after the post-IK stage; mocap2myo.repair): every trial where a physical check
fails is repaired by trajectory re-solves, and the frames that stay unrecoverable are cut.

  python pipeline/repair.py [trial ...]

Per trial <M2M_IK_DIR>/<trial>.npz (with the post-IK stage's keys) on its scene (mocap2myo.scenes.read_scene;
none, or a ramp solved in its force plates' frame: level ground; the scene's floor_m, if given, replaces the
IK file's):
A. The frames failing the export's physical checks (P1, P4: mocap2myo.quality.check), the guard (repair.GUARD)
   and, with M2M_REPAIR_LEG_SEPARATION=1, the leg overlap (repair.LEG_TRIG) are solved again in windows
   (repair.window_traj): repair.MARGIN frames on each side, doubled and the contact weight x 3 per round.
B. Every piece the export would keep is previewed as the export writes it (M2M_EXPORT_FPS, z - floor)
   through the quality checks (mocap2myo.quality.clip_checks): a floating or sliding stance foot is planted
   (repair.plant_targets), a penetration (C3) or an acceleration kink (D3) is solved again; then A again
   (B_ROUNDS rounds).
Acceptance (fixed in advance): a re-solved window is kept only if it makes no limb lost (ik.LOST_N markers
   > ik.LOST_DIST, the IK's failure rule) where the input pose had none -- a window that leaves the markers is
   no reconstruction of the trial -- and, with the leg separation, only if no failing check gets more frames.
   A rejected window is reverted and not tried again.
C. What stays unrecoverable is cut: a previewed piece failing a quality criterion loses its defect frames
   (+ CUT_MARGIN IK frames on each side: lost limb, range gap, C1-C4, D3 and with the leg separation a leg
   overlap > repair.LEG_CUT), and the pieces left are previewed again (CUT_ROUNDS rounds). A1 / A2 (the
   clip's marker fit) have no frame to cut: the export decides them.

Writes <M2M_REPAIR_DIR>/<trial>.json (the windows with their reason, status and acceptance; the checks before
/ after; the cut; the final pieces with the criteria they fail) and, for a trial the repair changed,
<trial>.npz: the IK file with qpos repaired (qpos_pre_repair the input), repaired [T] (re-solved frames),
repair_cut [T] (cut frames, also marked unsolved), marker_dist, marker_err and rejected of the changed frames
recomputed (the IK's rule), range_gap cleared there, floor_m, leg_separation. The export reads the .npz, else
the IK file. Trials with a report are skipped (delete it to repair the trial again).
"""

import json
import multiprocessing as mp
import os
import sys
import time
import traceback

os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from mocap2myo import postik as pk  # noqa: E402
from mocap2myo import quality as qc  # noqa: E402
from mocap2myo import repair as rp  # noqa: E402
from mocap2myo import scenes  # noqa: E402
from mocap2myo.kinematics import foot_bodies  # noqa: E402
from pipeline import config  # noqa: E402
from pipeline import export_motion as em  # noqa: E402
from pipeline import solve_ik  # noqa: E402

B_ROUNDS = 3     # stance / preview repair rounds (B)
CUT_MARGIN = 3   # IK frames on each side of a cut run (the post-IK floor repair's margin)
CUT_ROUNDS = 2


class Trial:
  """One trial under repair: its IK, data markers, models, scene and the repair's state."""

  def __init__(self, n, models):
    self.n = n
    subj = config.subject_of(n)
    if subj not in models:
      models.clear()  # one subject's models per process at a time
      mm = config.run_marker_model(config.IK_DIR, subj)  # the export's model: the checks
      mm.set_offsets(np.load(os.path.join(config.IK_DIR, f"{subj}_offsets.npz"))["offsets"])
      mr = config.calibrated_model(subj)  # the IK's model: the re-solves
      models[subj] = (mm, mr, qc.geom_groups(mm.m, foot_bodies(mm.profile)), qc.Body(mm.m))
    self.mm, self.mr, self.groups, self.body = models[subj]
    self.K = np.load(os.path.join(config.IK_DIR, f"{n}.npz"), allow_pickle=True)
    self.rate = float(self.K["rate"])
    self.Q0 = self.K["qpos"].astype(np.float64)
    self.ok = em.good_frames(self.K, config.marker_set(), self.rate)
    self.P = config.trial_markers(n, self.mm)[0]
    self.floor_in = self.floor = float(self.K["floor_m"])
    self.scene = scenes.read_scene(n, config.SCENE_TABLE)
    flat = self.scene is None or config.SCENE_PLATE_FRAME  # a ramp in the plates' frame is level ground here
    if not flat and self.scene["floor_m"] is not None:  # a measured floor: one floor for the
      self.floor = self.scene["floor_m"]                # repair, the export and the training set
    self.boxes = np.zeros((0, 8)) if flat else self.scene["boxes"]
    self.support = scenes.Support(self.boxes, self.floor)
    self.solved = ~self.K["unsolved_frames"].astype(bool)
    self.Q = self.Q0.copy()
    self.rep = np.zeros(len(self.Q), bool)
    self.recs = []
    self.gid = np.r_[self.groups["sole"], self.groups["hand"]].astype(int)
    self.giveup = np.zeros(len(self.Q), bool)
    skip = set(self.gid.tolist()) | set(qc.finger_geoms(self.mr.m))
    self.other = np.array([g for g in self.groups["all"] if g not in skip], int)
    self.tr = None
    self.legsep = config.REPAIR_LEG_SEPARATION
    self.leg_pairs = qc.leg_pairs(self.mm.m)
    self.legcaps = rp.LegCapsules(self.mr.m, qc.leg_pairs(self.mr.m)) if self.legsep else None
    self.fps = config.EXPORT_FPS

  def tracker(self):
    if self.tr is None:
      args = solve_ik.track_args()
      args["floor"] = str(self.K["floor_mode"]) if "floor_mode" in self.K else "first"
      self.tr = pk.Tracker(self.mr, self.P, self.Q0, self.rate, args, self.solved)
      self.tr.floor = self.floor
    return self.tr

  # --- checks ------------------------------------------------------------------------------------------
  def phys(self, Q, ok):
    """The export's P1 / P2 / P4 per frame (pipeline/export_motion.phys_masks) on the scene."""
    return em.phys_masks(self.mm, self.groups, Q, self.rate, self.floor, ok, self.P, self.support)

  def leg_min(self, Q, mask):
    """Per frame (mask True; else +inf) the smallest leg-leg signed distance on the checks' model."""
    m = self.mm.m
    d = mujoco.MjData(m)
    out = np.full(len(Q), np.inf)
    for t in np.flatnonzero(mask):
      d.qpos[:] = Q[t]
      mujoco.mj_kinematics(m, d)
      out[t] = rp.leg_distance(m, d, self.leg_pairs)
    return out

  def flagged(self):
    """Frames to solve again: P1 / P4, sole / hand > GUARD inside the support, (leg overlap > LEG_TRIG);
    and the masks."""
    ms = self.phys(self.Q, self.ok)
    low = np.fmin(ms["low_sole"], ms["low_hand"])
    guard = self.ok & (low < -rp.GUARD)
    bad = ms["p1"] | ms["p4"] | guard
    if self.legsep:
      ms["leg_d"] = self.leg_min(self.Q, self.ok)
      ms["leg"] = self.ok & (ms["leg_d"] < -rp.LEG_TRIG)
      bad = bad | ms["leg"]
    return ms, bad & self.ok

  def check_counts(self):
    """Failing frames of the export's checks (P1 / P2 / P4) and of the leg-overlap check, whole trial."""
    ms, _ = self.flagged()
    return {k: int(ms[k].sum()) for k in ("p1", "p2", "p4", "leg")}

  def pieces(self, ms, ok=None):
    """The pieces the export would keep: (a, b) runs of ok frames passing P1 / P2 / P4, >= M2M_EXPORT_MIN_S."""
    keep = (self.ok if ok is None else ok) & ~(ms["p1"] | ms["p2"] | ms["p4"])
    return [(a, b) for a, b in qc.runs(keep) if (b - a) / self.rate >= config.EXPORT_MIN_S]

  def preview(self, s0, s1):
    """IK frames [s0, s1) as the export writes them (at the export's rate, the floor at 0) through the quality
    checks: (clip metrics, frame masks, each clip frame's time in the trial)."""
    q = em.clip_motion(self.Q[s0:s1], self.rate, self.fps, self.floor)["qpos"][::2]
    tt = s0 / self.rate + np.arange(len(q)) / self.fps
    k, fm = qc.clip_checks(self.body, q[:, :3], q[:, 3:7], q[:, 7:], self.fps, self.boxes, masks=True)
    return k, fm, tt

  def ik_frame(self, t_s):
    return int(np.clip(round(t_s * self.rate), 0, len(self.Q) - 1))

  def marker_dist(self):
    """marker_dist with the changed frames recomputed, range_gap with them cleared, the changed frames."""
    D = self.K["marker_dist"].astype(np.float64).copy()
    ch = np.flatnonzero(np.abs(self.Q - self.Q0).max(1) > 0)
    if len(ch):
      D[ch] = pk.distances(self.mr, self.Q[ch], self.P[ch])
    rg = self.K["range_gap"].copy()
    rg[ch] = False  # a re-solved frame is inside the joint ranges by construction: a limb lost there is a failure
    return D, rg, ch

  # --- repair ------------------------------------------------------------------------------------------
  def solve(self, a, b, why, plant=None, w_contact=None):
    """Frames a..b solved again (repair.window_traj); kept only if the acceptance rule holds."""
    T = len(self.Q)
    a, b = max(int(a), 0), min(int(b), T - 1)  # a window may hold the trial's first / last frame (window_traj)
    if a > b:
      return
    if not self.solved[max(a - 1, 0):b + 2].all():
      self.recs.append(dict(why=why, first=a, last=b, skipped="next to unsolved frames"))
      return
    tw = time.time()
    Qprev = self.Q[a:b + 1].copy()
    if self.legsep:
      c0 = self.check_counts()
    dev, st = rp.window_traj(self.tracker(), self.Q0, self.Q, a, b, self.gid, self.support,
                             w_contact=rp.W_CONTACT if w_contact is None else w_contact, other=self.other,
                             plant=plant, legcaps=self.legcaps)
    idx = pk.limb_markers(self.mr.ms.LABELS, self.mr.active, self.mr.ms)
    lo = pk.lost_from(pk.distances(self.mr, Qprev, self.P[a:b + 1]), idx)
    ln = pk.lost_from(pk.distances(self.mr, self.Q[a:b + 1], self.P[a:b + 1]), idx)
    new_lost = int(sum((ln[k] & ~lo[k]).sum() for k in ln))
    if new_lost:  # acceptance: a window that leaves the markers is no reconstruction of the trial
      self.Q[a:b + 1] = Qprev
      self.giveup[a:b + 1] = True
      self.recs.append(dict(why=why, first=a, last=b, dev_m=round(dev, 4), status=st, s=round(time.time() - tw, 1),
                            reverted=f"{new_lost} limb-frames newly lost"))
      return
    if self.legsep:  # acceptance with the leg separation: no failing check may get more frames
      c1 = self.check_counts()
      up = {k: [c0[k], c1[k]] for k in c0 if c1[k] > c0[k]}
      if up:
        self.Q[a:b + 1] = Qprev
        self.giveup[a:b + 1] = True
        self.recs.append(dict(why=why, first=a, last=b, dev_m=round(dev, 4), status=st, s=round(time.time() - tw, 1),
                              reverted=f"failing frames up {up}", checks=c0))
        return
    self.rep[a:b + 1] = True
    self.recs.append(dict(why=why, first=a, last=b, dev_m=round(dev, 4), status=st, s=round(time.time() - tw, 1),
                          **(dict(checks=[c0, c1]) if self.legsep else {})))

  def phase_a(self, tag):
    ms, bad = self.flagged()
    margin = rp.MARGIN
    for rnd in range(rp.ROUNDS):
      bad &= ~self.giveup
      if not bad.any():
        break
      for a, b in qc.runs(qc.widen(bad, margin)):
        self.solve(a, b - 1, f"{tag}A{rnd}", w_contact=rp.W_CONTACT * 3 ** rnd)
      ms, bad = self.flagged()
      margin *= 2
    return ms, bad

  def phase_b(self):
    done = []
    for rnd in range(B_ROUNDS):
      ms, _ = self.flagged()
      work = []
      for s0, s1 in self.pieces(ms):
        k, fm, tt = self.preview(s0, s1)
        for side, a, b, kind, h in fm["runs"]:
          if kind in ("float", "slide"):
            work.append(("plant", side, self.ik_frame(tt[a]), self.ik_frame(tt[min(b, len(tt) - 1)]), kind))
        for key in ("c3", "d3"):
          for a, b in qc.runs(fm[key]):
            work.append((key, None, self.ik_frame(tt[a]), self.ik_frame(tt[min(b, len(tt) - 1)]), key))
      if not work:
        break
      for what, side, ta, tb, kind in work:
        if self.giveup[max(ta, 0):tb + 1].all():
          continue
        if what == "plant":
          tgt = rp.plant_targets(self.mr, self.Q[(ta + tb) // 2], side, self.boxes, self.floor)
          self.solve(ta - rp.STANCE_MARGIN, tb + rp.STANCE_MARGIN, f"B{rnd}_{kind}_{side}",
                     plant={t: dict(tgt) for t in range(ta, tb + 1)})
        else:
          self.solve(ta - rp.MARGIN, tb + rp.MARGIN, f"B{rnd}_{kind}")
        done.append((rnd, what, side, ta, tb, kind))
      self.phase_a(f"B{rnd}")
    return done

  def cut_unrecoverable(self):
    """C: the defect frames that survived the repair, per failing piece (+ CUT_MARGIN), in CUT_ROUNDS rounds.
    Returns (cut mask over IK frames, final pieces with the criteria they fail)."""
    D, rg_m, _ = self.marker_dist()
    idx = pk.limb_markers(self.mr.ms.LABELS, self.mr.active, self.mr.ms)
    lost = np.zeros(len(self.Q), bool)
    for v in pk.lost_from(np.where(np.isnan(D), 0.0, D), idx).values():
      lost |= v
    rg = rg_m.any(1)
    legdeep = (self.leg_min(self.Q, self.ok) < -rp.LEG_CUT) if self.legsep else np.zeros(len(self.Q), bool)
    K = self.K
    mset = config.marker_set()
    cut = np.zeros(len(self.Q), bool)
    res = []
    for rnd in range(CUT_ROUNDS + 1):
      ok = self.ok & ~cut
      ms = self.phys(self.Q, ok)
      res, add = [], np.zeros(len(self.Q), bool)
      for s0, s1 in self.pieces(ms, ok):
        k, fm, tt = self.preview(s0, s1)
        k.update(qc.marker_metrics(D, K["labels"], K["active"], rg_m, K["chart_transition"], self.rate, s0, s1, mset))
        fl = qc.failed(k, config.EXPORT_MIN_S)
        res.append(dict(s0=int(s0), s1=int(s1), flags=fl))
        if not fl or rnd == CUT_ROUNDS:
          continue
        defects = fm["c1"] | fm["c2"] | fm["c3"] | fm["c4"] | fm["d3"]  # frames of the previewed clip
        for a, b in qc.runs(defects):
          ta, tb = self.ik_frame(tt[a]), self.ik_frame(tt[min(b, len(tt) - 1)])
          add[max(ta, s0):min(tb + 1, s1)] = True
        add[s0:s1] |= lost[s0:s1] | rg[s0:s1] | legdeep[s0:s1]
      if not add.any():
        break
      cut |= qc.widen(add, CUT_MARGIN)
    return cut, res

  def save(self, cut, path):
    """The repaired IK file (module docstring)."""
    K = dict(self.K)
    D, rg, ch = self.marker_dist()
    E = K["marker_err"].astype(np.float64)
    if len(ch):  # the IK's rule: 1-3 markers farther than the outlier distance are left out
      E, K["rejected"] = pk.marker_errors(self.mr, E, D, self.P, self.solved, ch, solve_ik.track_args()["outlier"])
      K["range_gap"] = rg
    E[cut] = np.nan
    K.update(floor_m=np.float64(self.floor), qpos=self.Q.astype(np.float32), qpos_pre_repair=self.Q0.astype(np.float32),
             repaired=self.rep, repair_cut=cut, unsolved_frames=K["unsolved_frames"].astype(bool) | cut,
             marker_dist=D.astype(np.float32), marker_err=E.astype(np.float32), leg_separation=self.legsep)
    tmp = path[:-4] + ".part.npz"
    np.savez_compressed(tmp, **K)
    os.replace(tmp, path)


def repair(n, models):
  """Repair trial n (module docstring); writes its report and, if changed, its repaired IK file."""
  t0 = time.time()
  rec = dict(trial=n, leg_separation=config.REPAIR_LEG_SEPARATION)
  dst = os.path.join(config.REPAIR_DIR, f"{n}.npz")
  if os.path.exists(dst):
    os.remove(dst)
  try:
    trial = Trial(n, models)
    if trial.scene is not None and trial.scene["fail"]:
      rec["skip"] = trial.scene["fail"]
    else:
      ms0, bad0 = trial.flagged()
      rec["before"] = {k: int(ms0[k].sum()) for k in ("p1", "p2", "p4")} | dict(flag=int(bad0.sum()))
      if trial.legsep:
        rec["before"].update(leg=int(ms0["leg"].sum()), leg_min_m=round(float(ms0["leg_d"].min()), 4))
      rec["pieces_before"] = [list(map(int, p)) for p in trial.pieces(ms0)]
      trial.phase_a("")
      rec["phase_b"] = trial.phase_b()
      ms = trial.phys(trial.Q, trial.ok)
      rec["after"] = {k: int(ms[k].sum()) for k in ("p1", "p2", "p4")}
      if trial.legsep:
        ld = trial.leg_min(trial.Q, trial.ok)
        rec["after"].update(leg=int((ld < -rp.LEG_TRIG).sum()), leg_min_m=round(float(ld.min()), 4))
      rec["windows"] = trial.recs
      t1 = time.time()
      cut, final = trial.cut_unrecoverable()
      rec["cut"] = dict(frames=int(cut.sum()), seconds=round(float(cut.sum() / trial.rate), 3),
                        s=round(time.time() - t1, 1))
      rec["final_pieces"] = final
      if trial.rep.any():
        mm = trial.mm
        dq = np.abs(trial.Q[:, mm.adr] - trial.Q0[:, mm.adr])
        j = int(np.argmax(dq.max(0)))
        D, _, _ = trial.marker_dist()
        D0 = trial.K["marker_dist"]
        rec.update(dq_max_rad=round(float(dq.max()), 4), dq_max_joint=mm.free[j],
                   dq_p95_rad=round(float(np.percentile(dq[trial.rep].max(1), 95)), 4),
                   root_dev_m=round(float(np.linalg.norm(trial.Q[:, :3] - trial.Q0[:, :3], axis=1).max()), 4),
                   repaired_frames=int(trial.rep.sum()),
                   marker_dist_rep_med_mm=[round(1e3 * float(np.nanmedian(D0[trial.rep])), 2),
                                           round(1e3 * float(np.nanmedian(D[trial.rep])), 2)],
                   marker_dist_rep_p95_mm=[round(1e3 * float(np.nanpercentile(D0[trial.rep], 95)), 2),
                                           round(1e3 * float(np.nanpercentile(D[trial.rep], 95)), 2)])
      rec["floor_m"] = [round(trial.floor_in, 4), round(trial.floor, 4)]
      if trial.rep.any() or cut.any() or trial.floor != trial.floor_in:
        trial.save(cut, dst)
  except Exception as e:  # noqa: BLE001 -- one trial's failure is reported in its record, the others go on
    rec["error"] = repr(e)
    rec["traceback"] = traceback.format_exc()[-2000:]
  rec["seconds"] = round(time.time() - t0, 1)
  with open(os.path.join(config.REPAIR_DIR, f"{n}.json"), "w") as f:
    json.dump(rec, f, indent=1, default=float)
  return n, rec.get("error"), rec["seconds"]


_MODELS = {}


def _repair(n):
  return repair(n, _MODELS)


def main():
  config.usage(__doc__)
  names = sys.argv[1:] or config.trials(config.IK_DIR)
  os.makedirs(config.REPAIR_DIR, exist_ok=True)
  names = [n for n in names if not os.path.exists(os.path.join(config.REPAIR_DIR, f"{n}.json"))]
  if not names:
    print("repair: every trial done before (delete its report to repair a trial again)", flush=True)
    return
  # what the worker processes need, checked here (an error there would only be a trial's report)
  lacking = [n for n in names if "range_gap" not in np.load(os.path.join(config.IK_DIR, f"{n}.npz")).files]
  if lacking:
    raise SystemExit(f"repair: {lacking[:3]} lack the post-IK stage's keys (M2M_POST=1; mocap2myo run --only post)")
  config.check_calibrated(names)
  if config.SCENE_TABLE:
    scenes.read_box_table(config.SCENE_TABLE)
  # longest first: the slow trials do not end the run alone
  names.sort(key=lambda n: -os.path.getsize(os.path.join(config.IK_DIR, f"{n}.npz")))
  print(f"repair: {len(names)} trials, {min(len(names), config.workers())} workers"
        + (" (leg separation)" if config.REPAIR_LEG_SEPARATION else ""), flush=True)
  t0 = time.time()
  done, errors = 0, 0
  with mp.get_context("spawn").Pool(min(len(names), config.workers()), maxtasksperchild=20) as pool:
    for n, err, s in pool.imap_unordered(_repair, names, chunksize=1):
      done += 1
      errors += bool(err)
      print(f"repair {done}/{len(names)} {n} {s:.0f}s" + (f" ERROR {err}" if err else ""), flush=True)
  print(f"repair: {len(names)} trials in {time.time() - t0:.0f} s" + (f", {errors} errors" if errors else ""),
        flush=True)
  if errors:
    raise SystemExit(f"repair: {errors} trials failed (their reports, <M2M_REPAIR_DIR>/<trial>.json, say why)")


if __name__ == "__main__":
  main()
