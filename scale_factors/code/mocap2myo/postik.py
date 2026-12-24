"""Post-IK step of a trial (pipeline/ik_post.py, the "post" stage, M2M_POST): continuous shoulder chart
transitions, the floor the body rests on, the floor repair, true marker distances, and the range-gap
classification of lost frames.

1. Chart transitions. The IK's chart switch (ik.CHART_TOL) moves a plane-of-elevation angle by ~180 deg in one
   frame where the pose hardly changes; a simulator cannot follow that jump, and the reference joint velocity
   (finite differences) spikes. Each jump is replaced by a transition at no more than the IK's joint speed bound,
   over the fewest frames that allow it, centred on the frame of lowest elevation near the jump; in those frames
   every other joint (and the root) is solved again with the tracking objective (window_resolve: once forward,
   once backward, blended), so the window meets the IK's frames on both sides. Only the window is solved again
   (a solve beyond it would be a second, different tracking run: on a BONES-SEED flip one drifted 0.8 m). The
   transition frames are kept and recorded (chart_transition), with the largest tracked-body deviation from the
   IK's solution (at the overhead singularity the humeral rotation must follow, so the arm deviates more).
2. The floor (floor_estimate: where the body rests, floor_m) and the floor repair (floor_repair): frames
   whose sole or hand collision geoms go more than 2 cm below it are solved again with those geoms held
   above it.
3. marker_dist [T, n]: the model-marker distance of every seen active marker (the IK's marker_err sets
   1-3 far markers NaN as mislabels; virtual markers, as BONES-SEED's, have no mislabels).
4. Range gaps. A limb is lost in a frame when ik.LOST_N or more of its markers are farther than
   ik.LOST_DIST (marker_dist). The frame is solved again from its pose with every joint that sits on a
   range end widened by RELAX on that side (markers only, robust scale ik.LOST_DIST). If the limb is
   then not lost, and a solve within the ranges from that relaxed pose (clipped into the ranges) is not
   better than the IK's pose by ik.RECOVER_GAIN (else an in-range pose that fits exists: a solver
   failure), the frame's residual is a range gap: range_gap[t, limb] = True, and relax_beyond[t] the
   joints' excess (rad). Otherwise the limb is lost by a solver failure (or by what no joint range
   explains).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from mocap2myo import ik as mk

RELAX = np.pi / 2  # rad: a joint on a range end is widened by this much in the range-gap test
LIMB_NAMES = tuple(mk.LIMBS)  # arm_l, arm_r, leg_l, leg_r: columns of range_gap
REST_S, REST_BAND = 0.5, 0.02  # floor_estimate: the body rests >= REST_S within REST_BAND of the level


def _rest_level(z, need):
  """Lowest v with >= need of the sorted values z in [v, v + REST_BAND]: the median of those; None if none."""
  if len(z) < need:
    return None
  hi = np.searchsorted(z, z + REST_BAND, side="right")
  ok = np.flatnonzero(hi - np.arange(len(z)) >= need)
  return float(np.median(z[ok[0]:hi[ok[0]]])) if len(ok) else None


def floor_estimate(m, Q, groups, solved, rate):
  """The floor a trial rests on (floor_m): the lowest level v at which the soles rest -- the lowest sole
  collision geom point of the pose, in frames where it is the lowest point of the whole body (within 1 cm),
  within [v, v + REST_BAND] in at least REST_S worth of solved frames (the median of those frames' points); if
  the soles never rest so (a handstand loop: the feet held still in the air are not resting), the same over
  every collision geom (the hands). Short dips (a landing, a brief penetration) do not set it -- a low
  percentile did, and standing feet then sat 7-9 cm above it; nor does a kneeling knee (MyoFullBody's shin
  capsules reach ~4 cm below the BVH floor where the feet stand on it). The IK's own floor (the first frame's
  soles) fails when a trial does not start standing (a handstand start put it 1.9 m up)."""
  from mocap2myo.quality import per_frame
  low, _ = per_frame(m, Q[solved], dict(sole=groups["sole"], hand=np.zeros(0, int), all=groups["all"]))
  need = max(1, int(round(REST_S * rate)))
  on = low["sole"] <= low["all"] + 0.01  # the soles carry the body only where they are its lowest point
  v = _rest_level(np.sort(low["sole"][on]), need)
  if v is None:
    v = _rest_level(np.sort(low["all"]), need)
  return v if v is not None else float(np.median(low["all"]))


def body_deviation(mm, q_ref, q):
  """Largest distance (m) of a body in pose q from where it is in pose q_ref."""
  mm.markers(q_ref)
  x0 = mm.d.xpos.copy()
  mm.markers(q)
  return float(np.linalg.norm(mm.d.xpos[1:] - x0[1:], axis=1).max())


def x_of(mm, q):
  """MarkerModel x of a full qpos (rotation vector 0, relative to the pose's own root) and its q_ref."""
  return np.r_[q[:3], 0.0, 0.0, 0.0, q[mm.adr]], np.asarray(q[3:7], float)


def distances(mm, Q, P):
  """[T, n] model-marker distances (NaN where unseen or inactive)."""
  D = np.full(P.shape[:2], np.nan)
  for t in range(len(Q)):
    D[t] = np.linalg.norm(mm.markers(Q[t]) - P[t], axis=1)
  D[:, ~mm.active] = np.nan
  return D


def marker_errors(mm, E, D, P, solved, frames, outlier):
  """The IK file's marker_err with the given frames recomputed from the marker distances D by the IK's rule
  (1-3 markers farther than outlier, if given, are left out as mislabels; never a head marker), and its
  rejected mask (seen, active markers without an error in a solved frame)."""
  E = E.astype(np.float64).copy()
  En = D[frames].copy()
  if outlier:
    bad = (np.nan_to_num(En) > outlier) & ~mm.ms.HEAD[None]
    few = (bad.sum(1) > 0) & (bad.sum(1) <= 3)
    En[few] = np.where(bad[few], np.nan, En[few])
  E[frames] = En
  return E, np.isnan(E) & ~np.isnan(P[..., 0]) & solved[:, None] & mm.active


def limb_markers(labels, active, ms):
  """{limb: column indices} of the active markers on each limb (ik.LIMBS, by the marker set's segments)."""
  active = np.asarray(active, bool)
  return {limb: np.array([i for i, lb in enumerate(labels) if lb in ms.markers and ms.segment(lb) in segs
                          and active[i]], int) for limb, segs in mk.LIMBS.items()}


def lost_from(D, idx):
  """{limb: [T] bool}: ik.LOST_N or more of the limb's markers farther than ik.LOST_DIST."""
  return {k: (np.nan_to_num(D[:, v], nan=0.0) > mk.LOST_DIST).sum(1) >= mk.LOST_N if len(v) >= mk.LOST_N
          else np.zeros(len(D), bool) for k, v in idx.items()}


class Tracker:
  """ik_trial's per-frame tracking solve, rebuilt from a finished trial (Q, P): the floor, the stance
  flags and anchor targets (the sole point where each stance run began, in Q), the smoothing weights."""

  def __init__(self, mm, P, Q, rate, args, solved):
    self.mm, self.P, self.rate, self.a = mm, P, rate, args
    self.stance = mk.sole_stance(P, rate, ms=mm.ms)
    t0 = int(np.flatnonzero(solved)[0])
    mm.markers(Q[t0])
    self.floor = float(mm.foot_points()[:, 2].min())
    if args.get("floor", "first") == "trial":
      self.floor -= mk.floor_drop(mm, P, t0)
    self.fp = np.zeros((len(Q), len(mm.fp_kind), 3))
    for t in range(len(Q)):
      mm.markers(Q[t])
      self.fp[t] = mm.foot_points()
    T = len(Q)
    self.run0 = {}
    for i, (sd, kind) in enumerate(mm.fp_kind):
      if kind == "-":
        continue
      s = self.stance[(sd, kind)]
      r0 = np.full(T, -1)
      for t in range(T):
        r0[t] = (r0[t - 1] if t and s[t - 1] else t) if s[t] else -1
      self.run0[i] = r0
    fs = np.sqrt(rate / mk.SMOOTH_RATE)
    self.fs = fs
    self.base = np.where(mm.smooth_heavy, args["ankle_smooth"], args["smooth"]) * fs

  def contact(self, t):
    anchors = {}
    for i, r0 in self.run0.items():
      if r0[t] >= 0:
        p = self.fp[r0[t], i]
        anchors[i] = np.r_[p[:2], max(p[2], self.floor)]
    return dict(floor=self.floor, anchors=anchors, w_floor=10.0, w_anchor=3.0,
                centroid=self.a["anchor_centroid"], max_step=15.0 / self.rate)

  def smooth_at(self, xs):
    w = self.base.copy()
    for e, g in self.mm.smooth_gated:
      w[e] = (self.a["smooth"] + 1.0 * np.exp(-(xs[6 + g] / 0.35) ** 2)) * self.fs
    return w

  def solve(self, t, joints_prev, root_guess, pins=None, start=None, geoms=None):
    """Frame t: speed bound and smoothing from the previous frame's joints, started from start's joints
    (default joints_prev, the IK's warm start) with the root at each of root_guess (full qpos; the
    better fit is kept); pins {free index: value} hold those joints. Returns the full qpos."""
    mm, a = self.mm, self.a
    best = None
    for q_root in root_guess:
      xp = np.r_[q_root[:3], 0.0, 0.0, 0.0, joints_prev]
      xs = xp.copy()
      if start is not None:
        xs[6:] = start[mm.adr]
      q_ref = np.asarray(q_root[3:7], float)
      lo, hi = mm.lo.copy(), mm.hi.copy()
      try:
        for j, v in (pins or {}).items():
          mm.lo[j], mm.hi[j] = v - 1e-7, v + 1e-7
          xs[6 + j] = v
          xp[6 + j] = np.clip(xp[6 + j], v - 0.99 * 15.0 / self.rate, v + 0.99 * 15.0 / self.rate)
        x, _ = mm.solve(self.P[t], xs, q_ref, x_prev=xp, smooth=self.smooth_at(xp),
                        contact=dict(self.contact(t), geoms=geoms), outlier=a["outlier"], mtp_prior=a["mtp_prior"],
                        robust=a["robust"])
      finally:
        mm.lo[:], mm.hi[:] = lo, hi
      s = mk.fit_score(mm, x, q_ref, self.P[t])[0]
      if best is None or s < best[0]:
        best = (s, mm.pose(x, q_ref))
    return best[1]


def window_resolve(tr, Q_ref, Q2, a, b, pins, geoms=None):
  """Frames a..b of Q2 solved again (Tracker.solve) once forward from frame a - 1 and once backward from
  frame b + 1, each frame from Q2's own pose (with its pins {t: {free index: value}}), blended linearly
  across the window (forward weight (b + 1 - t) / (b - a + 2)): continuous with the frames on both sides.
  A window at the trial's first frame (a = 0) is solved backward only, one at its last frame (b = T - 1)
  forward only, one over the whole trial forward from frame a's own pose: the trial's edge frames are
  solved with the others, not left beside a re-solved neighbour.
  Writes Q2[a:b + 1]; returns the largest tracked-body deviation from Q_ref (m)."""
  mm = tr.mm
  n = b - a + 1
  sol = {}
  passes = []
  if a > 0:
    passes.append(("f", range(a, b + 1), Q2[a - 1].copy()))
  if b < len(Q2) - 1:
    passes.append(("b", range(b, a - 1, -1), Q2[b + 1].copy()))
  if not passes:
    passes.append(("f", range(a, b + 1), Q2[a].copy()))
  one = passes[0][0] if len(passes) == 1 else None  # the only direction, or None: blended
  for direction, frames, prev in passes:
    for t in frames:
      start = Q2[t].copy()
      for j, v in pins.get(t, {}).items():
        start[mm.adr[j]] = v
      q = tr.solve(t, prev[mm.adr], (Q2[t], prev), pins.get(t), start=start, geoms=geoms)
      sol[direction, t] = q
      prev = q
  dev = 0.0
  for t in range(a, b + 1):
    w = (b + 1 - t) / (n + 1) if one is None else float(one == "f")
    qf, qb = sol.get(("f", t), sol.get(("b", t))), sol.get(("b", t), sol.get(("f", t)))
    rot = Slerp([0, 1], Rotation.from_quat(np.stack([qb[[4, 5, 6, 3]], qf[[4, 5, 6, 3]]])))([w])[0]
    x = np.r_[w * qf[:3] + (1 - w) * qb[:3], 0.0, 0.0, 0.0, w * qf[mm.adr] + (1 - w) * qb[mm.adr]]
    for j, v in pins.get(t, {}).items():
      x[6 + j] = v
    q = mm.pose(x, rot.as_quat()[[3, 0, 1, 2]])
    dev = max(dev, body_deviation(mm, Q_ref[t], q))
    Q2[t] = q
  return dev


def floor_repair(mm, P, Q, rate, args, solved, floor, groups, pen=0.02, margin=3, log=None):
  """Frames whose sole or hand collision geoms go more than pen below the floor (mocap2myo.quality P1:
  the IK keeps only the sole points above it, so a hand on the floor -- a cartwheel, a handstand with
  the wrist at its range end -- went in by up to 7 cm) solved again with those geoms' lowest points held
  above the floor (window_resolve, margin frames on each side, a window at the trial's edge solved from its
  inner side). Returns Q2, repaired mask [T], records."""
  from mocap2myo import quality as qc
  gid = np.r_[groups["sole"], groups["hand"]].astype(int)
  low, _ = qc.per_frame(mm.m, Q, dict(sole=gid, hand=np.zeros(0, int), all=np.zeros(0, int)))
  low = low["sole"]
  bad = (low < floor - pen) & solved
  Q2 = Q.copy()
  rep = np.zeros(len(Q), bool)
  recs = []
  if not bad.any():
    return Q2, rep, recs
  tr = Tracker(mm, P, Q, rate, args, solved)
  tr.floor = floor
  for a, b in qc.runs(qc.widen(bad, margin)):
    b -= 1
    a, b = max(a, 0), min(b, len(Q) - 1)
    if not solved[max(a - 1, 0):b + 2].all():
      if log:
        log(f"  floor repair {a}-{b}: next to unsolved frames, left")
      continue
    dev = window_resolve(tr, Q, Q2, a, b, {}, geoms=gid)
    rep[a:b + 1] = True
    recs.append(dict(first=int(a), last=int(b), low_before_m=round(float(low[a:b + 1].min() - floor), 4),
                     max_body_dev_m=round(dev, 4)))
  return Q2, rep, recs


def chart_transitions(mm, P, Q, rate, args, solved, v_joint=15.0, log=None):
  """Replace the plane-angle jumps of Q (mm.smooth_gated pairs, > 90 deg in one frame) by continuous
  transitions (module docstring). Returns Q2, transition mask [T, 2] (arm l, r) and one record per
  transition (side, first, last, frames re-solved, max tracked-body deviation from Q in m)."""
  pairs = mk.chart_pairs(mm)
  if not pairs:
    return Q, np.zeros((len(Q), 2), bool), []
  Q2 = Q.copy()
  T = len(Q)
  trans = np.zeros((T, 2), bool)
  st = v_joint / rate
  tr = None
  recs = []
  jumps = []
  for e, se in pairs:
    phi = Q[:, mm.adr[e]]
    side = 0 if mm.free[e].endswith("_l") else 1
    for s in np.flatnonzero(np.abs(np.diff(phi)) > 0.5 * np.pi) + 1:
      if solved[s] and solved[s - 1]:
        jumps.append((int(s), e, se, side))
  for s, e, se, side in sorted(jumps):
    phi = Q2[:, mm.adr[e]]
    if abs(phi[s] - phi[s - 1]) <= 0.5 * np.pi:  # already smoothed by an earlier transition's re-solve
      continue
    th = Q2[:, mm.adr[se]]
    sing = np.minimum(np.abs(th), np.abs(np.pi - th))  # distance from the singular point
    n = max(1, int(np.ceil(abs(phi[s] - phi[s - 1]) / (0.95 * st))) - 1)
    for _ in range(200):
      lo_c, hi_c = max(1, s - n), min(T - 2, s + n)
      c = lo_c + int(np.argmin(sing[lo_c:hi_c + 1]))
      a = int(np.clip(c - n // 2, 1, T - 1 - n))
      a = min(a, s)
      a = max(a, s - n)  # the window holds the crossing (a <= s <= b + 1)
      b = a + n - 1
      if b + 1 >= T:
        break
      step = (phi[b + 1] - phi[a - 1]) / (n + 1)
      if abs(step) <= 0.95 * st:
        break
      n += 1
    else:
      raise RuntimeError("chart transition: no window found")
    if b + 1 >= T or a < 1 or not solved[a - 1:b + 2].all():
      if log:
        log(f"  chart transition at frame {s}: no room (trial end / unsolved frames), left as a jump")
      continue
    if tr is None:
      tr = Tracker(mm, P, Q, rate, args, solved)
    ramp = {t: {e: phi[a - 1] + (phi[b + 1] - phi[a - 1]) * (t - a + 1) / (n + 1)} for t in range(a, b + 1)}
    dev = window_resolve(tr, Q, Q2, a, b, ramp)
    trans[a:b + 1, side] = True
    recs.append(dict(side="lr"[side], jump=s, first=a, last=b, max_body_dev_m=round(dev, 4),
                     theta_min_deg=round(float(np.degrees(sing[a:b + 1].min())), 1)))
  return Q2, trans, recs


def range_gaps(mm, P, Q, lost, skip=None, rate=None, min_s=0.2):
  """range_gap [T, 4] (LIMB_NAMES) and relax_beyond [T, n_free] (rad beyond the range; 0 elsewhere) for
  the lost frames (module docstring). skip [T, 4] (optional): frames not to test (chart transitions).
  With rate: only lost runs of min_s or longer are tested (shorter ones cut nothing)."""
  T = len(Q)
  gap = np.zeros((T, len(LIMB_NAMES)), bool)
  beyond = np.zeros((T, len(mm.free)), np.float32)
  idx = limb_markers(mm.ms.LABELS, mm.active, mm.ms)
  L = np.stack([lost[k] for k in LIMB_NAMES], 1)
  if skip is not None:
    L &= ~skip
  if rate is not None:
    for k in range(L.shape[1]):
      d = np.diff(np.r_[0, L[:, k].astype(int), 0])
      for r0, r1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
        if (r1 - r0) / rate < min_s:
          L[r0:r1, k] = False
  for t in np.flatnonzero(L.any(1)):
    x, q_ref = x_of(mm, Q[t])
    j = x[6:]
    at_lo, at_hi = np.abs(j - mm.lo) < 2e-3, np.abs(j - mm.hi) < 2e-3
    if not (at_lo | at_hi).any():
      continue
    lo, hi = mm.lo.copy(), mm.hi.copy()
    try:
      mm.lo[at_lo] -= RELAX
      mm.hi[at_hi] += RELAX
      xr, _ = mm.solve(P[t], x, q_ref, mtp_prior=0.1, robust=mk.LOST_DIST)
    finally:
      mm.lo[:], mm.hi[:] = lo, hi
    dr = np.linalg.norm(mm.markers(mm.pose(xr, q_ref)) - P[t], axis=1)
    xc, _ = mm.solve(P[t], np.r_[xr[:6], np.clip(xr[6:], mm.lo, mm.hi)], q_ref, mtp_prior=0.1, robust=mk.LOST_DIST)
    if mk.fit_score(mm, xc, q_ref, P[t])[0] < mk.RECOVER_GAIN * mk.fit_score(mm, x, q_ref, P[t])[0]:
      continue  # an in-range pose fits clearly better: not a range gap
    for k, name in enumerate(LIMB_NAMES):
      if L[t, k] and (np.nan_to_num(dr[idx[name]], nan=0.0) > mk.LOST_DIST).sum() < mk.LOST_N:
        gap[t, k] = True
    if gap[t].any():
      beyond[t] = np.maximum(np.maximum(mm.lo - xr[6:], xr[6:] - mm.hi), 0.0)
  return gap, beyond
