"""Trajectory repair of a solved trial (the repair stage, pipeline/repair.py, M2M_REPAIR): the window solve,
the leg-leg distance and the constants of the repair rules.

The repair stage finds frames where a physical check fails (mocap2myo.quality P1 / P4 and the guard
below; with M2M_REPAIR_LEG_SEPARATION also the leg-leg overlap) and solves each run of them, with a margin, again
as ONE trajectory problem (window_traj): every frame's IK tracking terms (the robust marker objective,
the joint ranges of the model profile, the sole points above the floor, the toe prior, the stance anchors
of mocap2myo.postik.Tracker) plus the contact of the sole / hand collision geoms with the support (the
floor and the scene's boxes, mocap2myo.scenes), the other collision geoms held no deeper than OTHER_IN,
and the continuity criteria of P4 as hinges (joint speed, model marker jumps against the data's, root
velocity changes against the pelvis markers'), the joint acceleration bound of the quality checks (D3)
as a hinge, the frames on both sides fixed: the window joins its untouched neighbours continuously.
Every hinge sits inside its check's bound (JUMP_IN, DV_IN, ACC_IN, OTHER_IN, LEG_IN), so the optimum keeps
a margin to the check, as the IK's own floor rule does (contact target 0, check 2 cm).

The stance repair (plant targets) holds a foot that floats or slides in a still phase on the support:
the sole points that touch (within CONTACT_BAND of the foot's lowest point at the run's middle frame)
pulled to where they are at that frame, on the support surface below them.
"""

from __future__ import annotations

import numpy as np

from mocap2myo import ik as mk
from mocap2myo.postik import body_deviation
from mocap2myo.scenes import surface_z

# frames to solve again
GUARD = 0.01   # m: sole / hand geoms > GUARD inside the support are solved again too (target 0, the IK's own
               # contact rule); the check stays P1's 2 cm. Without the guard, frames at 1-2 cm next to a
               # repaired window are left, and the reference resampled to the training rate crossed 2 cm in
               # single frames
MARGIN = 3     # frames on each side of a flagged run (the post-IK floor repair's margin)
ROUNDS = 4     # re-check / re-solve rounds; the margin doubles for runs that still fail, the contact weight x 3
# the window solve
W_SPEED, W_SMOOTH = 30.0, 0.05  # hinge on joint speed beyond the IK's bound (per rad / frame) / step smoothing
                                # (the IK's smoothing weight at 100 Hz, per rad)
W_JUMP = 100.0   # per m: hinge on P4's marker jump (model marker step - data marker step) beyond JUMP_IN
W_DV = 1.0       # per m/s: hinge on P4's root velocity change beyond the pelvis markers' + DV_IN
JUMP_IN, DV_IN = 0.02, 0.5   # inside P4's bounds (3 cm, 1 m/s): the optimum keeps a margin to the check
W_ACC = 1e-3     # per rad/s^2: hinge on the joint acceleration beyond ACC_IN (the quality checks' D3 bound,
ACC_IN = 0.8 * 2 * np.pi * 6 * 22.5  # 848 rad/s^2, with a margin: D3 is measured on the resampled reference)
W_CONTACT = 10.0  # per m: the IK's floor weight (postik.Tracker.contact w_floor), applied to the support
OTHER_IN = 0.04   # m: other geoms may sit this deep (1 cm inside the quality checks' 5 cm C3 bound for them:
                  # kneeling shins sit ~4 cm in the floor by the model's capsule geometry)
# the stance repair
STANCE_MARGIN = 6   # IK frames on each side of a planted-foot run (0.1 s at 60 Hz)
CONTACT_BAND = 0.03  # m: the sole points within 3 cm of the foot's lowest one at the run's middle frame touch
# Leg-leg separation (M2M_REPAIR_LEG_SEPARATION). The quality checks' D5 measures the signed distance
# (mj_geomDistance) of the left against the right leg collision geoms (mocap2myo.quality.leg_pairs);
# the IK model's leg geoms are the training body's (same names, sizes and kinematics). The model's leg geoms
# are fixed and fat (femur capsule radius 8 cm, shank 4.8-5.6 cm, foot ellipsoid 8.5 x 3.5 x 4 cm): a
# narrow-base gait (stairs, slopes: the swing foot passes ~10 cm from the stance shank) puts a foot 6-8 cm
# deep into the other shank although the markers fit. Same principle and margins as the support contact
# (check, trigger 1 cm inside it, target 1 cm inside that): frames deeper than LEG_TRIG open a repair window,
# the window holds every frame's leg pairs no deeper than LEG_IN (a hinge with the support's contact weight;
# a soft hinge settles a little beyond its target, so the target lies inside the trigger), and frames still
# deeper than LEG_CUT (the D5 bound) are cut. Not separated to zero: the leg geoms approximate the body's
# shape, and touching thighs and knees are real contacts.
LEG_TRIG = 0.05
LEG_IN = 0.04
LEG_CUT = 0.06


def leg_distance(m, d, pairs, distmax=0.1):
  """Smallest signed distance of the pairs (mj_geomDistance, the quality checks' measure) at the pose in d."""
  import mujoco
  ft = np.zeros(6)
  return min(mujoco.mj_geomDistance(m, d, int(a), int(b), distmax, ft) for a, b in pairs)


def seg_dist(p1, q1, p2, q2):
  """Distance between segments p1-q1 and p2-q2 (row-wise; Ericson, Real-Time Collision Detection 5.1.9)."""
  d1, d2, r = q1 - p1, q2 - p2, p1 - p2
  a, e = (d1 * d1).sum(1), (d2 * d2).sum(1)
  f, c, b = (d2 * r).sum(1), (d1 * r).sum(1), (d1 * d2).sum(1)
  tiny = 1e-12
  den = a * e - b * b
  s = np.where(den > tiny, np.clip((b * f - c * e) / np.maximum(den, tiny), 0.0, 1.0), 0.0)
  t = np.where(e > tiny, (b * s + f) / np.maximum(e, tiny), 0.0)
  lo, hi = t < 0.0, t > 1.0
  s = np.where(lo, np.clip(-c / np.maximum(a, tiny), 0.0, 1.0),
               np.where(hi, np.clip((b - c) / np.maximum(a, tiny), 0.0, 1.0), s))
  s = np.where(e > tiny, s, np.clip(-c / np.maximum(a, tiny), 0.0, 1.0))  # second segment a point
  s = np.where(a > tiny, s, 0.0)  # first segment a point
  t = np.clip(t, 0.0, 1.0)
  return np.linalg.norm(p1 + d1 * s[:, None] - p2 - d2 * t[:, None], axis=1)


class LegCapsules:
  """Smooth signed distance of the leg pairs for the window solve (its forward-difference Jacobian needs a
  smooth function; mj_geomDistance of a capsule-ellipsoid pair is an iterative convex solve, noisy at the
  1e-8 steps): every geom as a capsule -- capsules and spheres exactly, an ellipsoid as its bounding capsule
  (along its longest half-axis a, radius the larger other half-axis r, half-length a - r: it contains the
  ellipsoid, so the bound is conservative)."""

  def __init__(self, m, pairs):
    import mujoco
    T = mujoco.mjtGeom
    g = np.unique(pairs.ravel())
    pos = {int(x): i for i, x in enumerate(g)}
    ax, hl, r = [], [], []
    for x in g:
      t, s = m.geom_type[x], m.geom_size[x]
      if t == T.mjGEOM_CAPSULE:
        ax.append(2), hl.append(s[1]), r.append(s[0])
      elif t == T.mjGEOM_SPHERE:
        ax.append(2), hl.append(0.0), r.append(s[0])
      elif t == T.mjGEOM_ELLIPSOID:
        k = int(np.argmax(s))
        rr = float(max(s[j] for j in range(3) if j != k))
        ax.append(k), hl.append(float(s[k]) - rr), r.append(rr)
      else:
        raise ValueError(f"leg geom {m.geom(x).name}: type {t} has no capsule form")
    self.g, self.ax, self.hl, self.r = g, np.array(ax), np.array(hl), np.array(r)
    self.ia = np.array([pos[int(a)] for a in pairs[:, 0]])
    self.ib = np.array([pos[int(b)] for b in pairs[:, 1]])

  def dist(self, d):
    """Signed distance per pair at the pose in d (geom_xpos / geom_xmat after mj_kinematics)."""
    X = d.geom_xpos[self.g]
    R = d.geom_xmat[self.g].reshape(-1, 3, 3)
    u = R[np.arange(len(self.g)), :, self.ax] * self.hl[:, None]
    p0, p1 = X - u, X + u
    return seg_dist(p0[self.ia], p1[self.ia], p0[self.ib], p1[self.ib]) - self.r[self.ia] - self.r[self.ib]


def plant_targets(mm, q_mid, side, boxes, floor):
  """The stance repair's targets of one foot: {foot point index: xyz} of its touching sole points (within
  CONTACT_BAND of its lowest one) in the pose q_mid, each on the support surface below it (mocap2myo.scenes
  surface_z + floor)."""
  mm.markers(q_mid)
  fp = mm.foot_points()
  idx = [i for i, k in enumerate(mm.fp_kind) if k[0] == side]
  zmin = fp[idx, 2].min()
  touch = [i for i in idx if fp[i, 2] <= zmin + CONTACT_BAND]
  xy = fp[touch, :2]
  z = surface_z(xy, boxes) + floor
  return {i: np.r_[xy[j], z[j]] for j, i in enumerate(touch)}


def window_traj(tr, Q_ref, Q2, a, b, gid, scene, max_nfev=100, w_contact=W_CONTACT, other=None, plant=None,
                legcaps=None):
  """Frames a..b of Q2 solved as ONE trajectory problem (module docstring). tr: the trial's
  mocap2myo.postik.Tracker (its model, data markers, floor, stance anchors and settings); per frame the IK's
  tracking terms and the support contact of the geoms gid (sole / hand) through scene.lowest
  (mocap2myo.scenes.Support, its floor = tr.floor); per step the joint speed hinge and smoothing, and P4's
  continuity criteria as hinges, with the frames a - 1 / b + 1 (and a - 2 / b + 2 for the root velocity and
  the joint acceleration) fixed. A window at the trial's first frame (a = 0) or last frame (b = T - 1) has no
  fixed frame on that side: its continuity terms are those with the frames it has.
  w_contact: weight of the support contact (penalty continuation: the caller raises it when a frame stays in).
  other: optional geoms (shins, knees, trunk ...) held no deeper than OTHER_IN inside the support.
  plant: optional {t: {foot point index: xyz}}: planted feet, per foot the centroid of the given sole points
  pulled to the centroid of the targets with the contact weight W_CONTACT.
  legcaps: optional LegCapsules of tr.mm: every frame's left / right leg pairs held no deeper than LEG_IN
  (hinge with the contact weight w_contact).
  Writes Q2[a:b + 1]; returns (largest tracked-body deviation from Q_ref, optimizer status)."""
  import scipy.optimize
  import scipy.sparse
  mm, rate, P = tr.mm, tr.rate, tr.P
  T = len(Q2)
  n, nf = b - a + 1, len(mm.free)
  nx = 6 + nf
  vmax = np.full(nf, 15.0 / rate)
  qrefs = [np.asarray(Q2[t, 3:7], float) for t in range(a, b + 1)]
  x0 = np.concatenate([np.r_[Q2[t, :3], 0.0, 0.0, 0.0, Q2[t, mm.adr]] for t in range(a, b + 1)])
  lo = np.tile(np.r_[[-np.inf] * 6, mm.lo], n)
  hi = np.tile(np.r_[[np.inf] * 6, mm.hi], n)
  x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
  has_a, has_b = int(a > 0), int(b < T - 1)  # a fixed frame before / after the window
  ns = n - 1 + has_a + has_b  # steps between consecutive frames of the window and its fixed neighbours
  ja, jb = ([Q2[a - 1, mm.adr]] if has_a else []), ([Q2[b + 1, mm.adr]] if has_b else [])
  ja2 = Q2[max(a - 2, 0):a, mm.adr]
  jb2 = Q2[b + 1:min(b + 3, T), mm.adr]
  Ma = [mm.markers(Q2[a - 1]).copy()] if has_a else []
  Mb = [mm.markers(Q2[b + 1]).copy()] if has_b else []
  ra = Q2[max(a - 2, 0):a, :3]
  rb = Q2[b + 1:min(b + 3, T), :3]
  w = np.sqrt(mm.w)[:, None]
  nmk = len(mm.ms.LABELS)
  mtp, mtp_w = mm.mtp, float(tr.a.get("mtp_prior") or 0.0)
  D = P[max(a - 2, 0):min(b + 3, T)]  # data markers over the window and its fixed neighbours
  Dd = np.linalg.norm(np.diff(D, axis=0), axis=-1)  # data marker steps (NaN unseen)
  pel = list(mm.ms.PELVIS)
  vp = np.diff(np.nanmean(D[:, pel], axis=1), axis=0) * rate
  dvp = np.linalg.norm(np.diff(vp, axis=0), axis=1)
  off = a - max(a - 2, 0)  # index of frame a in D
  con = [tr.contact(t) for t in range(a, b + 1)]
  ok_m = [~np.isnan(P[t, :, 0]) & mm.active for t in range(a, b + 1)]
  sides = {sd: [i for i, k in enumerate(mm.fp_kind) if k[0] == sd] for sd in "lr"}
  na = [sum(1 for sd in "lr" if any(i in c["anchors"] for i in sides[sd])) for c in con]
  other = np.zeros(0, int) if other is None else np.asarray(other, int)
  plant = plant or {}
  npl = [sum(1 for sd in "lr" if any(i in plant.get(t, {}) for i in sides[sd])) for t in range(a, b + 1)]
  nlg = 0 if legcaps is None else len(legcaps.ia)
  nr_f = [nmk * 3 + len(mm.fp_kind) + len(gid) + len(other) + len(mtp) + 3 * na[k] + 3 * npl[k] + nlg for k in range(n)]

  def frame_res(k, x):
    t = a + k
    q = mm.pose(x, qrefs[k])
    M = mm.markers(q).copy()
    e = np.where(ok_m[k][:, None], (M - np.nan_to_num(P[t])) * w, 0.0)
    nrm = np.linalg.norm(e, axis=1, keepdims=True)
    f = mk.LOST_DIST
    rn = np.where(mm.ms.PELVIS_MASK[:, None], nrm, f * np.sqrt(np.log1p((nrm / f) ** 2)))
    e = e * (rn / np.maximum(nrm, 1e-12))
    fp = mm.foot_points()
    r = [e.ravel(), W_CONTACT * np.minimum(fp[:, 2] - tr.floor, 0.0),
         w_contact * np.minimum(scene.lowest(mm.m, mm.d, gid) - tr.floor, 0.0),
         (W_CONTACT * np.minimum(scene.lowest(mm.m, mm.d, other) - tr.floor + OTHER_IN, 0.0) if len(other)
          else np.zeros(0)),
         mtp_w * (x[6 + mtp] - mm.mtp_q0)]
    if nlg:
      r.append(w_contact * np.minimum(legcaps.dist(mm.d) + LEG_IN, 0.0))
    pt = plant.get(t, {})
    for sd in "lr":
      sel = [i for i in sides[sd] if i in pt]
      if sel:
        r.append(W_CONTACT * (fp[sel].mean(0) - np.mean([pt[i] for i in sel], 0)))
    c = con[k]
    for sd in "lr":
      sel = [i for i in sides[sd] if i in c["anchors"]]
      if sel:
        r.append(c["w_anchor"] * (fp[sel].mean(0) - np.mean([c["anchors"][i] for i in sel], 0)))
    return np.concatenate(r), M, q[:3]

  def assemble(X, fr):
    r = [f[0] for f in fr]
    J = np.vstack(ja + [X[:, 6:]] + jb)
    dj = np.diff(J, axis=0)
    r.append((W_SPEED * np.maximum(np.abs(dj) - vmax, 0.0)).ravel())
    r.append((W_SMOOTH * dj).ravel())
    J2 = np.vstack([ja2, X[:, 6:], jb2])
    acc = np.abs(np.diff(J2, 2, axis=0)) * rate ** 2
    r.append((W_ACC * np.maximum(acc - ACC_IN, 0.0)).ravel())
    M = np.stack(Ma + [f[1] for f in fr] + Mb)
    dm = np.linalg.norm(np.diff(M, axis=0), axis=-1)  # ns steps
    dd = Dd[off - has_a:off - has_a + ns]
    r.append((W_JUMP * np.where(np.isnan(dd), 0.0, np.maximum(dm - np.nan_to_num(dd) - JUMP_IN, 0.0))).ravel())
    R = np.vstack([ra] + [f[2] for f in fr] + [rb])
    v = np.diff(R, axis=0) * rate
    dv = np.linalg.norm(np.diff(v, axis=0), axis=1)
    s0 = off - len(ra)  # D index of R[0]
    dvd = dvp[s0:s0 + len(dv)]
    r.append(W_DV * np.maximum(dv - np.nan_to_num(dvd, nan=np.inf) - DV_IN, 0.0))
    return np.concatenate(r)

  def res(X):
    X = X.reshape(n, nx)
    return assemble(X, [frame_res(k, X[k]) for k in range(n)])

  # Row blocks of assemble() and the frames each row depends on (at most 3 consecutive frames): the forward
  # differences of frames 3 apart are evaluated in ONE assemble (their rows are disjoint) -- the same Jacobian
  # as one variable at a time, with 3 nx instead of n nx assembles (otherwise the solve is O(n^2) in assemble).
  la2, lb2, lra, lrb = len(ja2), len(jb2), len(ra), len(rb)
  off1 = np.r_[0, np.cumsum(nr_f)]
  S0 = off1[-1]
  S1 = S0 + ns * nf
  A0 = S1 + ns * nf
  LA = la2 + n + lb2 - 2  # acc rows (blocks of nf)
  JM = A0 + LA * nf
  DV = JM + ns * nmk
  LD = lra + n + lrb - 2  # dv rows

  def rows_of(k):
    r = [np.arange(off1[k], off1[k + 1])]
    for s_ in (k - 1 + has_a, k + has_a):  # the steps into and out of frame k
      if not 0 <= s_ < ns:
        continue
      r += [np.arange(S0 + s_ * nf, S0 + (s_ + 1) * nf), np.arange(S1 + s_ * nf, S1 + (s_ + 1) * nf),
            np.arange(JM + s_ * nmk, JM + (s_ + 1) * nmk)]
    for q in range(max(k + la2 - 2, 0), min(k + la2, LA - 1) + 1):
      r.append(np.arange(A0 + q * nf, A0 + (q + 1) * nf))
    for q in range(max(k + lra - 2, 0), min(k + lra, LD - 1) + 1):
      r.append(np.array([DV + q]))
    return np.concatenate(r)

  ROWS = [rows_of(k) for k in range(n)]

  def jac(Xf):
    """Forward differences per variable (scipy's step sqrt(eps) max(1, |x|), flipped at an upper bound); frames k, k+3,
    k+6, ... are perturbed together: each is re-evaluated (one FK), the residual re-assembled once, and each frame's
    column read from its own rows (disjoint)."""
    X = Xf.reshape(n, nx)
    fr = [frame_res(k, X[k]) for k in range(n)]
    r0 = assemble(X, fr)
    I, Jc, V = [], [], []
    eps = np.sqrt(np.finfo(float).eps)
    for g in range(3):
      ks = range(g, n, 3)
      for i in range(nx):
        Xp = X.copy()
        frp = list(fr)
        hs = {}
        for k in ks:
          x = X[k, i]
          h = eps * max(1.0, abs(x))
          if x + h > hi[k * nx + i]:
            h = -h
          Xp[k, i] = x + h
          hs[k] = h
          frp[k] = frame_res(k, Xp[k])
        d = assemble(Xp, frp) - r0
        for k in ks:
          rk = ROWS[k]
          dr = d[rk] / hs[k]
          nz = np.flatnonzero(dr)
          I.append(rk[nz]), Jc.append(np.full(len(nz), k * nx + i)), V.append(dr[nz])
    I, Jc, V = np.concatenate(I), np.concatenate(Jc), np.concatenate(V)
    return scipy.sparse.csr_matrix((V, (I, Jc)), shape=(len(r0), n * nx))

  sol = scipy.optimize.least_squares(res, x0, jac=jac, bounds=(lo, hi), xtol=1e-6, ftol=1e-6,
                                     max_nfev=max_nfev, tr_solver="lsmr")
  X = sol.x.reshape(n, nx)
  dev = 0.0
  for k, t in enumerate(range(a, b + 1)):
    q = mm.pose(X[k], qrefs[k])
    dev = max(dev, body_deviation(mm, Q_ref[t], q))
    Q2[t] = q
  return dev, int(sol.status)
