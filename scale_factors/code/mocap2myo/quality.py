"""Checks of a solved trial and of a motion clip: the physical checks (P1, P2, P4) that the export cuts by and the
repair stage repairs, and the quality criteria of a clip as a training set holds it.

Physical checks (check; per IK frame, heights relative to the support: the floor z = floor and, with a scene,
mocap2myo.scenes.Support, the boxes on it):
  P1 penetration: the lowest point of the sole collision geoms (the profile's sole bodies) and of the hand
     collision geoms (metacarpal bodies) >= -PEN (2 cm, the floor tolerance of the checks).
  P2 floating: an airborne phase (every collision geom > AIR (5 cm) above the support) lasts <= MAX_AIR_S
     (1 s) and the whole-body centre of mass follows a ballistic parabola (vertical acceleration -g) to
     BALLISTIC_TOL (5 cm).
  P4 continuity: every IK joint (hinge argument) moves <= JOINT_V (the IK's 15 rad/s speed bound x 1.5) per
     frame; no model marker moves more than its data marker + JUMP (3 cm) in one frame; the root's velocity
     change in one frame <= that of the pelvis markers' centroid + ROOT_DV (1 m/s).

Quality criteria of a clip (clip_checks, marker_metrics, failed): the clip is checked as the export writes it
(root position and orientation, joint angles at the export's rate, the floor at z = 0, the clip's scene boxes)
on the IK's model (Body), by forward kinematics of every frame, and against the IK's
marker distances over the clip's frames. clip_checks also returns per-frame masks of the criteria that the
repair stage locates its windows by. A criterion whose bodies the model lacks (the hands, the forearm and leg
pairs of D5) does not apply to it.
Kinematic metrics (heights above the support: min(lowest z, signed distance to the boxes,
mocap2myo.scenes.GeomBoxDistance)):
  feet / floor: per frame the lowest point of each foot's collision geoms, of the hands and of every
    collision geom, and the whole-body centre of mass; stance phases (a foot still, < STANCE_V
    horizontally and vertically, for >= STANCE_MIN_S while it is the body's lowest point, within
    1 cm), their median height; airborne phases; the support slide: the feet carry the body and every
    foot on the floor (< TOL and vertically still) slips at its material contact point (the point of
    each foot geom that is lowest at frame t, followed into frame t + 1: rolling about it is no slip).
  joints: range, finite-difference speed and acceleration of the independent joints (not the first
    joint of a joint equality: the coupled joints follow their driver).
  root: speed, acceleration, angular speed.
  self-penetration every rate / 10 frames: mj_geomDistance of forearm / hand geoms against trunk, head,
    legs and the other forearm / hand, and of the left against the right leg geoms.
Marker metrics (marker_metrics): the body markers' true model-marker distances (the post-IK stage's
  marker_dist), lost-limb frames (>= 2 of a limb's markers > 6 cm, mocap2myo.ik.LOST_N / LOST_DIST;
  range-gap frames included), range-gap and chart-transition frames.

Criteria (CRITERIA, failed; a clip fails on any one). Every threshold is a gate the pipeline already uses or
follows from a physical / signal argument, none from training results:
  A1 marker median > 10 mm, A2 p95 of the marker distances > 40 mm: per-trial gates of the IK QA
     (OpenSim's guidance: max marker error < 2-4 cm, RMS < 2 cm), applied to the clip's own frames.
  B1 limb lost > 0.2 s in total: the export's lost-limb cut (0.2 s; gaps up to 0.2 s are what a spline
     fills, Howarth & Callaghan 2010), summed over the short stretches the cut keeps.
  B2 range-gap frames > 0.2 s: there the reference is not what the markers say.
  C1 an airborne phase (every geom > 2 cm up) longer than 1 s or whose centre of mass is not ballistic
     to 2 cm: P2 with the 2 cm floor tolerance; a real flight is a parabola.
  C2 a stance whose median height is > 2 cm: the floor tolerance, used symmetrically.
  C3 sole or hand < -2 cm, any other geom < -5 cm: P1; kneeling shins sit ~4 cm in the floor
     by the model's capsule geometry, hence 5 cm for the other geoms.
  C4 a support slide >= 0.1 s faster than 0.2 m/s: the foot-skating speed and contact duration of the
     checks (a swing foot skimming the floor at walking speed is no support, so no slide).
  D1 an independent joint > 1 deg outside its range.
  D2 a joint faster than 22.5 rad/s: P4's bound (the IK's 15 rad/s x 1.5).
  D3 a joint acceleration > 2 pi x 6 Hz x 22.5 rad/s = 848 rad/s^2: the Bernstein bound of a signal
     band-limited to 6 Hz (the marker low-pass) with that speed; above it is an IK kink.
  D4 root speed > 10 m/s, acceleration > 100 m/s^2 or angular speed > 40 rad/s: teleports.
  D5 a forearm / hand / leg geom > 6 cm inside a non-adjacent body geom (the collision capsules are
     coarse: touching thighs, hands on the belly overlap by a few cm).
  E1 shorter than the export's shortest clip (min_s, M2M_EXPORT_MIN_S); the export keeps no shorter piece.
"""

from __future__ import annotations

import mujoco
import numpy as np

from mocap2myo.scenes import GeomBoxDistance

G = 9.81
# physical checks
PEN, AIR, MAX_AIR_S, BALLISTIC_TOL = 0.02, 0.05, 1.0, 0.05
JOINT_V, JUMP, ROOT_DV = 15.0 * 1.5, 0.03, 1.0
HAND_BODIES = ("firstmc", "secondmc", "thirdmc", "fourthmc", "fifthmc")
# quality criteria
TOL = 0.02          # floor tolerance (m): P1's, used symmetrically
STANCE_V = 0.10     # a still foot: its lowest geom moves < 0.1 m/s horizontally and vertically
STANCE_MIN_S = 0.2  # ... for >= 0.2 s
CONTACT_MIN_S = 0.1  # a slide lasts >= 0.1 s
JOINT_A = 2 * np.pi * 6 * JOINT_V  # D3 (rad/s^2)
FINGER_BODIES = ("ph_", "thumb")  # body names of the finger bones contain these (the quality checks skip them)
LEG_BODIES = ("femur", "tibia", "calcn", "toes")  # D5's leg geoms (and the repair's leg separation)

# (name, metric source, rule) of the criteria above; E1 is applied by failed()
CRITERIA = [
  ("A1_marker_median", "ik", lambda k: k["ik_med_mm"] > 10.0),
  ("A2_marker_frames", "ik", lambda k: k["ik_p95_mm"] > 40.0),
  ("B1_limb_lost", "ik", lambda k: k["ik_lost_s"] > 0.2),
  ("B2_range_gap", "ik", lambda k: k["ik_range_gap_s"] > 0.2),
  ("C1_hover", "kin", lambda k: k["hover_bad_s"] > 0.0),
  ("C2_stance_float", "kin", lambda k: k["stance_float_s"] > 0.0),
  ("C3_penetration", "kin", lambda k: (k["pen_sole_s"] > 0) | (k["pen_hand_s"] > 0) | (k["pen_other5_s"] > 0)),
  ("C4_foot_slide", "kin", lambda k: k["slide_s"] > 0.0),
  ("D1_joint_limit", "kin", lambda k: k["lim_viol_max_deg"] > 1.0),
  ("D2_joint_speed", "kin", lambda k: k["qvel_max"] > JOINT_V),
  ("D3_joint_accel", "kin", lambda k: k["qacc_max"] > JOINT_A),
  ("D4_root", "kin", lambda k: (k["root_v_max"] > 10.0) | (k["root_a_max"] > 100.0) | (k["root_w_max"] > 40.0)),
  ("D5_self_penetration", "kin", lambda k: k["selfpen_max_cm"] > 6.0),
]


def runs(mask):
  """[(a, b)] of the runs of True in a 1-D bool array (b exclusive)."""
  d = np.diff(np.r_[0, mask.astype(int), 0])
  return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def widen(mask, n):
  """A 1-D bool array with every run of True extended by n frames on each side."""
  return np.convolve(mask.astype(int), np.ones(2 * n + 1, int), "same") > 0


def ballistic_res(z, rate):
  """Largest deviation of z from the best-fitting free-fall parabola (vertical acceleration -g)."""
  t = np.arange(len(z)) / rate
  y = z + 0.5 * G * t ** 2
  A = np.c_[np.ones_like(t), t]
  c, *_ = np.linalg.lstsq(A, y, rcond=None)
  return float(np.abs(A @ c - y).max())


# --- physical checks -----------------------------------------------------------------------------


def lowest_z(m, d, gid):
  """Lowest z of each geom in gid (sphere, capsule, cylinder, ellipsoid, box; others: centre - rbound)."""
  if not len(gid):
    return np.full(0, np.inf)
  c = d.geom_xpos[gid]
  R2 = d.geom_xmat[gid].reshape(-1, 3, 3)[:, 2, :]  # third row: z of the geom's axes
  sz, ty = m.geom_size[gid], m.geom_type[gid]
  T = mujoco.mjtGeom
  out = c[:, 2] - m.geom_rbound[gid]
  k = ty == T.mjGEOM_SPHERE
  out[k] = c[k, 2] - sz[k, 0]
  k = ty == T.mjGEOM_CAPSULE
  out[k] = c[k, 2] - sz[k, 0] - sz[k, 1] * np.abs(R2[k, 2])
  k = ty == T.mjGEOM_CYLINDER
  out[k] = c[k, 2] - sz[k, 1] * np.abs(R2[k, 2]) - sz[k, 0] * np.hypot(R2[k, 0], R2[k, 1])
  k = ty == T.mjGEOM_ELLIPSOID
  out[k] = c[k, 2] - np.sqrt(np.sum((R2[k] * sz[k]) ** 2, 1))
  k = ty == T.mjGEOM_BOX
  out[k] = c[k, 2] - np.sum(np.abs(R2[k]) * sz[k], 1)
  return out


def collision_geoms(m, bodies=None):
  """The collision geoms of model m, in index order; only those of the named bodies if given."""
  col = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
  if bodies is None:
    return col
  names = set(bodies)
  return [g for g in col if m.body(m.geom_bodyid[g]).name in names]


def finger_geoms(m):
  """The collision geoms of the finger bones (FINGER_BODIES)."""
  return [g for g in collision_geoms(m) if any(k in m.body(m.geom_bodyid[g]).name for k in FINGER_BODIES)]


def leg_pairs(m):
  """[(left geom, right geom)] of the leg-vs-leg pairs in model m (collision geoms of LEG_BODIES_<side>)."""
  leg = {s: collision_geoms(m, [f"{b}_{s}" for b in LEG_BODIES]) for s in "lr"}
  return np.array([(a, b) for a in leg["l"] for b in leg["r"]], int).reshape(-1, 2)


def geom_groups(m, sole_bodies):
  """Collision geoms: sole (sole_bodies), hand (HAND_BODIES, _l / _r), all."""
  return dict(sole=np.array(collision_geoms(m, sole_bodies), int),
              hand=np.array(collision_geoms(m, [f"{b}_{s}" for b in HAND_BODIES for s in "lr"]), int),
              all=np.array(collision_geoms(m), int))


def per_frame(m, Q, groups, scene=None):
  """Per frame: lowest sole / hand / any geom z (with a scene: above its support, Support.lowest), whole-body
  CoM [T, 3] (mj_kinematics + mj_comPos)."""
  lowest = lowest_z if scene is None else scene.lowest
  d = mujoco.MjData(m)
  T = len(Q)
  low = {k: np.empty(T) for k in ("sole", "hand", "all")}
  com = np.empty((T, 3))
  for t in range(T):
    d.qpos[:] = Q[t]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    for k in low:
      low[k][t] = lowest(m, d, groups[k]).min() if len(groups[k]) else np.inf
    com[t] = d.subtree_com[0]  # the whole model (world body's subtree)
  return low, com


def check(m, Q, rate, floor, groups, model_markers, data_markers, pelvis, hinge, scene=None):
  """Frames failing P1 / P2 / P4 (bool [T] each) and the lowest heights. Q [T, nq] solved frames (a stretch);
  model_markers / data_markers [T, n, 3] (P4 marker jumps; NaN = unseen), pelvis (marker indices),
  hinge (qpos addresses of the hinge joints), scene (optional, mocap2myo.scenes.Support: the floor and its
  boxes)."""
  T = len(Q)
  low, com = per_frame(m, Q, groups, scene)
  for k in low:
    low[k] = low[k] - floor
  p1 = (low["sole"] < -PEN) | (low["hand"] < -PEN)
  p2 = np.zeros(T, bool)
  for a, b in runs(low["all"] > AIR):
    res = ballistic_res(com[a:b, 2], rate) if b - a >= 3 else 0.0
    if (b - a) / rate > MAX_AIR_S or res > BALLISTIC_TOL:
      p2[a:b] = True
  p4 = np.zeros(T, bool)
  if T > 1:
    step = np.abs(np.diff(Q[:, hinge], axis=0)) * rate
    p4[1:] |= (step > JOINT_V).any(1)
    dm = np.linalg.norm(np.diff(model_markers, axis=0), axis=-1)
    dd = np.linalg.norm(np.diff(data_markers, axis=0), axis=-1)
    p4[1:] |= np.nanmax(np.where(np.isnan(dd), -np.inf, dm - dd), axis=1) > JUMP
  if T > 2:
    v_root = np.diff(Q[:, :3], axis=0) * rate
    v_pel = np.diff(np.nanmean(data_markers[:, pelvis], axis=1), axis=0) * rate
    dv = np.linalg.norm(np.diff(v_root, axis=0), axis=1) - np.linalg.norm(np.diff(v_pel, axis=0), axis=1)
    p4[2:] |= np.nan_to_num(dv, nan=0.0) > ROOT_DV
  return dict(p1=p1, p2=p2, p4=p4, low_sole=low["sole"], low_hand=low["hand"], low_all=low["all"])


# --- quality criteria of a clip ------------------------------------------------------------------


def material_slip(m, gids, X, R):
  """Horizontal displacement from frame t to t + 1 of the material point of each geom that is its lowest point
  at frame t (no-slip rolling about it gives 0; the geometric lowest point of a rolling heel moves). Capsules and
  ellipsoids (the foot geoms). X [T, n, 3], R [T, n, 3, 3] -> [T - 1, n]."""
  u = -R[:-1, :, 2, :]  # world -z in each geom frame (R[2, :] = world z of the local axes)
  sz = m.geom_size[gids]
  ty = m.geom_type[gids]
  p = np.empty_like(u)
  for j in range(len(gids)):
    if ty[j] == mujoco.mjtGeom.mjGEOM_CAPSULE:
      p[:, j] = sz[j, 0] * u[:, j]
      p[:, j, 2] += sz[j, 1] * np.sign(u[:, j, 2])
    else:  # ellipsoid support point
      a2u = sz[j] ** 2 * u[:, j]
      p[:, j] = a2u / np.linalg.norm(sz[j] * u[:, j], axis=-1, keepdims=True)
  w0 = X[:-1] + np.einsum("tnij,tnj->tni", R[:-1], p)
  w1 = X[1:] + np.einsum("tnij,tnj->tni", R[1:], p)
  return np.linalg.norm((w1 - w0)[..., :2], axis=-1)


class Body:
  """The model the kinematic checks run on (the IK's): a MuJoCo model whose first joint is the free root, a
  clip's joint angles those of its other joints in its order (qpos[7:]; joint_names)."""

  def __init__(self, m):
    if m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
      raise ValueError("quality body: the first joint must be the free root")
    self.m, self.d = m, mujoco.MjData(m)
    jn = [m.joint(j).name for j in range(1, m.njnt)]
    self.joint_names = jn
    self.adr = np.array([m.jnt_qposadr[m.joint(n).id] for n in jn])
    col = collision_geoms(m)
    self.feet = {s: collision_geoms(m, (f"calcn_{s}", f"toes_{s}")) for s in "lr"}
    hands = collision_geoms(m, [f"{b}_{s}" for b in HAND_BODIES for s in "lr"])
    skip = set(self.feet["l"] + self.feet["r"] + hands + finger_geoms(m))
    self.hands = np.array(hands, int)
    self.other = np.array([g for g in col if g not in skip], int)
    self.all = np.array(col, int)
    coupled = {int(m.eq_obj1id[e]) for e in range(m.neq) if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT}
    self.ind = np.array([k for k, n in enumerate(jn) if m.joint(n).id not in coupled])
    self.rng = np.array([m.jnt_range[m.joint(n).id] for n in jn])
    self.lim = np.array([bool(m.jnt_limited[m.joint(n).id]) for n in jn])
    # self-penetration pairs: forearm / hand vs trunk, head, legs, other forearm / hand; leg vs other leg
    arm = {s: collision_geoms(m, [f"{b}_{s}" for b in ("ulna", "radius", "thirdmc", "secondmc", "fourthmc")])
           for s in "lr"}
    trunk = collision_geoms(m, ("thorax", "torso", "pelvis", "head", "neck"))
    leg = {s: collision_geoms(m, [f"{b}_{s}" for b in LEG_BODIES]) for s in "lr"}
    pairs = []
    for s in "lr":
      pairs += [(a, b) for a in arm[s] for b in trunk + leg["l"] + leg["r"]]
    pairs += [(a, b) for a in arm["l"] for b in arm["r"]]
    self.pairs = np.r_[np.array(pairs, int).reshape(-1, 2), leg_pairs(m)]
    self.dist = GeomBoxDistance(m)

  def low(self, gid, boxes):
    """Per geom the height of its lowest point above the support (the floor z = 0 and the boxes)."""
    lz = lowest_z(self.m, self.d, gid)
    return np.minimum(lz, self.dist(self.d, gid, boxes)) if len(boxes) else lz


def clip_checks(body, rp, rq, qj, rate, boxes=(), masks=False):
  """Kinematic metrics of one clip (module docstring): root position [L, 3], orientation [L, 4] (w, x, y, z)
  and joint angles [L, n] (qpos[7:] of body.m) at `rate`, the floor at z = 0, boxes [K, 8] in the clip's
  frame (mocap2myo.scenes). masks: also per frame c1 hover, c2 stance float, c3 penetration, c4 slide, d3 joint
  acceleration (the frames the metrics sum up) and per foot its still and sliding runs [(side, a, b, kind,
  value)] (kind "stance", "float" or "slide"). Returns (metrics, masks or None)."""
  m, d = body.m, body.d
  boxes = np.asarray(boxes, np.float64).reshape(-1, 8)
  rp, rq, qj = (np.asarray(x, np.float64) for x in (rp, rq, qj))
  L = len(rp)
  fl = {k: np.empty((L, len(body.feet[k]))) for k in "lr"}
  fxy = {k: np.empty((L, len(body.feet[k]), 2)) for k in "lr"}
  fx3 = {k: np.empty((L, len(body.feet[k]), 3)) for k in "lr"}
  fR = {k: np.empty((L, len(body.feet[k]), 3, 3)) for k in "lr"}
  hand, oth, allz = np.full(L, np.nan), np.empty(L), np.empty(L)  # hand: NaN for a body without hands
  com = np.empty(L)
  sub = np.arange(0, L, max(1, int(round(rate / 10))))
  pen = np.full(len(sub), np.inf)
  ft = np.zeros(6)
  k_sub = 0
  for t in range(L):
    d.qpos[:3], d.qpos[3:7], d.qpos[body.adr] = rp[t], rq[t], qj[t]
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    for k in "lr":
      g = body.feet[k]
      fl[k][t] = body.low(np.array(g), boxes)
      fxy[k][t] = d.geom_xpos[g, :2]
      fx3[k][t] = d.geom_xpos[g]
      fR[k][t] = d.geom_xmat[g].reshape(-1, 3, 3)
    if len(body.hands):
      hand[t] = body.low(body.hands, boxes).min()
    oth[t] = body.low(body.other, boxes).min()
    allz[t] = body.low(body.all, boxes).min()
    com[t] = d.subtree_com[0, 2]
    if k_sub < len(sub) and sub[k_sub] == t:
      pen[k_sub] = min((mujoco.mj_geomDistance(m, d, int(a), int(b), 0.05, ft) for a, b in body.pairs),
                       default=np.nan)  # no pairs: D5 does not apply
      k_sub += 1
  fm = dict(c1=np.zeros(L, bool), c2=np.zeros(L, bool), c4=np.zeros(L, bool), d3=np.zeros(L, bool), runs=[])
  out = dict(seconds=(L - 1) / rate)
  sole = {k: fl[k].min(1) for k in "lr"}
  sole_both = np.minimum(sole["l"], sole["r"])
  out["sole_min_cm"] = 100 * sole_both.min()
  # penetration
  fm["c3"] = (sole_both < -TOL) | (hand < -TOL) | (oth < -0.05)
  out["pen_sole_s"] = float((sole_both < -TOL).sum() / rate)
  out["pen_hand_s"] = float((hand < -TOL).sum() / rate)
  out["hand_min_cm"] = 100 * float(hand.min())
  out["other_min_cm"] = 100 * float(oth.min())
  out["pen_other5_s"] = float((oth < -0.05).sum() / rate)
  # hover: every collision geom > TOL above the floor; bad if > 1 s or the CoM not ballistic to TOL
  hov_bad, hov_all, hov_max = 0, 0, 0.0
  for a, b in runs(allz > TOL):
    dur = (b - a) / rate
    hov_all += b - a
    res = ballistic_res(com[a:b], rate) if b - a >= 3 else 0.0
    if dur > 1.0 or res > TOL:
      hov_bad += b - a
      hov_max = max(hov_max, dur)
      fm["c1"][a:b] = True
  out["air_s"] = hov_all / rate
  out["hover_bad_s"] = hov_bad / rate
  out["hover_bad_max_s"] = hov_max
  # stance phases per foot: its lowest geom still (< STANCE_V) >= STANCE_MIN_S and the foot is the body's
  # lowest point (within 1 cm): its median height = where the body stands
  st_float, st_tot, st_h = 0, 0, []
  for k in "lr":
    j = fl[k].argmin(1)
    xy = fxy[k][np.arange(L), j]
    z = sole[k]
    vh = np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)] * rate
    vz = np.abs(np.r_[0, np.diff(z)]) * rate
    vh[1:][j[1:] != j[:-1]] = 0.0  # a switch of the lowest geom is not motion of a point
    still = (vh < STANCE_V) & (vz < STANCE_V) & (z <= allz + 0.01)
    for a, b in runs(still):
      if (b - a) / rate >= STANCE_MIN_S:
        h = float(np.median(z[a:b]))
        st_h.append(h)
        st_tot += b - a
        st_float += (b - a) * (h > TOL)
        fm["runs"].append((k, int(a), int(b), "float" if h > TOL else "stance", h))
        fm["c2"][a:b] |= h > TOL
  out["stance_s"] = st_tot / rate
  out["stance_float_s"] = st_float / rate
  out["stance_h_max_cm"] = 100 * float(np.max(st_h)) if st_h else np.nan
  # support slide: the feet carry the body (a foot is its lowest point, within 1 cm) and every foot on the
  # floor (< TOL and vertically still, < STANCE_V) moves horizontally > 0.2 m/s (a foot's speed: the
  # smallest over its geoms within 1 cm of its lowest point, so a pivot about a still point is no slide)
  vf, low = {}, {}
  for k in "lr":
    near = fl[k] <= sole[k][:, None] + 0.01
    v = np.r_[np.zeros((1, fl[k].shape[1])), material_slip(m, body.feet[k], fx3[k], fR[k]) * rate]
    vf[k] = np.where(near & np.r_[np.zeros((1, near.shape[1]), bool), near[:-1]], v, np.inf).min(1)
    low[k] = (sole[k] < TOL) & (np.abs(np.r_[0, np.diff(sole[k])]) * rate < STANCE_V)
  sup = (low["l"] | low["r"]) & (sole_both <= allz + 0.01)
  vmin = np.minimum(np.where(low["l"], vf["l"], np.inf), np.where(low["r"], vf["r"], np.inf))
  slide = sup & (vmin > 0.2) & np.isfinite(vmin)
  sl, sl_v = 0, []
  for a, b in runs(slide):
    if (b - a) / rate >= CONTACT_MIN_S:
      sl += b - a
      sl_v.append(float(np.median(vmin[a:b])))
      fm["c4"][a:b] = True
      fm["runs"] += [(k, int(a), int(b), "slide", sl_v[-1]) for k in "lr" if low[k][a:b].any()]
  out["support_s"] = float(sup.sum() / rate)
  out["slide_s"] = sl / rate
  out["slide_v_max"] = max(sl_v) if sl_v else 0.0
  # joints (independent ones)
  ind = body.ind
  q = qj[:, ind]
  lo, hi = body.rng[ind, 0], body.rng[ind, 1]
  limd = np.where(body.lim[ind], np.maximum(lo - q, q - hi), -np.inf).max(1)
  out["lim_viol_max_deg"] = float(np.degrees(max(limd.max(), 0)))
  qd = np.diff(q, axis=0) * rate
  qdd = np.diff(q, 2, axis=0) * rate ** 2
  out["qvel_max"] = float(np.abs(qd).max()) if len(qd) else 0.0
  out["qacc_max"] = float(np.abs(qdd).max()) if len(qdd) else 0.0
  out["qacc_worst_joint"] = body.joint_names[int(ind[int(np.argmax(np.abs(qdd).max(0)))])] if len(qdd) else ""
  if L > 2:
    fm["d3"][1:-1] = np.abs(np.diff(q, 2, axis=0)).max(1) * rate ** 2 > JOINT_A
  # root
  v = np.diff(rp, axis=0) * rate
  a = np.diff(rp, 2, axis=0) * rate ** 2
  out["root_v_max"] = float(np.linalg.norm(v, axis=1).max()) if len(v) else 0.0
  out["root_a_max"] = float(np.linalg.norm(a, axis=1).max()) if len(a) else 0.0
  dots = np.abs((rq[1:] * rq[:-1]).sum(1)).clip(0, 1)
  out["root_w_max"] = float((2 * np.arccos(dots) * rate).max()) if len(dots) else 0.0
  # self-penetration (rate / 10 frames apart)
  out["selfpen_max_cm"] = float(-100 * pen.min()) if len(pen) else 0.0
  out["selfpen3_s"] = float((pen < -0.03).sum() / 10.0)
  return out, (fm if masks else None)


def marker_metrics(D, labels, active, range_gap, chart_transition, rate, s0, s1, ms):
  """Marker metrics of the IK frames [s0, s1) (module docstring): D [T, n] the true marker distances
  (NaN unseen), labels / active of the IK file, range_gap [T, 4], chart_transition [T, 2], ms the marker set."""
  from mocap2myo.postik import limb_markers, lost_from
  labels = [str(x) for x in labels]
  anyl = np.zeros(s1 - s0, bool)
  for v in lost_from(D[s0:s1], limb_markers(labels, active, ms)).values():
    anyl |= v
  Db = D[s0:s1][:, [i for i, lb in enumerate(labels) if lb not in ms.HEAD_LABELS]]
  rg, ct = range_gap.any(1)[s0:s1], chart_transition.any(1)[s0:s1]
  return dict(ik_med_mm=1e3 * float(np.nanmedian(Db)), ik_p95_mm=1e3 * float(np.nanpercentile(Db, 95)),
              ik_lost_s=float(anyl.sum() / rate), ik_range_gap_s=float(rg.sum() / rate),
              ik_transition_s=float(ct.sum() / rate))


def failed(metrics, min_s):
  """The criteria a clip fails, from its metrics (clip_checks + marker_metrics; the marker criteria are
  left out when the marker metrics are missing); min_s: E1's shortest clip (s)."""
  k = {a: np.asarray(v) for a, v in metrics.items()}
  out = [name for name, src, rule in CRITERIA if (src == "kin" or "ik_med_mm" in metrics) and bool(np.asarray(rule(k)))]
  return out + (["E1_short"] if metrics["seconds"] < min_s else [])
