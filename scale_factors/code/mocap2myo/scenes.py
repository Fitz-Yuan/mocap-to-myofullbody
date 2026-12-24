"""The support under a trial: the floor and the boxes of its scene, how high the model's collision geoms are
above it (the physical checks, the repair stage and the export), and the force plates' frame of a ramp.

Scene of a trial (read_scene): its rows in the box table M2M_SCENE_TABLE (CSV, one row per box; a trial
without rows, or no table: level ground): trial, box (0, 1, ... in order), kind (free text), x, y, z, hx, hy,
hz, yaw, pitch, and optionally floor_m (the same on every row of a trial). Box: centre (m), half sizes along
the box's axes u, v, n, world-from-box rotation Rz(yaw) Ry(pitch) (columns: u, v, the top normal n; a ramp
climbing along +u has pitch = -its slope), the format of TERRA's terrain boxes (github.com/amathislab/terra).
x, y are in the trial's IK frame (the lab frame times the subject's IK scale), z is measured from the trial's
floor (the export's frame, where the floor is z = 0). The floor is the table's floor_m when it has one (a
floor measured with the scene), else the post-IK stage's floor_m of the IK file. A trial whose one row has no
box had no scene that could be made: the repair leaves it and the export keeps none of it. Floats are read
back exactly as written (the shortest decimal that reads back to the value).

Force plates' frame (M2M_SCENE_PLATE_FRAME: a ramp with force plates in it, as in Vielemeyer et al. 2026): the
plates' corners (C3D FORCE_PLATFORM:CORNERS) give the ramp's plane (least squares through the corners: slope and
direction). The markers stage writes each trial in the frame where that plane is level (to_plate_frame), so the
IK's floor terms and the post-IK floor repair hold the soles on the ramp as on level ground, the repair and the
export's physical checks treat it as level ground, and the export rotates the clips back to the lab frame
(from_plate_frame), where the trial's boxes are (z from the lab floor x the IK scale).
"""

from __future__ import annotations

import csv
import functools

import numpy as np

CAPSULE_PIECES = 4  # a capsule is tested as this many pieces along its axis
TABLE_COLUMNS = ("trial", "box", "kind", "x", "y", "z", "hx", "hy", "hz", "yaw", "pitch")


@functools.lru_cache(maxsize=4)
def read_box_table(path):
  """A box table (module docstring): {trial: (boxes [[8 floats], ...] in the order of "box", or None for a trial
  without support geometry, floor_m or None)}. A malformed table raises ValueError."""
  out = {}
  with open(path, newline="") as f:
    rows = csv.DictReader(f)
    if tuple(rows.fieldnames or ())[:len(TABLE_COLUMNS)] != TABLE_COLUMNS:
      raise ValueError(f"{path}: the columns must be {','.join(TABLE_COLUMNS)}[,floor_m], not {rows.fieldnames}")
    for r in rows:
      t, floor = r["trial"], float(r["floor_m"]) if r.get("floor_m") else None
      if r["box"] == "":
        if t in out:
          raise ValueError(f"{path}: trial {t}: a row without a box beside its boxes")
        out[t] = (None, floor)
        continue
      boxes = out.setdefault(t, ([], floor))[0]
      if boxes is None or int(r["box"]) != len(boxes):
        raise ValueError(f"{path}: trial {t}: box {r['box']} out of order or beside a row without a box")
      boxes.append([float(r[c]) for c in TABLE_COLUMNS[3:]])
  return out


def read_scene(trial, table):
  """The scene of a trial in the box table `table` (module docstring): dict(boxes [K, 8] float64, floor_m (or
  None), fail (reason or None)), or None (level ground; also without a table)."""
  if not table or trial not in read_box_table(table):
    return None
  boxes, floor = read_box_table(table)[trial]
  return dict(boxes=np.asarray(boxes or [], np.float64).reshape(-1, 8), floor_m=floor,
              fail=None if boxes is not None else "no support geometry in the box table")


class Support:
  """The floor at height `floor` (IK frame) and boxes [K, 8] whose z is measured from that floor.
  lowest(m, d, gid): per geom the height of its lowest point on this support -- min(its lowest z,
  floor + its signed distance to the boxes, GeomBoxDistance) -- in the IK frame, as mocap2myo.quality's
  physical checks measure heights (z - floor is the clearance)."""

  def __init__(self, boxes, floor):
    self.boxes = np.asarray(boxes, np.float64).reshape(-1, 8)
    self.floor = float(floor)
    self._dist = {}

  def lowest(self, m, d, gid):
    from mocap2myo.quality import lowest_z
    low = lowest_z(m, d, gid)
    if not len(self.boxes) or not len(gid):
      return low
    if id(m) not in self._dist:
      self._dist[id(m)] = (m, GeomBoxDistance(m))
    b = self.boxes.copy()
    b[:, 2] += self.floor
    return np.minimum(low, self.floor + self._dist[id(m)][1](d, np.asarray(gid, int), b))


def surface_z(xy, boxes):
  """Support height (from the floor) under horizontal points xy [n, 2]: the highest box top face a
  vertical ray hits, else the floor 0."""
  z = np.zeros(len(xy))
  for b in np.asarray(boxes, float).reshape(-1, 8):
    e1, e2, e3 = box_axes(b[6], b[7])
    p0 = b[:3] + b[5] * e3
    if abs(e3[2]) < 1e-6:
      continue
    zt = p0[2] - (e3[0] * (xy[:, 0] - p0[0]) + e3[1] * (xy[:, 1] - p0[1])) / e3[2]
    hit = np.c_[xy, zt] - b[:3]
    inside = (np.abs(hit @ e1) <= b[3] + 1e-9) & (np.abs(hit @ e2) <= b[4] + 1e-9)
    z = np.where(inside, np.maximum(z, zt), z)
  return z


def box_axes(yaw, pitch):
  """The box's axes u (along the slope), v (lateral), n (top normal): the columns of Rz(yaw) Ry(pitch)."""
  cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
  return (np.array([cy * cp, sy * cp, -sp]), np.array([-sy, cy, 0.0]), np.array([cy * sp, sy * sp, cp]))


def box_sat_distance(C, ext_fn, boxes):
  """Signed distance [..., P] of pieces (centres C [..., P, 3], ext_fn(e) -> their half extents along e)
  to the union of the boxes: per box the separating-axis distance in the box's full frame (the norm of
  the positive separations outside, the largest (least negative) overlap inside)."""
  out = np.full(C.shape[:-1], np.inf)
  for b in np.asarray(boxes, float).reshape(-1, 8):
    axes = box_axes(b[6], b[7])
    sep = np.stack([np.abs(C @ e - b[0:3] @ e) - ext_fn(e) - half for e, half in zip(axes, b[3:6])], -1)
    d = np.where(sep.max(-1) > 0, np.linalg.norm(np.maximum(sep, 0.0), axis=-1), sep.max(-1))
    out = np.minimum(out, d)
  return out


class GeomBoxDistance:
  """Signed distance of collision geoms to a set of boxes in one pose: each geom as pieces (capsules split in
  CAPSULE_PIECES), box_sat_distance per piece, the minimum over a geom's pieces. dist(d, gids, boxes) ->
  [len(gids)] with d a MjData after mj_kinematics. Spheres, capsules, ellipsoids and boxes (other geom types
  raise ValueError)."""

  def __init__(self, m):
    self.m = m
    self.cache = {}

  def __call__(self, d, gids, boxes):
    m = self.m
    gids = np.asarray(gids, int)
    key = tuple(gids.tolist())
    if key not in self.cache:
      pg, pk, ps = [], [], []
      for g in gids:
        if m.geom_type[g] not in (2, 3, 4, 6):  # mjGEOM_SPHERE, _CAPSULE, _ELLIPSOID, _BOX
          raise ValueError(f"geom {m.geom(g).name}: type {m.geom_type[g]} has no box distance here")
        if m.geom_type[g] == 3:  # mjGEOM_CAPSULE
          s = np.linspace(-1, 1, CAPSULE_PIECES + 1)
          for i in range(CAPSULE_PIECES):
            pg.append(g), pk.append(0), ps.append((s[i], s[i + 1]))
        else:
          pg.append(g), pk.append(int(m.geom_type[g])), ps.append((0.0, 0.0))
      own = np.searchsorted(gids, pg) if np.all(np.diff(gids) > 0) else np.array([list(gids).index(g) for g in pg])
      self.cache[key] = (np.array(pg), np.array(pk), np.array(ps), own)
    pg, pk, ps, own = self.cache[key]
    sz = m.geom_size[pg]
    xp, xm = d.geom_xpos[pg], d.geom_xmat[pg].reshape(-1, 3, 3)
    mid, half = 0.5 * (ps[:, 0] + ps[:, 1]), 0.5 * (ps[:, 1] - ps[:, 0])
    ax = xm[:, :, 2] * sz[:, 1:2]
    C = xp + ax * mid[:, None]
    A = ax * half[:, None]

    def ext(e):
      loc = np.einsum("pji,j->pi", xm, e)
      return np.where(pk == 0, np.abs(A @ e) + sz[:, 0],
                      np.where(pk == 4, np.sqrt(((loc * sz) ** 2).sum(-1)),          # ellipsoid
                               np.where(pk == 6, (np.abs(loc) * sz).sum(-1), sz[:, 0])))  # box; sphere

    dp = box_sat_distance(C, ext, boxes)
    out = np.full(len(gids), np.inf)
    np.minimum.at(out, own, dp)
    return out


# --- the force plates' frame --------------------------------------------------------------------


def plate_frame(corners):
  """The frame in which the force plates are level: p' = R (p - c), with c the corners' centroid on the
  least-squares plane z = a + b x + c y through the corners [p, 4, 3] and R the smallest rotation taking the
  plane's normal n to +z. Returns (R, c)."""
  from scipy.spatial.transform import Rotation
  P = np.asarray(corners, float).reshape(-1, 3)
  coef, *_ = np.linalg.lstsq(np.c_[np.ones(len(P)), P[:, 0], P[:, 1]], P[:, 2], rcond=None)
  n = np.array([-coef[1], -coef[2], 1.0])
  n /= np.linalg.norm(n)
  c = P.mean(0)
  c[2] = coef[0] + coef[1] * c[0] + coef[2] * c[1]
  ax = np.cross(n, [0.0, 0.0, 1.0])
  s = np.linalg.norm(ax)
  ang = np.arctan2(s, n[2])
  R = Rotation.from_rotvec(ax / s * ang).as_matrix() if s > 1e-12 else np.eye(3)
  return R, c


def to_plate_frame(fields):
  """A trial's marker fields (the markers stage's arrays, lab frame) in the plates' frame: markers,
  force-plate centres of pressure and corners as points, forces as vectors; adds plate_frame_R and
  plate_frame_c (p' = R (p - c))."""
  R, c = plate_frame(fields["fp_corners"])
  out = dict(fields)
  for k in ("markers", "fp_cop", "fp_corners"):
    out[k] = ((fields[k] - c) @ R.T).astype(fields[k].dtype)
  out["fp_force"] = (fields["fp_force"] @ R.T).astype(fields["fp_force"].dtype)
  out.update(plate_frame_R=R, plate_frame_c=c)
  return out


def from_plate_frame(clip, R, c, sc, floor):
  """One exported clip (a dict of root_pos, gts [T, 3] / [T, B, 3] points; root_vel, gvs vectors;
  root_quat [T, 4] w x y z; the export's frame: the plates' frame x the IK scale sc, z - floor)
  back in the lab frame x sc (the lab floor at z = 0): p = R^T (p' + floor e_z) + sc c, v = R^T v',
  q = q(R^T) q'. Joint angles do not change. floor: the trial's floor to 0.1 mm (round(floor_m, 4), as the
  export's index records it). Returns the arrays in their dtypes."""
  from scipy.spatial.transform import Rotation
  off = R.T @ np.array([0.0, 0.0, floor]) + sc * c
  out = {k: v.copy() for k, v in clip.items()}
  for k in ("root_pos", "gts"):
    out[k][:] = clip[k] @ R + off          # (R^T p) = p @ R for row vectors
  for k in ("root_vel", "gvs"):
    out[k][:] = clip[k] @ R
  q = clip["root_quat"].astype(np.float64)
  rq = Rotation.from_matrix(R.T) * Rotation.from_quat(q[:, [1, 2, 3, 0]])
  qw = rq.as_quat()[:, [3, 0, 1, 2]]
  qw *= np.sign(qw[:, :1] + 1e-12)
  out["root_quat"][:] = qw
  return out
