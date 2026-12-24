"""The SMPL body model (Loper et al. 2015, "SMPL: a skinned multi-person linear model", ACM ToG 34(6)) in
numpy: the model file and the mesh of a pose of SMPL's mean shape.

  model = load(SMPL_DIR)                       SMPL_DIR/smpl/SMPL_NEUTRAL.pkl (smpl.is.tue.mpg.de)
  v = vertices(model, root_orient, body_pose, transl)    [T, 6890, 3], float64

The model file is a Python 2 pickle; its shape directions are a chumpy array (an old
autodiff package that no longer runs on current Python and numpy). load() reads the file
without chumpy: a chumpy array's pickled state holds its plain array as "x", which is what
the model uses (chumpy's .r of an array with no expression). Nothing else in the file is
chumpy (numpy arrays, a scipy sparse joint regressor).

vertices() follows the paper's equations with the shape coefficients beta = 0 (the mean shape, the only
shape mocap2myo uses): each joint's rotation R_k from its axis-angle vector (Rodrigues' formula, eq. 1);
the rest pose with the pose blend shapes, T_P = T + sum_n (R_n(theta) - R_n(theta*)) P_n over the 207
rotation-matrix entries of the 23 joints after the root (eq. 9); the rest joints J = J_regressor T (eq. 10);
each joint's world rotation and position along the kinematic tree (eq. 3), and every vertex moved by the
weighted sum of its joints' transforms relative to the rest pose, G'_k(x) = Rw_k (x - J_k) + Jw_k (eqs. 2, 4);
then the translation.

MARKERS: the mesh vertex of each virtual marker of markersets/smpl_opencap.toml.
"""

from __future__ import annotations

import os
import pickle

import numpy as np

# marker -> SMPL vertex (OpenCapBench, vertices_keypoints_corr_smpl.csv; Gozlan et al. 2024, MIT License,
# see NOTICE); names as in mocap2myo/markersets/smpl_opencap.toml (OpenCap's, shoulders as l_ / r_shoulder)
MARKERS = {
  "l_ASIS": 3156, "r_ASIS": 6573, "l_PSIS": 3097, "r_PSIS": 6521,
  "l_knee": 1009, "l_mknee": 1013, "r_knee": 4496, "r_mknee": 4499,
  "l_ankle": 3327, "l_mankle": 3432, "r_ankle": 6728, "r_mankle": 6832,
  "l_calc": 3387, "l_toe": 3340, "l_5meta": 3349, "r_calc": 6796, "r_toe": 6741, "r_5meta": 6748,
  "C7": 3012, "T6": 3028, "T11": 3017, "sternum": 3171,
  "l_shoulder": 1239, "r_shoulder": 4724,
  "l_lelbow": 1666, "l_melbow": 1731, "r_lelbow": 5135, "r_melbow": 5200,
  "l_lwrist": 2235, "l_mwrist": 2106, "r_lwrist": 5696, "r_mwrist": 5567,
}


class _ChumpyArray:
  """Stands in for chumpy.ch.Ch while unpickling; keeps the array of its state."""

  def __init__(self, *args, **kwargs):
    self.x = None

  def __setstate__(self, state):
    self.x = state["x"]


class _Unpickler(pickle.Unpickler):
  def find_class(self, module, name):
    if module.startswith("chumpy"):
      return _ChumpyArray
    if module == "scipy.sparse.csc":  # the file's (Python 2 era) path of csc_matrix
      module = "scipy.sparse"
    return super().find_class(module, name)


def load(smpl_dir):
  """The neutral SMPL model of SMPL_DIR/smpl/SMPL_NEUTRAL.pkl as numpy arrays."""
  path = os.path.join(os.path.expanduser(smpl_dir), "smpl", "SMPL_NEUTRAL.pkl")
  if not os.path.exists(path):
    raise SystemExit(f"{path}: the SMPL model is not there (smpl.is.tue.mpg.de, SMPL_NEUTRAL.pkl into "
                     f"{os.path.join(smpl_dir, 'smpl')})")
  with open(path, "rb") as f:
    d = _Unpickler(f, encoding="latin1").load()

  def arr(v):
    return np.asarray(v.x if isinstance(v, _ChumpyArray) else v, dtype=np.float64)

  return dict(v_template=arr(d["v_template"]), posedirs=arr(d["posedirs"]),
              J_regressor=np.asarray(d["J_regressor"].todense(), dtype=np.float64),
              weights=arr(d["weights"]), parents=np.asarray(d["kintree_table"][0], dtype=np.int64),
              faces=np.asarray(d["f"], dtype=np.int64))


def rodrigues(r):
  """Axis-angle vectors [N, 3] -> rotation matrices [N, 3, 3]: I + sin(a) K + (1 - cos(a)) K^2, a = |r|,
  K the cross-product matrix of the unit axis r / a (the identity for r = 0)."""
  a = np.linalg.norm(r, axis=1)
  u = r / np.where(a > 0, a, 1.0)[:, None]
  K = np.zeros((len(r), 3, 3))
  K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -u[:, 2], u[:, 1], -u[:, 0]
  K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = u[:, 2], -u[:, 1], u[:, 0]
  return np.eye(3) + np.sin(a)[:, None, None] * K + (1 - np.cos(a))[:, None, None] * (K @ K)


def vertices(model, root_orient, body_pose, transl):
  """Mesh vertices [T, 6890, 3] of SMPL's mean shape (module docstring). root_orient [T, 3], body_pose
  [T, 69] (23 joints, axis-angle), transl [T, 3]."""
  T = len(root_orient)
  rest = model["v_template"]  # [V, 3]
  J = model["J_regressor"] @ rest  # [24, 3] the rest pose's joints
  R = rodrigues(np.concatenate([root_orient, body_pose], 1).reshape(-1, 3)).reshape(T, -1, 3, 3)
  blend = (R[:, 1:] - np.eye(3)).reshape(T, -1)  # R_n(theta) - R_n(theta*), the rest pose theta* = 0
  posed = rest + np.tensordot(blend, model["posedirs"], axes=([1], [2]))  # [T, V, 3]
  Rw, Jw = np.empty_like(R), np.empty((T, len(J), 3))  # world rotation and position of each joint
  Rw[:, 0], Jw[:, 0] = R[:, 0], J[0]
  for k, p in enumerate(model["parents"][1:], start=1):
    Rw[:, k] = Rw[:, p] @ R[:, k]
    Jw[:, k] = Jw[:, p] + Rw[:, p] @ (J[k] - J[p])
  shift = Jw - np.einsum("tkab,kb->tka", Rw, J)  # G'_k(x) = Rw_k x + shift_k
  W = model["weights"]  # [V, 24]: each vertex's transform is the weighted sum of its joints'
  M = (W @ Rw.reshape(T, -1, 9)).reshape(T, -1, 3, 3)
  return (M @ posed[..., None])[..., 0] + W @ shift + transl[:, None, :]


def mesh_volume(v, faces):
  """Volume of a closed triangle mesh (divergence theorem), v [V, 3], faces [F, 3]."""
  a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
  return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))
