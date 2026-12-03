"""BVH motion files: parse the hierarchy and channels, forward kinematics.

  sk = parse(text)          Skeleton: joint names, parents, offsets, channel layout, frames [T, C], dt
  pos, rot = fk(sk)         world joint positions [T, J, 3] (file units) and rotations [T, J, 3, 3]

Each joint's local transform is translate(offset or its position channels) * rotations in
the order its CHANNELS line lists them (intrinsic, e.g. "Zrotation Yrotation Xrotation" =
Rz @ Ry @ Rx), degrees. End Sites are added as joints named "<parent>_end" (rotation of
the parent). The file's own axes and units are kept (the caller converts).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Skeleton:
  names: list
  parents: np.ndarray
  offsets: np.ndarray          # [J, 3]
  channels: list               # per joint: list of channel names (empty for end sites)
  col: list                    # per joint: first column of its channels in frames
  frames: np.ndarray           # [T, C]
  dt: float


def parse(text: str) -> Skeleton:
  head, _, motion = text.partition("MOTION")
  tok = head.split()
  names, parents, offsets, channels = [], [], [], []
  stack, i, ncol = [], 0, 0
  col = []
  while i < len(tok):
    t = tok[i]
    if t in ("ROOT", "JOINT"):
      names.append(tok[i + 1])
      parents.append(stack[-1] if stack else -1)
      offsets.append(None)
      channels.append([])
      col.append(ncol)
      i += 2
    elif t == "End":
      names.append(f"{names[stack[-1]]}_end")
      parents.append(stack[-1])
      offsets.append(None)
      channels.append([])
      col.append(ncol)
      i += 2
    elif t == "{":
      stack.append(len(names) - 1)
      i += 1
    elif t == "}":
      stack.pop()
      i += 1
    elif t == "OFFSET":
      offsets[-1] = [float(x) for x in tok[i + 1:i + 4]]
      i += 4
    elif t == "CHANNELS":
      n = int(tok[i + 1])
      channels[-1] = tok[i + 2:i + 2 + n]
      col[-1] = ncol
      ncol += n
      i += 2 + n
    else:
      i += 1
  lines = motion.strip().split("\n")
  nf = int(lines[0].split(":")[1])
  dt = float(lines[1].split(":")[1])
  frames = np.array(" ".join(lines[2:2 + nf]).split(), dtype=np.float64).reshape(nf, ncol)
  return Skeleton(names, np.array(parents), np.array(offsets, float), channels, col, frames, dt)


def _axis_rot(axis: str, ang: np.ndarray) -> np.ndarray:
  c, s = np.cos(ang), np.sin(ang)
  o, z = np.ones_like(ang), np.zeros_like(ang)
  if axis == "X":
    m = [[o, z, z], [z, c, -s], [z, s, c]]
  elif axis == "Y":
    m = [[c, z, s], [z, o, z], [-s, z, c]]
  else:
    m = [[c, -s, z], [s, c, z], [z, z, o]]
  return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def local(sk: Skeleton, frames: np.ndarray | None = None):
  """Local translations [T, J, 3] and rotations [T, J, 3, 3]."""
  F = sk.frames if frames is None else frames
  T, J = len(F), len(sk.names)
  t = np.broadcast_to(sk.offsets, (T, J, 3)).copy()
  R = np.broadcast_to(np.eye(3), (T, J, 3, 3)).copy()
  for j, ch in enumerate(sk.channels):
    pos = {}
    for k, c in enumerate(ch):
      v = F[:, sk.col[j] + k]
      if c.endswith("position"):
        pos[c[0]] = v
      else:
        R[:, j] = R[:, j] @ _axis_rot(c[0], np.deg2rad(v))
    if pos:
      t[:, j] = np.stack([pos.get(a, np.zeros(T)) for a in "XYZ"], -1)
  return t, R


def fk(sk: Skeleton, frames: np.ndarray | None = None):
  t, R = local(sk, frames)
  P = np.zeros_like(t)
  G = np.zeros_like(R)
  for j, p in enumerate(sk.parents):
    if p < 0:
      P[:, j], G[:, j] = t[:, j], R[:, j]
    else:
      P[:, j] = P[:, p] + np.einsum("tab,tb->ta", G[:, p], t[:, j])
      G[:, j] = G[:, p] @ R[:, j]
  return P, G
