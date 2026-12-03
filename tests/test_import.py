"""mocap2myo import: the parts that need no download (naming, grouping, joining, the profile)."""
try:
  import tomllib
except ModuleNotFoundError:  # Python 3.10
  import tomli as tomllib

from mocap2myo import amass, bones_seed, gait120, markerset, smpl, study


def _trc(frames, value="1.0"):
  head = ["PathFileType\t4\t(X/Y/Z)\tC:\\a\\Step01.trc",
          "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\tOrigDataStartFrame\tOrigNumFrames",
          f"100.00\t100.00\t{len(frames)}\t1\tmm\t100.00\t{frames[0]}\t{len(frames)}",
          "Frame#\tTime\tLASI\t\t", "\t\tX1\tY1\tZ1"]
  rows = [f"{f}\t{f / 100:.3f}\t{value}\t2.0\t3.0" for f in frames]
  return "\n".join(head + rows).encode()


def test_gait120_join():
  head, pieces = gait120.join_trial([("a", _trc([10, 11, 12])), ("b", _trc([12, 13]))])
  assert len(pieces) == 1 and [r.split("\t")[0] for r in pieces[0]] == ["10", "11", "12", "13"]
  _, pieces = gait120.join_trial([("a", _trc([10, 11])), ("b", _trc([20, 21]))])
  assert [len(p) for p in pieces] == [2, 2]


def test_smpl_markers_match_the_marker_set():
  assert list(smpl.MARKERS) == markerset.load("smpl_opencap").LABELS


def test_amass_names():
  assert amass.names_for("KIT/3/walking_slow01_poses.npz") == ("KIT-3", "mean_KIT-3-walking-slow01")
  assert amass.names_for("CMU/09/09_01_poses.npz")[1] == "mean_CMU-09-take09-01"


def _row(take, actor, mirror, frames):
  return dict(filename=take, take_actor=actor, is_mirror=str(mirror), move_duration_frames=str(frames),
              move_soma_proportional_path=f"soma_proportional/bvh/x/{take}.bvh", actor_height_cm="170",
              actor_weight_kg="70")


def test_bones_seed_names():
  r = _row("idle_one_foot_left__001__A021_M", "A021", True, 10)
  assert bones_seed.names_for(r) == ("A021M", "A021M_idle-one-foot-left-001")


def test_bones_seed_group():
  h = int(bones_seed.SOURCE_RATE * 3600)  # one hour of frames
  rows = ([_row(f"a{i}__A001", "A001", False, h) for i in range(2)] + [_row("b__A002", "A002", False, h)] +
          [_row(f"c{i}__A003", "A003", False, h) for i in range(2)] + [_row("a0__A001_M", "A001", True, h)])
  g = bones_seed.group(rows)
  assert list(g) == ["a000", "a001", "b000"]
  assert [r["filename"] for r in g["a000"]] == ["a0__A001", "a1__A001", "b__A002"]  # whole actors to >= 2.5 h
  assert [r["filename"] for r in g["a001"]] == ["c0__A003", "c1__A003"]


def test_write_profile(tmp_path):
  s = tmp_path / "a000"
  s.mkdir()
  p = study.write_profile(str(s), "bones_seed", "test")
  data = tomllib.loads(open(p).read())
  assert data["name"] == "a000" and data["paths"]["root"] == str(s)


def test_smpl_rodrigues():
  import numpy as np
  from scipy.spatial.transform import Rotation

  from mocap2myo import smpl
  r = np.array([[0.3, -1.2, 0.5], [0.0, 0.0, 0.0], [2.0, 0.1, -0.4]])
  assert np.allclose(smpl.rodrigues(r), Rotation.from_rotvec(r).as_matrix(), atol=1e-7)


def test_bones_seed_take_list(tmp_path):
  meta = {t: _row(t, "A001", False, 100) for t in ("walk__A001", "run__A001", "drink__A001")}
  lst = tmp_path / "takes.csv"  # a CSV whose first column names the takes: filenames or trial names
  lst.write_text("trial,box\n# a comment\nA001_walk,0\nA001_walk,1\nrun__A001,\n")
  assert bones_seed.read_list([str(lst)], meta) == ["walk__A001", "run__A001"]
