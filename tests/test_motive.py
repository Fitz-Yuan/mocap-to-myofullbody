"""The Motive CSV reader and the marker sets."""
import numpy as np
import pytest

from mocap2myo import markerset, readers

HEAD = ("Format Version,1.23,Take Name,t,Capture Frame Rate,120.000000,Export Frame Rate,120.000000,"
        "Length Units,Millimeters,Coordinate Space,Global\n\n")


def _csv(tmp_path, body):
  p = tmp_path / "take.csv"
  p.write_text(HEAD + body)
  return str(p)


def test_markers_read_bone_markers_left_out(tmp_path):
  body = (",Type,Bone Marker,Bone Marker,Bone Marker,Marker,Marker,Marker,Marker,Marker,Marker\n"
          ",Name,S:LHeel,S:LHeel,S:LHeel,S:LHeel,S:LHeel,S:LHeel,S:HeadTop,S:HeadTop,S:HeadTop\n"
          ",ID,1,1,1,2,2,2,3,3,3\n"
          ",,Position,Position,Position,Position,Position,Position,Position,Position,Position\n"
          "Frame,Time (Seconds),X,Y,Z,X,Y,Z,X,Y,Z\n"
          "0,0.0,9,9,9,100,50,200,120,1700,210\n"
          "1,0.0083,9,9,9,,,,121,1701,211\n")
  r = readers.read_trial(_csv(tmp_path, body), up="auto")
  assert r["kind"] == "csv" and r["rate"] == 120.0 and r["up"] == "y"
  assert r["labels"] == ["LHeel", "HeadTop"]  # the measured markers, prefix stripped
  X = r["xyz"]
  assert X.shape == (2, 2, 3) and np.isnan(X[1, 0]).all()  # an empty cell is a gap
  assert np.allclose(X[0, 1], [0.12, -0.21, 1.70])  # mm -> m, Y up -> Z up


def test_bones_only_export_is_refused(tmp_path):
  body = (",Type,Bone,Bone,Bone\n,Name,S:Hip,S:Hip,S:Hip\n,ID,1,1,1\n,,Position,Position,Position\n"
          "Frame,Time (Seconds),X,Y,Z\n0,0,1,2,3\n")
  with pytest.raises(ValueError, match="Markers ticked"):
    readers.read_trial(_csv(tmp_path, body))


@pytest.mark.parametrize("name", markerset.names())
def test_marker_sets_load(name):
  ms = markerset.load(name)
  assert len(ms.PELVIS_LABELS) in (3, 4) and len(ms.LABELS) >= 16


def test_sacral_marker_between_the_psis():
  """Plug-in-Gait with SACR: the guess is the mid-point of the two PSIS guesses of the
  standard set, on the generic placement and on MyoFullBody's hand-tuned one."""
  from mocap2myo import landmarks, profile
  std, sacr = markerset.load("plug_in_gait"), markerset.load("plug_in_gait_sacr")
  assert sacr.PELVIS_LABELS == ("LASI", "RASI", "SACR") and "LPSI" not in sacr.LABELS
  assert np.allclose(sacr.anat_world("SACR"), (std.anat_world("LPSI") + std.anat_world("RPSI")) / 2)
  p = profile.load("myofullbody")
  lm = landmarks.compute(p).landmarks
  mid = (std.guess_world("LPSI", lm) + std.guess_world("RPSI", lm)) / 2
  assert np.allclose(sacr.guess_world("SACR", lm), mid)


def test_two_people_kept_apart(tmp_path):
  body = (",Type,Marker,Marker,Marker,Marker,Marker,Marker\n"
          ",Name,Alice:LHeel,Alice:LHeel,Alice:LHeel,Bob:LHeel,Bob:LHeel,Bob:LHeel\n"
          ",ID,1,1,1,2,2,2\n,,Position,Position,Position,Position,Position,Position\n"
          "Frame,Time (Seconds),X,Y,Z,X,Y,Z\n0,0,1,2,3,4,5,6\n")
  p = _csv(tmp_path, body)
  assert readers.read_trial(p)["labels"] == ["Alice:LHeel", "Bob:LHeel"]  # never mixed
  r = readers.read_trial(p, exclude="Bob:.*")
  assert r["labels"] == ["LHeel"] and np.allclose(r["xyz"][0, 0], [0.001, 0.002, 0.003])


QTM = ("NO_OF_FRAMES\t2\nNO_OF_CAMERAS\t8\nNO_OF_MARKERS\t2\nFREQUENCY\t200\nNO_OF_ANALOG\t0\n"
       "ANALOG_FREQUENCY\t0\nDESCRIPTION\t--\nTIME_STAMP\t2024-01-01, 10:00:00\t1.0\nDATA_INCLUDED\t3D\n"
       "MARKER_NAMES\tL HEEL\tHEAD TOP\t\n")


@pytest.mark.parametrize("rows", [
  "Frame\tTime\tL HEEL X\tL HEEL Y\tL HEEL Z\tHEAD TOP X\tHEAD TOP Y\tHEAD TOP Z\t\n"
  "1\t0.000\t100\t50\t20\t120\t210\t1700\t\n2\t0.005\t0.000\t0.000\t0.000\t121\t211\t1701\t\n",
  "1\t0.000\t100\t50\t20\t120\t210\t1700\n2\t0.005\tNA\tNA\tNA\t121\t211\t1701\n",  # Frame, Time, no header
  "100\t50\t20\t120\t210\t1700\n\t\t\t121\t211\t1701\n",  # QTM 2.x: XYZ only
])
def test_qtm_tsv(tmp_path, rows):
  p = tmp_path / "walk.tsv"
  p.write_text(QTM + rows)
  assert readers.qtm_tsv_content(str(p)) == "3D"
  r = readers.read_trial(str(p))
  assert r["kind"] == "tsv" and r["rate"] == 200.0 and r["labels"] == ["L HEEL", "HEAD TOP"]
  X = r["xyz"]
  assert np.allclose(X[0, 1], [0.12, 0.21, 1.70]) and np.isnan(X[1, 0]).all() and not np.isnan(X[1, 1]).any()


def test_qtm_force_file_is_not_a_trial(tmp_path):
  p = tmp_path / "walk_f_1.tsv"
  p.write_text("NO_OF_SAMPLES\t2\nFREQUENCY\t1000\nDATA_INCLUDED\tForce\nFORCE_PLATE_NAME\tA\n"
               "Sample\tTime\tForce_X\tForce_Y\tForce_Z\n1\t0\t0\t0\t-700\n")
  assert readers.qtm_tsv_content(str(p)) == "Force"
  with pytest.raises(ValueError, match="not QTM 3D data"):
    readers.read_trial(str(p))
