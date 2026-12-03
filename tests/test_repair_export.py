"""The export's training-rate clips, the support heights and scenes, the force plates' frame, the quality
criteria and the repair's segment distance."""
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

from mocap2myo import quality, repair, scenes

REPO = Path(__file__).resolve().parent.parent

_MJCF = """<mujoco><worldbody><body name="b" pos="0 0 1"><freejoint/>
<geom name="cap" type="capsule" size="0.05 0.2" euler="0 90 0"/>
<geom name="ell" type="ellipsoid" size="0.1 0.05 0.04" pos="1.5 0 0"/></body></worldbody></mujoco>"""


def test_clip_motion_training_rate():
  env = dict(os.environ, M2M_TASK="none")
  code = ("import numpy as np; from pipeline import export_motion as em; "
          "Q = np.zeros((101, 8)); Q[:, 3] = 1; Q[:, 0] = np.arange(101) / 100; Q[:, 7] = np.sin(np.arange(101) / 10); "
          "c = em.clip_motion(Q, 100.0, 50.0, 0.0); q = c['qpos'][::2]; v = c['root_vel'][::2]; "
          "print(len(c['qpos']), len(q), float(np.abs(v[:, 0] - 1).max()), "
          "float(np.abs(q[:, 7] - np.sin(np.arange(51) * 0.2)).max()))")
  r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True)
  assert r.returncode == 0, r.stderr
  n2, n, dv, dq = r.stdout.split()
  assert (int(n2), int(n)) == (101, 51)  # 1 s at 100 Hz resampled at 2 x 50 Hz, every second sample kept
  assert float(dv) < 1e-12  # 1 m/s root motion: the central difference is exact
  assert float(dq) < 1e-12  # the samples are the IK frames at k / 50 s


def test_support_heights():
  m = mujoco.MjModel.from_xml_string(_MJCF)
  d = mujoco.MjData(m)
  mujoco.mj_kinematics(m, d)
  gid = np.arange(m.ngeom)
  low = quality.lowest_z(m, d, gid)
  assert np.allclose(low, [0.95, 0.96])
  assert np.array_equal(scenes.Support(np.zeros((0, 8)), 0.0).lowest(m, d, gid), low)  # no boxes: the floor
  box = [[1.5, 0.0, 0.5, 0.2, 0.2, 0.5, 0.0, 0.0]]  # a box 1 m high under the ellipsoid (z from the floor 0)
  h = scenes.Support(box, 0.0).lowest(m, d, gid)
  assert h[0] == low[0] and abs(h[1] - (0.96 - 1.0)) < 1e-12  # the ellipsoid is 4 cm inside the box top
  assert scenes.surface_z(np.array([[1.5, 0.0], [0.0, 0.0]]), box).tolist() == [1.0, 0.0]


def test_read_scene(tmp_path):
  table = tmp_path / "boxes.csv"
  table.write_text("trial,box,kind,x,y,z,hx,hy,hz,yaw,pitch,floor_m\n"
                   "t1,0,stairs,0.1,0.2,0.05,0.3,0.45,0.05,0.7853981633974483,0.0,-0.0025\n"
                   "t1,1,stairs,0.7,0.2,0.1,0.3,0.45,0.1,0.7853981633974483,0.0,-0.0025\n"
                   "t3,,,,,,,,,,,\n")
  s1, s3 = scenes.read_scene("t1", str(table)), scenes.read_scene("t3", str(table))
  assert s1["boxes"][:, 6].tolist() == [np.pi / 4] * 2 and s1["floor_m"] == -0.0025  # floats read back exactly
  assert s3["fail"] and scenes.read_scene("t2", str(table)) is None and scenes.read_scene("t1", "") is None


def test_from_plate_frame_undoes_to_plate_frame():
  yaw, t = -0.4, np.tan(np.radians(7.5))
  e_u, e_v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
  C = np.array([[[*(u * e_u + v * e_v), 0.4 + u * t] for u, v in ((a, -0.3), (a + 0.5, -0.3), (a + 0.5, 0.3), (a, 0.3))]
                for a in (1.0, 1.6, 2.2)])  # three plates on a 7.5 deg ramp
  lab = np.random.default_rng(0).uniform(-1, 1, (50, 3)) + [0, 0, 1]
  pf = scenes.to_plate_frame(dict(markers=lab, fp_cop=lab[:3], fp_corners=C, fp_force=np.zeros((3, 3))))
  assert np.abs(pf["fp_corners"][..., 2]).max() < 1e-12  # the plates are level in their frame
  sc, floor = 1.1, 0.03  # the IK frame: the plates' frame x sc; the export: z - floor
  p_e = sc * pf["markers"] - [0, 0, floor]
  back = scenes.from_plate_frame(dict(root_pos=p_e, gts=p_e[:, None], root_vel=p_e, gvs=p_e[:, None],
                                      root_quat=np.tile([1.0, 0, 0, 0], (len(lab), 1))),
                                 pf["plate_frame_R"], pf["plate_frame_c"], sc, floor)
  assert np.allclose(back["root_pos"], sc * lab)


def test_quality_criteria():
  ok = dict(seconds=2.0, hover_bad_s=0.0, stance_float_s=0.0, pen_sole_s=0.0, pen_hand_s=0.0, pen_other5_s=0.0,
            slide_s=0.0, lim_viol_max_deg=0.0, qvel_max=10.0, qacc_max=100.0, root_v_max=2.0, root_a_max=10.0,
            root_w_max=5.0, selfpen_max_cm=float("nan"))  # no self-penetration pairs: D5 does not apply
  assert quality.failed(ok, 1.0) == []  # without marker metrics the marker criteria are left out
  bad = dict(ok, seconds=1.0, qacc_max=900.0, ik_med_mm=12.0, ik_p95_mm=20.0, ik_lost_s=0.0, ik_range_gap_s=0.0)
  assert quality.failed(bad, 1.12) == ["A1_marker_median", "D3_joint_accel", "E1_short"]


def test_segment_distance():
  p1, q1 = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]])
  p2, q2 = np.array([[0.5, 1, -1]]), np.array([[0.5, 1, 1]])
  assert np.allclose(repair.seg_dist(p1, q1, p2, q2), [1.0])
  assert np.allclose(repair.seg_dist(p1, q1, p1 + [[2, 0, 0]], q1 + [[2, 0, 0]]), [1.0])  # collinear, 1 m apart
