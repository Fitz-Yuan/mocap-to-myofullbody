"""M2M_MODEL_MASS=subject: a written subject model carries the masses the inverse dynamics uses."""
import mujoco
import numpy as np

from mocap2myo import kinetics, profile, scaling


def _scaling():
  f = {g: [0.9, 0.9, 0.9] for g in scaling.GROUP_NAMES}
  f["pelvis"], f["thigh"] = [1.1, 0.95, 0.95], [0.85, 0.85, 0.85]
  return dict(mode="segments", factors=f, uniform=0.9)


def test_written_masses(tmp_path):
  p = profile.load("myofullbody")
  a, b = str(tmp_path / "a.xml"), str(tmp_path / "b.xml")
  scaling.write_mjcf(p, scaling.Scaling(_scaling()), a)
  fac = {}

  def mass_of(m):
    fac["f"] = 60.0 / m.body_subtreemass[0] * kinetics.bsip_factors(m, p, "f", "deleva")[0]
    return fac["f"]
  scaling.write_mjcf(p, scaling.Scaling(_scaling()), b, mass_of=mass_of)
  m0, m1 = mujoco.MjModel.from_xml_path(a), mujoco.MjModel.from_xml_path(b)
  assert abs(m1.body_mass.sum() - 60.0) < 0.01
  heavy = m0.body_mass > 0.01
  np.testing.assert_allclose(m1.body_mass[heavy], (m0.body_mass * fac["f"])[heavy], rtol=1e-4)
  np.testing.assert_allclose(m1.body_pos, m0.body_pos)
  np.testing.assert_allclose(m1.body_ipos[heavy], m0.body_ipos[heavy], atol=1e-6)
  # the thigh is 14.78 % of a woman's body mass (de Leva 1996)
  assert abs(m1.body_mass[m1.body("femur_r").id] / 60.0 - 0.1478) < 1e-3
