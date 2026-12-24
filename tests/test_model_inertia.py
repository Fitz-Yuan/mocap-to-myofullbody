"""A written subject model keeps its inertias: bodies on the triangle inequality (the lumbar ones, A + B = C) survive
the rounding of the file, instead of failing to load or being made spheres by balanceinertia."""
import mujoco
import numpy as np
import pytest

from mocap2myo import profile, scaling


@pytest.mark.parametrize("f", [0.91, 0.94, 0.97, 1.03])
def test_written_lumbar_inertias(tmp_path, f):
  p = profile.load("myofullbody")
  sc = scaling.Scaling(dict(mode="uniform", factors={g: [f, f, f] for g in scaling.GROUP_NAMES}, uniform=f))
  m = sc.apply(p.spec(), p)
  for mass_of in (None, lambda m: np.full(m.nbody, 0.873)):
    scaling.write_mjcf(p, sc, str(tmp_path / "m.xml"), mass_of=mass_of)
    w = mujoco.MjModel.from_xml_path(str(tmp_path / "m.xml"))
    for b in ("lumbar1", "lumbar2", "lumbar3", "lumbar4", "lumbar5"):
      np.testing.assert_allclose(w.body(b).inertia, m.body(b).inertia * (0.873 if mass_of else 1), rtol=1e-4)
