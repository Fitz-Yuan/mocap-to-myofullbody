"""Copy a mocap2myo motion export, keeping only the joints of Myodyssey's model (MyoFullBody without its fingers,
myodyssey.body.model.FINGER_JOINTS). The retargeting has no finger markers: those joints are constant (checked)."""
import json, os, shutil, sys, glob
import numpy as np
from myodyssey.body.model import FINGER_JOINTS
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if not f.startswith("initial_poses_"):
        shutil.copy(os.path.join(src, f), dst)
p = glob.glob(os.path.join(src, "initial_poses_*.npz"))[0]
z = dict(np.load(p))
names = [str(x) for x in z["joint_names"]]
keep = [i for i, n in enumerate(names) if n not in FINGER_JOINTS]
drop = [i for i, n in enumerate(names) if n in FINGER_JOINTS]
span = float(np.ptp(z["qpos_joints"][:, drop], axis=0).max()) if drop else 0.0
assert span < 1e-6, f"finger joints move (range {span}): not a lossless drop"
z["qpos_joints"] = z["qpos_joints"][:, keep]
z["joint_names"] = z["joint_names"][keep]
np.savez(os.path.join(dst, os.path.basename(p)), **z)
print(f"{os.path.basename(src)}: {len(names)} -> {len(keep)} joints (dropped {len(drop)}, their range {span:.2e})")
