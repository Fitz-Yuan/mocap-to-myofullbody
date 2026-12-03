(scenes)=
# Scenes: stairs, slopes, ramps and boxes

Motion on stairs or a slope needs the support it was recorded on: the repair keeps the feet out of it, the export checks penetration against it, and a physics simulation of the clip needs it to stand on. A trial's support is given as boxes in a box table, `M2M_SCENE_TABLE` (CSV, one row per box), read by the repair and the export (`mocap2myo/scenes.py`); a trial without rows is on level ground.

**A box** is `x, y, z, hx, hy, hz, yaw, pitch`: the centre (m), the half sizes along the box's axes, the rotation Rz(yaw) Ry(pitch) (a ramp rising along +x of its box has pitch = −slope; TERRA's format). The boxes are in the trial's IK frame (the lab frame times the subject's IK scale) with z measured from the trial's floor, which is the post-IK stage's floor (`floor_m` of the IK file) unless the table gives its own.

**The table** has the header `trial,box,kind,x,y,z,hx,hy,hz,yaw,pitch` and optionally `floor_m`: `box` numbers a trial's boxes from 0, `kind` is free text, `floor_m` (the same on every row of a trial) the trial's floor in the IK frame, which then replaces the post-IK's floor for the repair and the export. A trial whose single row has no box had no support that could be determined: the repair leaves it and the export keeps none of it. Floats are read back exactly as written.

## A ramp with force plates: solved as level ground

On a ramp the IK's floor terms and the post-IK's floor repair, which hold the soles above a level floor, would act on the wrong plane. With `M2M_SCENE_PLATE_FRAME=1` the markers stage writes each trial in the frame of its force plates (the least-squares plane through the plates' corners, C3D `FORCE_PLATFORM:CORNERS`, made level by the smallest rotation; `plate_frame_R` and `plate_frame_c` are kept in the marker file), so the ramp is level ground for every stage up to the export, which rotates the clips back to the lab frame (an exact rigid transform; the joint angles do not change). The IK has no gravity term, so solving in a rotated frame changes nothing else. The trials' boxes are then in the lab frame times the IK scale, the lab floor at z = 0, where the export puts the clips; `datasets/ramp_vielemeyer2026_ramps.toml` reads the ramp trials of Vielemeyer et al. 2026 so.
