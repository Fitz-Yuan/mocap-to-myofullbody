(changes)=
# Changes

## Unreleased: public-dataset importers, post-IK and repair stages, quality-checked motion export

**New commands and stages**

- `mocap2myo import bones-seed | amass | gait120`: a public dataset's download into study folders with their dataset profiles ({doc}`../getting-started/public-datasets`). BONES-SEED takes become virtual markers on each take's skeleton; AMASS clips virtual markers on the SMPL mesh, computed in numpy (no PyTorch, smplx or chumpy); Gait120's gait-cycle files are joined into trials.
- `mocap2myo run` has the stages `read`, `markers`, `calib`, `ik`, `post`, `repair`, then the task's and the analysis stages as before. `calib` is the subjects' calibration on its own (the `ik` stage still calibrates a subject without one). `post` (post-IK) and `repair` run when their setting is on, or when named with `--only` ({doc}`../pipeline/repair`).
- `mocap2myo run --to STAGE` stops after a stage (`--to repair`: motion for training, without QA, report and joint loads); `--only` stops on a name that is not a stage.

**New settings** ({doc}`settings`; profile keys in lower case without `M2M_`)

- Calibration: `M2M_CALIB_MAX_TRIALS`, `M2M_CALIB_UPRIGHT`, `M2M_CALIB_TRIALS`.
- IK: `M2M_IK_CHART_SWITCH`, `M2M_IK_FLOOR`, `M2M_IK_GPU_RECOVER`.
- Post-IK and repair: `M2M_POST`, `M2M_REPAIR`, `M2M_REPAIR_DIR`, `M2M_REPAIR_LEG_SEPARATION`.
- Scenes: `M2M_SCENE_TABLE`, `M2M_SCENE_PLATE_FRAME` ({doc}`../pipeline/scenes`).
- Motion export: `M2M_EXPORT_FPS`, `M2M_EXPORT_MIN_S`.

**New dataset profiles**: `datasets/bones_seed.toml`, `amass.toml` and `gait120.toml` (written into the studies by the importers) and `ramp_vielemeyer2026_ramps.toml` (the ramp trials of Vielemeyer et al. 2026 in the force plates' frame).

**`mocap2myo export motion` behaves differently** ({ref}`motion-files`)

- Every clip is checked by the quality checks as it is written (`mocap2myo/quality.py`); with the repair a failing clip is left out, and `index.json` holds every clip's verdict and metrics, and the clips left out (`dropped`).
- `motion_lengths` is (frames − 1) / fps, the duration of a clip (was frames / fps).
- Velocities (`gvs`, `root_vel`) are central differences over one frame interval centred on the frame (the clip resampled at twice the rate; was over two frame intervals, `np.gradient` at the clip's rate).
- `--fps` and `--min-s` default to `M2M_EXPORT_FPS` (100) and `M2M_EXPORT_MIN_S` (1 s); with the repair on, they must equal those. Trials may follow the options (`export motion OUT --fps 50 T1 T2`).
- After the post-IK stage, the floor is where the body rests (`floor_m`) and a lost limb is decided from the true marker distances, range-gap frames kept; after the repair, the frames failing a physical check are cut too.
- With a trial's boxes: the physical checks against them, `scenes.json` with the boxes of each clip, and a trial without a scene that could be made gives no clip. Trials solved in their force plates' frame are rotated back to the lab frame.
- With `M2M_REPAIR=1` the repaired IK files are exported.
- A clip has at least two frames.
