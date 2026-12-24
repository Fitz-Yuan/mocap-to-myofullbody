(settings)=
# Settings

Every `M2M_*` setting and `IK_WORKERS` is read in `pipeline/config.py`; `MYOFULLBODY_MODEL` and `M2M_MODELS_DIR` belong to the library, `PY` / `OSIM_PY` to `run_all.sh`. A setting comes from its environment variable, else from the dataset profile (key = the name without `M2M_`, lower case), else the default. Settings with a fixed set of values, and unknown profile keys, stop the run. `run_all.sh` turns the static-trial calibration on (`M2M_STATIC=1`); a stage run on its own does not. The settings of the calibration, the IK and the stages after it start with the stage's name: `M2M_CALIB_*`, `M2M_IK_*`, `M2M_POST` (post-IK), `M2M_SCENE_*`, `M2M_REPAIR*` and `M2M_EXPORT_*` (`export motion`); a dataset profile may group them in tables of those names (`[ik]`, `[post]`, `[scene]`, `[repair]`, `[export]`).

```{table}
:class: refs

| Variable | Default | Meaning |
|---|---|---|
| `M2M_DATASET` | (none) | dataset profile (TOML), e.g. `datasets/ramp_vielemeyer2026.toml` |
| `M2M_ROOT` | `~/data/mocap2myo` | data folder (a relative path in a profile is relative to it) |
| `M2M_INPUT`, `M2M_RAW_DIR`, `M2M_CACHE_DIR` | `tak`, `raw_tak/`, `tak_cache/` | raw file kind (`tak`, `c3d`, `trc`, `b3d`, `csv`: Motive, `tsv`: Qualisys), their folder, `read_raw.py`'s output (`raw_cache/` for C3D / TRC) |
| `M2M_RAW_TRIALS`, `M2M_TRIAL_REGEX`, `M2M_TRIAL_NAME` | `S*_NE.tak`, (none), `{stem}` | trial files (glob under `M2M_RAW_DIR`, `**` allowed); a regex on the path relative to it whose named groups, with `{stem}` (the file name), fill the trial name |
| `M2M_RAW_STATIC`, `M2M_STATIC_REGEX` | `static/*_Anatomy.tak`, `static/(?P<subject>.+)_Anatomy\.tak` | static trial files, and the regex whose group `subject` names the subject |
| `M2M_UP`, `M2M_UNITS`, `M2M_RATE` | `y` (`.tak`) / `auto`, file's, `native` | the files' up axis (`auto`: from head vs foot markers; `x`/`y`/`z`, optionally `-`), length unit, frame rate for the pipeline (`native`, or a rate in Hz that divides the recording's: `120` on a 360 Hz recording keeps every 3rd frame; the IK costs about 0.1 s per frame on one core) |
| `M2M_POINTS_EXCLUDE`, `M2M_ANALOG` | (none), `.*` | C3D: point labels that are not markers (besides the POINT type groups), analog channels to keep (EMG) |
| `M2M_FP_SIGN`, `M2M_FP_MIN_FZ` | `auto`, `20` | C3D force plates: sign of ezc3d's force (`auto`: the vertical force on a loaded plate points up), N below which there is no centre of pressure |
| `M2M_MODEL` | `myofullbody` | the model: a profile in `mocap2myo/profiles/` (see Models and marker sets) |
| `M2M_MARKER_SET`, `M2M_MARKER_ALIASES` | `plug_in_gait`, `auto` | the marker set the data uses (`mocap2myo/markersets/<name>.toml`); which of its alias label sets a recording may use (`auto`: the best-matching one, if it beats the set's own labels; `none`; or names) |
| `M2M_MODELS_DIR` | `~/data/mocap2myo/models` | where `models/fetch.py` puts the models that are not in the repository |
| `M2M_ANTHRO`, `M2M_ANTHRO_C3D_HEIGHT`, `M2M_ANTHRO_C3D_MASS` | `csv`, `SUBJECT:height`, `SUBJECT:weight` | where heights / masses come from: the CSV, or C3D parameters (`GROUP:NAME`), collected into `<cache>/anthropometrics.csv` |
| `M2M_NPZ_DIR`, `M2M_IK_DIR`, `M2M_REF_DIR` | `markers/`, `ik/`, `ref/` | stage folders under `M2M_ROOT` |
| `M2M_DATA`, `M2M_DATA_STEM` | `box_lift`, `box_lift` | dataset folder in `data/`, file stem `motion_<stem>[_ok]_100hz.npz` |
| `M2M_TASK` | `box_lift` | task package in `tasks/`; `none` = body motion only |
| `M2M_TRIAL_GLOB`, `M2M_SUBJECT_SEP`, `M2M_STATIC_NAME` | `S*_NE`, `_`, `{subject}_Anatomy` | trial names (how every stage finds the trials), subject = trial name up to the first separator, static trial name |
| `M2M_ANTHRO_CSV`, `M2M_ANTHRO_COLUMNS`, `M2M_ANTHRO_SUBJECT` | `meta/anthropometrics.csv`, `Subject,Height,Weight`, `S{:02d}` | subject heights (cm) and masses (kg); how a numeric subject cell maps to the subject in the file names (a cell like `S01` is used as it is) |
| `M2M_STATIC`, `M2M_STATIC_MARKERS`, `M2M_STATIC_SHARE`, `M2M_STATIC_W` | `0` (`run_all.sh`: `1`), `legs`, `0.5`, `1.0` | static-trial calibration: on/off, which markers it places (`legs`, `legs_only`, `all`), its share of the offset update, posture weight |
| `M2M_STATIC_POSE`, `M2M_STATIC_EXCLUDE` | `neutral`, (none) | the static trial's posture: upright, or `c3d`: the hip and knee flexion its Plug-in-Gait outputs measured; static markers left out (e.g. a knee alignment device's) |
| `M2M_MARKER_CAP` | `0.06` | largest calibration shift (m) of the bony-landmark markers |
| `M2M_OUTLIER`, `M2M_ROBUST`, `M2M_LOWPASS_HZ`, `M2M_MTP_PRIOR`, `M2M_ROOT_INIT`, `M2M_PELVIS_GAP`, `M2M_ANCHOR_CENTROID`, `M2M_FOOT_CAP`, `M2M_FLAT_W`, `M2M_IK_ANKLE_SMOOTH` | see `config.py` | IK settings (`M2M_ROOT_INIT`: `pelvis` or `prev`; `M2M_PELVIS_GAP`: `solve` or `carry`; `M2M_LOWPASS_HZ` 6, 0 = unfiltered markers) |
| `M2M_NECK` | `0` | `1`: a 3-hinge neck in the IK model so the head follows its markers (MyoFullBody has none); the IK output keeps the model's qpos layout and adds `neck_qpos`; not validated |
| `M2M_IK_FRAMES` | (all) | `a:b`: IK on a frame range only |
| `M2M_IK_DEVICE` | `cpu` | `gpu`: the IK on the GPU (`mocap2myo/ik_gpu.py`, `pip install -e ".[gpu]"`), all trials in one batch |
| `M2M_SEX_COLUMN` | (none) | a column of the anthropometrics CSV with each subject's sex (`m` / `f`), for the segment-mass table |
| `M2M_GAP_FILL`, `M2M_MAX_GAP_S` | `spline`, `0.2` | short marker gaps: cubic spline (or `linear`) up to this many seconds ({doc}`../pipeline/gap-filling`) |
| `M2M_IK_SMOOTH`, `M2M_IK_ANKLE_SMOOTH` | `0.05`, `0.08` | frame-to-frame smoothing per frame at 100 Hz: most joints, and the ankle and subtalar joints |
| `M2M_CALIB_MID_STANCE` | `1` | a subject without a static trial or any standing: calibrate the feet on mid-stance frames, one foot flat ({ref}`no-standing`) |
| `M2M_IK_RECOVER`, `M2M_IK_RECOVER_DIST` | `1`, `0.10` | a frame leaving 2+ markers more than this far (m) off is solved again from scratch (the CPU IK's; the GPU IK has its own, `M2M_IK_GPU_RECOVER`; {ref}`recovery`) |
| `M2M_CALIB_MAX_TRIALS`, `M2M_CALIB_UPRIGHT` | `0`, `0` | calibrate each subject on at most this many of its trials (a fixed random subset; `0` = all), for subjects with hundreds of trials; `1`: draw that subset from the upright trials (hip markers above 0.45 x height in 80 % of the frames; needs the hip joint centre and lateral knee markers of `soma_bvh`) |
| `M2M_CALIB_TRIALS` | (none) | a file of trial names (one per line, `#` comments; in a profile relative to `M2M_ROOT`): a subject with trials in it is calibrated on exactly those, whatever else the study holds (`mocap2myo import bones-seed` writes `calibration_trials.txt`) |
| `M2M_IK_CHART_SWITCH` | `0` | `1`: the shoulder chart switch: an arm swinging through the hanging or straight-up position, where the plane of elevation is singular, goes on in the other chart (CPU and GPU) |
| `M2M_IK_FLOOR` | `first` | the floor the IK keeps the soles above: the first frame's lowest sole point, or `trial`: lowered to where the sole markers go in the trial (a trial starting on a box) |
| `M2M_IK_GPU_RECOVER` | `0` | `1`: the GPU IK's tracking-loss recovery (a frame with 2+ markers more than 6 cm off solved again with the markers' robust scale at 6 cm) |
| `M2M_POST` | `0` | `1`: `mocap2myo run` includes the post-IK stage (`pipeline/ik_post.py`): continuous shoulder chart transitions, the floor repair, true marker distances, range gaps, the floor the body rests on, which the repair and the export then use ({doc}`../pipeline/repair`) |
| `M2M_SCENE_TABLE` | (none) | the boxes each trial stands on (stairs, slope, ramp, boxes, seats): a box table (CSV, one row per box); a trial without rows: level ground ({doc}`../pipeline/scenes`) |
| `M2M_SCENE_PLATE_FRAME` | `0` | `1`: a ramp with force plates in it: the markers stage writes the trials in the plates' frame (the ramp level), the export rotates the clips back ({doc}`../pipeline/scenes`) |
| `M2M_REPAIR`, `M2M_REPAIR_DIR`, `M2M_REPAIR_LEG_SEPARATION` | `0`, `repair/`, `0` | `1`: `mocap2myo run` includes the repair stage (`pipeline/repair.py`, after the post-IK stage): frames failing a physical check solved again as one trajectory problem, feet planted, the unrecoverable frames cut; the repaired IK files and a report per trial go to `M2M_REPAIR_DIR`, which the export then reads (and cuts the frames still failing a physical check). `M2M_REPAIR_LEG_SEPARATION=1`: the left and right leg geoms are also held apart (overlap > 5 cm solved again, > 6 cm cut), for narrow-base gaits on stairs and slopes ({doc}`../pipeline/repair`) |
| `M2M_EXPORT_FPS`, `M2M_EXPORT_MIN_S` | `100`, `1` | the motion clips' rate and the shortest clip (s) of `export motion` (`--fps`, `--min-s`), which the repair previews and the quality checks' length check use ({ref}`motion-files`) |
| `M2M_SCALE`, `M2M_SCALE_UNIFORM` | `uniform`, (none) | `segments`: each segment scaled to the subject from the static trial (one model per subject); groups kept uniform |
| `M2M_CONF_DIR`, `M2M_CONF_STEP_S` | `ik/confidence/`, `0.04` | per-joint confidence of the IK (`pipeline/confidence.py`) and its time step |
| `M2M_KIN_FILTER_PLATES` | `1` | force plates low-passed like the motion (Kristianslund et al. 2012) |
| `M2M_KIN_SPLIT` | `lever` | double support off the plates: `lever` rule, or `vpp` (contact detection and the virtual pivot point) |
| `M2M_KIN_BSIP` | `deleva` | segment masses: `deleva` (de Leva 1996), `dempster` (Dempster / Winter), `model` |
| `M2M_BODY_MASS` | `plates` | body mass of the inverse dynamics: `plates` (the static trial's force plates when they read within 0.8-1.25 of the table) or `table` (always the anthropometrics) |
| `M2M_MODEL_MASS` | `model` | masses in the subject models written out: `model` (the model's own) or `subject` (the body and segment masses the inverse dynamics uses) |
| `M2M_MUSCLE_DIR`, `M2M_MUSCLE_JOINTS`, `M2M_MUSCLE_RESERVE` | `kin/muscles/`, `auto`, `1.0` | muscle forces: output, the matched joints, the reserve torques' scale (N m) |
| `M2M_MUSCLE_WEIGHT`, `M2M_MUSCLE_FV`, `M2M_MUSCLE_PASSIVE` | `none`, `1`, `1` | the cost's weighting (`volume`), force–velocity, passive forces |
| `M2M_MUSCLE_STRENGTH`, `M2M_MUSCLE_SCALE` | `1.0`, `none` | a factor on every maximum isometric force; `mass`: scaled with body mass / model mass |
| `M2M_EMG_MAP` | (none) | `validate/emg_compare.py`: EMG channel → model muscles |
| `M2M_PIG_MAX_BW` | `3` | `validate/pig_compare.py`: trials whose plates read more than this many body weights are left out of the moments and powers; `0` = no limit (raise it for jumps and landings) |
| `M2M_LOMO_EVERY_S` | `1.0` | `validate/lomo.py`: one frame per this many seconds |
| `M2M_KIN_DIR`, `M2M_KIN_LOWPASS_HZ` | `kin/`, `6` | inverse-dynamics output; low-pass (Hz) before differentiating positions (also the OpenSim ID's) |
| `M2M_CARRIED_COLUMN`, `M2M_CARRIED_BODY` | (none with a profile; see `config.py`), `torso` | a CSV column with the mass while recorded (equipment worn); the extra mass is lumped at that body (a body of the model, else that canonical segment's body); ignored when the CSV has no such column |
| `M2M_XSENS_TRIAL`, `M2M_XSENS_C3D` | see `config.py` | the Xsens check (`validate/xsens.py`, `opensim_compare.py`): the trial and its Xsens c3d export; set both for your data |
| `M2M_OSIM_SETUP_DIR`, `M2M_OSIM_SCALE_SETUP` | `opensim_setup/`, see `config.py` | the OpenSim inputs ({ref}`opensim-setup`) |
| `IK_WORKERS` | 12 | parallel processes of every parallel stage (~1-2 GB each for the IK) |
| `MYOFULLBODY_MODEL` | `kneefix` | `original`: MyoFullBody with the left knee coupling as released ({doc}`license`) |
| `PY`, `OSIM_PY` | `python`, `$PY` | `run_all.sh`: the Python for the stages, and the one with `opensim` |
```
