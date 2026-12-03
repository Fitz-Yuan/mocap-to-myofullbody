# Joint angles: what the residual cannot show

(validation)=
## Joint-angle validation: errors the marker residual cannot show

The marker residual only says how tightly the model was fitted to the markers it saw. It cannot show an offset of the joint angles. From the motion trials alone, the calibration can trade where a marker sits on its segment against the pose itself: a knee marker a few centimetres further back fits as well as a bent knee, and every frame of that subject then carries the offset. Neither the residual nor a leave-one-marker-out test sees it, because the other markers still predict each other well. Independent references do: Vicon Plug-in-Gait ({doc}`public-data`), AddBiomechanics ({doc}`addbiomechanics`) and Xsens ({doc}`xsens`).

(static)=
## Static-trial calibration: separating marker placement from joint angle

A static trial is the subject standing still and upright for a few seconds, recorded as its own trial. Its frames join the calibration with the hips, knees, ankles and subtalar joints pulled toward 0°, and carry half the weight of every update of the marker placements (`mocap2myo.ik.calibrate(static=...)`). This is the role of the static trial in OpenSim's Scale and Marker Placer. By default the static trial places only the pelvis and leg markers (`M2M_STATIC_MARKERS=legs`): the arms hang loosely in a static pose, so the arm and trunk markers are placed from the motion trials (`legs_only` leaves the pelvis markers to the motion trials too, `all` places every marker). It is switched on by `M2M_STATIC=1` (`static = true` in a profile's `[ik]` table, as in the profiles in `datasets/`); `run_all.sh` and `mocap2myo run` set it when no profile is given. The default in `pipeline/config.py` is `0`, so a stage run on its own (for example `pipeline/solve_ik.py`) needs `M2M_STATIC=1`.

On the public ramp data below, the calibration without the static trial leaves the hip, knee and ankle several degrees further from Vicon Plug-in-Gait.

(no-standing)=
## Without a static trial or any standing

A recording in which the person never stands still has nothing that fixes the joints' zero: the calibration then places the leg markers from the motion alone, and every hip, knee and ankle angle carries an offset. The report flags it (`calib_stand` 0, WARN). In that case the calibration uses mid-stance frames of walking instead, with only the foot on the floor held flat (`M2M_CALIB_MID_STANCE`, on by default; frames where one foot's heel and toe are slow and on the floor for at least 0.3 s). That fixes how high the foot markers sit on the foot, but not the hip and knee zero, so it narrows the offset without removing it.

Ramp data (36 level-walking trials, 3 subjects), offset of our angles from Vicon Plug-in-Gait (left / right):

| Calibration | Hip flexion | Knee flexion | Ankle dorsiflexion |
|---|---|---|---|
| Static trial (default) | −10.1 / −11.6° | +1.7 / +0.8° | +2.8 / +3.3° |
| No static trial, motion only | −14.9 / −14.1° | +6.5 / +3.9° | +10.5 / +11.3° |
| No static trial, mid-stance flat foot | −13.9 / −12.6° | +6.2 / +3.4° | +8.3 / +10.9° |

The correlations do not change (knee r = 0.99–1.00). On a public OptiTrack recording with two markers per foot (Motive Baseline 37) and no standing, the median ankle angle went from 16–17° to 10–14° of dorsiflexion and the time at the ankle's limit halved; the hips did not change. A few seconds of standing still, recorded as its own trial or at the start of a trial, remain the remedy.
