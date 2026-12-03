# Muscle forces

```{container} m2m-files
`pipeline/muscles.py` · `mocap2myo/muscles.py` (the optimisation) · `pipeline/validate/emg_compare.py`
```

An optional step (`mocap2myo run --muscles`): each frame's muscle activations by **static optimisation**, the least sum of squared activations whose moments match the net joint moments from the inverse dynamics (Crowninshield & Brand 1981), with the model's own muscle geometry and force properties.

- **Which moments.** The joints whose loads are determined (`M2M_MUSCLE_JOINTS=auto`): L5/S1, the shoulders and the elbows from the top down; the hips, knees and ankles too where the trial's ground reaction is measured by force plates.
- **Muscle model.** Each muscle's maximum isometric force, force–length and force–velocity curves and passive force, and its moment arms about every matched joint axis, all from the MuJoCo model in the frame's pose (moment arms checked against MuJoCo's own to 1e-9).
- **Reserve torques.** One per matched moment, with a high cost (`M2M_MUSCLE_RESERVE`, 1 N m): near zero where the muscles can supply the moment, the remainder where they saturate. They show where the model is too weak, rather than hiding it.
- **L5/S1 compression from the muscles**: the net force on the trunk above L5/S1 minus the pull of every muscle crossing it, the muscle-level counterpart of the single-equivalent-muscle estimate.

```{container} m2m-io
**In** `ik/`, `kin/`

**Out** `kin/muscles/<trial>.npz` (`M2M_MUSCLE_DIR`): activation and force per muscle and frame, the reserve torques, the matched moments, the muscle-based L5/S1 compression
```

## Against EMG

`pipeline/validate/emg_compare.py` compares the activations with surface EMG recorded in the same trials, channel by channel: the correlation of the EMG envelope with the model activation, the lag at which they agree best, and the cycle-averaged profiles. A C3D's analog channels are mapped to model muscles with `M2M_EMG_MAP`; a task can bring its own EMG reader (`tasks/<task>/emg.py`). Static optimisation adds no co-contraction beyond what the joint moments need, so muscles that co-contract in the EMG are expected to differ.
