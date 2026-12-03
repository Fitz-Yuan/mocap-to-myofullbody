# Validation summary

The pipeline's results were checked on public data against something independent of them: another lab's processing of the same markers, a different measurement of the same motion, or a physical measurement. The marker residual alone is not enough: it says how tightly the model was fitted to the markers it saw, not whether the joint angles are right ({doc}`joint-angles`).

| Check | Reference | Result | Page |
|---|---|---|---|
| Joint angles, public walking data | Vicon Plug-in-Gait output in the same C3D files (36 trials, 3 subjects) | knee flexion r = 0.995–0.997, hip flexion 0.991–0.994 (RMS after the offset 1.6–2.6°) | {doc}`public-data` |
| Joint angles and moments, public data | AddBiomechanics' own IK and ID on the same markers (5 subjects; walking, sit-to-stand, stairs) | hip and knee flexion r = 0.995–1.000; hip, knee and low-back moments in sit-to-stand r = 0.99–1.00 | {doc}`addbiomechanics` |
| Joint angles, simultaneous inertial capture | Xsens MVN suit worn at the same time (13 people, industrial tasks) | knee flexion r = 0.99 (median), RMS after the offset 6–7° | {doc}`xsens` |
| Whole-body dynamics, every model | force plates of two public gait datasets | RMS of the predicted total vertical force 1.8–6.4 % of body weight | {doc}`public-data` |
| Gap filling | hidden stretches of measured trajectories, against established fills | rigid body fill 2–7 mm where it applies; spline only for short gaps | {doc}`gap-benchmark` |
| Settings | each setting varied around its value | conventional values sit on flat parts of the curves | {doc}`sensitivity` |

Where the numbers come from: four public datasets, all CC BY 4.0: Vielemeyer et al. 2026 (Vicon, ramps), Schreiber & Moissenet 2019 (Qualisys, gait speeds), Maurice et al. 2019 (AnDyDataset, Qualisys with an Xsens suit), and the AddBiomechanics Dataset (Werling et al. 2024; its Falisse et al. 2017 part). The settings and their sources are on {doc}`parameters`.

## Known limits

- **Offsets are not errors by themselves.** Against Plug-in-Gait the hip flexion is about 10° lower and the elbow 6–12°; against Xsens the elbow is about 20° lower. These come from different definitions of the segments (Plug-in-Gait's pelvis from the ASIS and PSIS markers, Xsens' elbow from its own skeleton); the correlations and the RMS after the offset are the comparable part.
- **Walking moments** agree less with AddBiomechanics than those of sit-to-stand (leg moments r 0.79–0.94): its dynamics pass adjusts the kinematics and the body's mass properties to the measured forces, while the pipeline keeps the kinematics as fitted ({doc}`addbiomechanics`).
- **Muscle forces** are an estimate: where the model's muscles cannot supply a joint moment, reserve torques make up the rest and show where ({doc}`../pipeline/muscles`).
