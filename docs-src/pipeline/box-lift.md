# Task: box lifting

The box-lifting task (`tasks/box_lift/`, chosen with `M2M_TASK=box_lift` or `task = "box_lift"` in a profile; it is also that setting's default) is for recordings in which a person lifts a box from a platform onto a shelf and back, with the box, the shelf, the platform and the floor tracked by their own markers. Its marker stage (`tasks/box_lift/box_fit.py`) reads the object markers as that file describes them: a template trial with the box markers labelled (`TEMPLATE_TRIAL`), the box's size (`BOX_SIZE`) and mass (`BOX_MASS`). Another setup needs its own values there, or a task package of its own ({doc}`../getting-started/your-data`).

(stage-ref)=
## Stage 4 · Reference construction: floor alignment, box pose, grasp and support labels

```{container} m2m-files
`tasks/box_lift/build_reference.py`
```

- The body is aligned with the floor: the model's soles are put on the platform the box is lifted from while the feet stand on it.
- Box size: width and height from the marker layout; length from the distance between the palms while carrying. Box mass: `BOX_MASS` in `tasks/box_lift/box_fit.py`.
- Shelf top height = height of the box bottom while the box rests on the shelf.
- Grasp label: the box is off the floor and shelf, and that palm is close enough to the box surface.
- Support state (floor, hands, shelf) is labelled, and each carry cycle is found: box lifted off the floor until it is set back down.

```{container} m2m-io
**Out** `ref/` (`M2M_REF_DIR`)
```

(stage-qa)=
## Stage 5 · QA gating and carry-cycle segmentation

```{container} m2m-files
`pipeline/qa.py` · `tasks/box_lift/build_dataset.py` · `pipeline/report.py`
```

- Each carry cycle becomes one clip at 100 Hz.
- Clips that fail the checks are dropped automatically: 95th-percentile marker residual above 6 cm, unsolved frames, sudden root jumps, pelvis markers far off, or the pelvis turning too fast (IK loses the pelvis when a deep squat goes past the model's limits).
- A manual review on top: subjects or single cycles listed in `EXCLUDE` (`tasks/box_lift/build_dataset.py`) after viewing the reference motions are left out.
- `report.py` grades every trial on gaps, fit, leave-one-marker-out prediction, joint flips and standing posture (PASS / WARN / FAIL with reasons). It does not drop anything by itself.

```{container} m2m-io
**Out** `data/<M2M_DATA>/`
```
