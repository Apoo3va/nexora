# Design decisions

Short notes on the main choices in NEXORA and why they were made.

## Simulation: MuJoCo with the Franka Panda from MuJoCo Menagerie

MuJoCo is fast, accurate for contact, runs headless in CI, and needs no GPU. The Panda model comes
from MuJoCo Menagerie, pinned to one commit and downloaded by `scripts/download_assets.py` rather
than copied into the repository. The scene is built with `MjSpec`, which attaches the robot to the
table scene under the prefix `panda/`.

## Pretrained models instead of training from scratch

The development laptop has a GTX 1650 with 4 GB of memory, which cannot train modern vision models.
So the vision pipeline uses a pretrained open-vocabulary detector (OWLv2) with no training at all,
and the only training in the project, the SmolVLA fine-tune, runs on a free cloud GPU (Kaggle T4).

## Modular pipeline: detector + depth + inverse kinematics

Each stage can be tested on its own, and failures can be traced to one stage:

- **Detection:** OWLv2 finds "a blue cube" and "a green square" from text.
- **Localization:** the depth image turns a detection box into 3D points. Only the top face of the
  object is used (the highest points in the box), which avoids the table and the sides of the cube.
  The target square is flat, so only points at table height are used for it.
- **Rotation:** the cube's rotation is estimated from its top face, by finding the angle that gives
  the smallest bounding box. A cube looks the same every 90 degrees, so angles are folded into
  -45 to 45 degrees.
- **Motion:** damped least-squares inverse kinematics, with smooth joint-space interpolation.

## Fixes that came from evaluation

- **Independent scoring per text query.** OWLv2's default post-processing gives each box only its
  single best label. The slightly bluish green target was labelled "a blue cube", so the target
  disappeared. Scoring every query independently fixed it.
- **Flat target localization.** A cube next to the target sometimes fell inside the target's
  detection box and was mistaken for it. Using only table-height pixels for the target fixed it.
- **Smooth SmolVLA action execution.** SmolVLA outputs one set of joint targets every 0.1 s. Jumping
  straight to each new target made the arm jerk; replaying perfect demonstration actions that way
  succeeded in only 5 of 10 scenes. Gliding from one target to the next, like the demonstrations,
  gives 10 of 10 (`tests/test_action_replay.py`).

## Evaluation

- **Seeds, not hand-picked scenes.** Every scene comes from a seeded random draw, so any result can
  be reproduced exactly with `--seed`.
- **Separate seed ranges.** Fixes were developed on seeds 0-49, then the final vision system was also
  tested on unseen seeds 1000-1049. Training demonstrations use seeds 2000-2099, so no test scene is
  ever used for training.
- **Confidence intervals.** Success rates are reported with a 95% Wilson interval, because 50 episodes
  cannot distinguish 100% from, say, 95%.
- **Paired generalisation tests.** The distractor, lighting and unseen-colour variations reuse the
  exact cube and target layout of the hard scene with the same seed and change only one thing, so a
  drop in success can be traced to that one change.
- **Which cube moved.** Reports record every cube that moved more than 2 cm, so a policy that picks
  the wrong cube is distinguished from one that does nothing.
- **Seeded SmolVLA noise.** SmolVLA samples each action chunk starting from random noise. Its random
  generator is seeded per scene, so SmolVLA results are repeatable too.

## SmolVLA setup

- **Data:** 100 successful scripted demonstrations on the hard task, recorded at 10 Hz with the front
  and wrist cameras (256x256), 8 state values (7 joint angles and the gripper opening) and 8 action
  values (7 joint targets and gripper open or closed).
- **Model:** `lerobot/smolvla_base` (450M parameters, 100M trained), with the camera names mapped to
  the ones the base model expects (`front` to `camera1`, `wrist` to `camera2`).
- **Execution:** the model predicts 50 actions at a time; 10 are executed (1 second) before it looks
  at the cameras again.
