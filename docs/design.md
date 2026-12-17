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
the SmolVLA fine-tune runs on a free cloud GPU (Kaggle T4), and RL, which needs no GPU but many CPU
hours, runs on free Kaggle CPU machines.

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
- **Seed ranges, all in one place.** Development and most reports: 0-49. Short RL trials were also
  watched on 0-19. RL validation (learning curves, checkpoint choice): 500-519. Held-out test:
  1000-1049. Demonstrations: 2000+. RL training scenes: 100000+.
- **Versioned reports.** Every evaluation writes a JSON report with a `schema_version`
  (`src/nexora/core/schemas.py`). Loading checks it: unknown fields, a success count that does not
  match the episodes, or a repeated seed are errors. A test validates every report in
  `docs/results/`.

## SmolVLA setup

- **Data:** 100 successful scripted demonstrations on the hard task, recorded at 10 Hz with the front
  and wrist cameras (256x256), 8 state values (7 joint angles and the gripper opening) and 8 action
  values (7 joint targets and gripper open or closed).
- **Model:** `lerobot/smolvla_base` (450M parameters, 100M trained), with the camera names mapped to
  the ones the base model expects (`front` to `camera1`, `wrist` to `camera2`).
- **Execution:** the model predicts 50 actions at a time; 10 are executed (1 second) before it looks
  at the cameras again.

## Reinforcement learning

- **What the agent sees and does.** Exact positions (20 numbers: gripper, cube, target, cube height
  and rotation, and its own commanded position) and small Cartesian moves of the gripper plus
  open/close, 10 times a second. Inverse kinematics turns each move into joint targets. Starting
  from positions rather than images keeps RL cheap enough for a free CPU.
- **A held command.** The commanded gripper position is kept between actions, like a real position
  controller, and is part of the observation. It may run at most 2 cm ahead of the real gripper, so
  it cannot wind up while the gripper is blocked.
- **Reward: pay for progress, not for being in a good state.** The first reward paid per step for
  reaching, lifting and carrying, plus 5 for finishing. Holding the cube over the target forever was
  worth more than finishing, and SAC learned exactly that. Potential-based shaping (Ng et al., 1999)
  pays `0.99 * progress(next) - progress(now)`, plus 10 on success, which does not change which
  behaviour is best and makes waiting cost a little. Progress is built so that it never drops on the
  way to success: once the cube is over the target, being lifted stops counting, so lowering it is
  not a loss.
- **Scaled inputs.** Each observation value is shifted and scaled by fixed constants chosen from the
  workspace geometry, saved inside the model. Fixed constants rather than statistics from the
  demonstrations, so the agent trained from scratch gets no information from them.
- **Demo-guided SAC.** 50 hand-written demonstrations are used three ways: behaviour cloning before
  RL, half of every training batch, and an imitation term after each SAC update, applied only where
  the critic rates the demonstrated action higher than the policy's own (Q-filter). Four settings
  stop RL from undoing the imitation: the critic learns alone for the first 10,000 updates, the
  policy learns 30 times more slowly than the critic (1e-5), the entropy weight is fixed and small
  (0.01), and five critics are used with the most pessimistic one taken, which curbs overestimated
  values for untried actions. Without them, success fell from about 50% to 0% within 5,000 steps in
  trials.
- **How the settings were chosen.** Short trials (30,000-60,000 steps), watched on scenes 0-19, and
  a step-by-step trace of failing episodes. The final runs test on held-out scenes 1000-1049.
- **Choosing the checkpoint.** RL success can drift during training. Every 20,000 steps the policy
  is scored on validation scenes 500-519 and the best is kept; that checkpoint is the one tested.
  The last model's test score is recorded too.

## Skills

- **Small skills that say whether they worked.** `reach`, `grasp` and `place` each return
  `SkillResult(ok, reason)`. A grasp is checked by the finger gap (a cube keeps the fingers about
  5 cm apart), a placement by looking again.
- **Skills only see through `Perception`.** It can add a random position error at every look, which
  makes it possible to measure what checks and retries are worth.
- **The ablation.** Three ways of chaining the same skills: look again, check and retry; look again
  and check without retrying; look once and run the plan without checks. All three see the same
  noise draws for a given scene.
