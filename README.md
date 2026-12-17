# NEXORA

[![CI](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml/badge.svg)](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/images/pick_place_hard.gif" alt="Franka Panda picking the blue cube from three rotated cubes and placing it on the green target" width="420">
  <img src="docs/images/stack.gif" alt="Franka Panda stacking the blue cube on the yellow cube on the green target" width="420">
</p>

**Robot pick-and-place in simulation, solved four ways and measured the same way.**

A Franka Panda arm gets an instruction like *"put the blue cube on the green square"*. NEXORA
builds and compares the main approaches to robot learning on that task:

1. **Modular pipeline:** a pretrained open-vocabulary detector (OWLv2) finds the objects in the
   camera image, depth turns them into 3D positions and rotations, inverse kinematics moves the
   arm. No training.
2. **End-to-end vision-language-action model:** SmolVLA (450M parameters), fine-tuned on 100
   demonstrations, maps camera images and text straight to joint targets.
3. **Reinforcement learning:** SAC learning from its own attempts, from scratch and guided by
   demonstrations.
4. **Reusable skills:** reach, grasp and place, with checks and retries, composed into a two-step
   stacking task.

Every result comes from seeded scenes, with a 95% confidence interval and a JSON report in
[`docs/results/`](docs/results/), so it can be checked and reproduced.

<p align="center">
  <a href="docs/videos/nexora_demo.mp4"><img src="docs/images/demo_poster.jpg" alt="Demo video: the robot's camera view with the detector's boxes on the blue cube and the green square" width="560"></a>
  <br>
  <a href="docs/videos/nexora_demo.mp4"><b>Watch the 34-second demo</b></a>: the vision pipeline finds and
  places the named cube, then SmolVLA, trained end-to-end, moves the wrong one.
</p>

> **Status (v0.2.0):** simulation only (MuJoCo). All phases of the [project plan](#roadmap) are done
> except the real robot, which is out of scope.

## Results at a glance

| Approach | Task | Success (95% CI) |
|---|---|---|
| **Vision pipeline** (OWLv2 + depth + IK), no training | instruction, 3 rotated cubes, camera only | **100%** (93-100) |
| SmolVLA, fine-tuned 10,000 steps | same | 0% (0-7) |
| **Demo-guided SAC** (imitation + RL), 3 seeds | one cube, exact positions | **87%** (80-91) |
| Imitation only (same demonstrations), 3 seeds | same | 25% (19-33) |
| SAC from scratch, 200,000 steps | same | 2% (0-10) |
| **Skills with checks and retries** | stack two cubes, 1 cm perception noise | **70%** (56-81) |
| Same skills, planned once without checks | same | 48% (35-62) |

The first five rows are measured on held-out scenes (seeds 1000-1049) that no development run used.
The sections below give the details, including what failed and why.

## 1. Modular pipeline vs. end-to-end model

50 scenes per entry. **Easy:** one red cube. **Hard:** red, blue and yellow cubes, all randomly
rotated, and the instruction names one at random.

| Policy | Easy | Hard | Hard, held-out seeds | Mean placement error (hard) |
|---|---|---|---|---|
| Scripted (given exact positions) | 100% (93-100) | 100% (93-100) | not run | 5.5 mm |
| **Vision: OWLv2 + depth** | 100% (93-100) | **100% (93-100)** | **100% (93-100)** | **2.7 mm** |
| SmolVLA, fine-tuned 4,000 steps | not run | 0% (0-7) | 2% (0-10) | n/a |
| SmolVLA, fine-tuned 10,000 steps | not run | 0% (0-7) | 0% (0-7) | n/a |

The scripted policy is a reference: the simulator hands it the exact object positions. The vision
policy only sees camera images and the text instruction, and matches it.

### Generalisation

Each variation uses exactly the same cube and target layout as the hard scene with the same seed,
then changes one thing:

![The four test conditions](docs/images/variations.png)

| Policy | Hard | Distractors | Lighting | Unseen colours |
|---|---|---|---|---|
| Scripted (given exact positions) | 100% | 100% | 100% | 100% |
| **Vision: OWLv2 + depth** | 100% | **98%** (90-100) | 100% | 100% |
| SmolVLA, fine-tuned 4,000 steps | 0% | 0% | 0% | 2% |

- **Distractors:** a green ball that looks like the target, and a cylinder painted the same colour
  as the cube to pick.
- **Lighting:** random brightness, light direction and colour tint.
- **Unseen colours:** the cube to pick is purple or orange. The SmolVLA demonstrations only ever
  contained red, blue and yellow.

Without matching the cube's rotation, hard-scene success drops to **88%** (scripted) and **86%**
(vision). Estimating the rotation from the depth image recovers 100%.

### Can an end-to-end model replace the pipeline?

Not at this data scale. SmolVLA was fine-tuned on 100 demonstrations, first for 4,000 steps, then
continued to 10,000:

| SmolVLA training steps | Hard scenes | No cube moved | Wrong cube moved |
|---|---|---|---|
| 6,000 | 0/20 | 18 | 1 |
| 8,000 | 0/20 | 13 | 6 |
| 10,000 | 0/50 | 32 | 14 |
| 10,000, held-out scenes | 0/50 | 36 | 13 |

<p align="center">
  <img src="docs/images/smolvla_wrong_cube.gif" alt="SmolVLA picking the red cube although the instruction asked for the yellow one" width="320">
</p>

With more training the model acts more often, but when it moves a cube it is usually the wrong one:
asked for the **yellow** cube, it carries the **red** one to the target. It learned *how* to pick and
place, not *which* cube the words refer to. The failure is in the model, not the setup:

1. **Execution bug, found and fixed.** SmolVLA gives joint targets every 0.1 s. Jumping straight to
   each one made the arm jerk; even perfect demonstration actions replayed that way succeeded in
   only 5/10 scenes. Gliding smoothly between targets gives 10/10.
2. **The inputs are correct.** On training demonstrations the model's predicted actions are close to
   the recorded ones (0.019 rad mean error), with camera names and normalization checked.
3. **The pipeline can work.** Trained on a single demonstration until memorized, SmolVLA reproduces
   it closed-loop: it picks the right cube and puts it down next to the target.
4. **The colour word acts as a fixed shift, not a pointer.** [`scripts/probe_smolvla.py`](scripts/probe_smolvla.py)
   keeps the scene and the sampling noise fixed, changes only the colour word, and finds where the
   predicted motion first reaches down (50 hard scenes × 3 noise draws × 3 words = 450 predictions).
   The gripper comes down within 4 cm of the named cube in only 34 of 450, and next to no cube at all
   in 360. Of the 90 reaches that do land on a cube, 34 land on the named one, about the one-in-three
   rate of picking at random. Changing the word moves the reach point by nearly the same amount in
   every scene: "yellow" lands 7.5 cm (±4 cm) to one side of "red", "blue" 3 cm to the other. The
   model has tied each word to a direction on the table rather than to the cube of that colour in the
   image. Run closed-loop on the same 50 scenes, it delivers the named cube 0 times and a different
   cube 2 times. Report: [`docs/results/smolvla_probe.json`](docs/results/smolvla_probe.json).

Grounding the instruction would likely take many more demonstrations per colour, more than a free
GPU quota allows, so it is left as future work. The Kaggle notebooks are in [`notebooks/`](notebooks/).

## 2. Reinforcement learning: from 2% to 87% with demonstrations

The RL policies see exact positions (not camera images) and move the gripper in small steps, on the
easy task (one cube, random position and target). Final test: held-out scenes 1000-1049.

| Policy | Seed 0 | Seed 1 | Seed 2 | All seeds | Mean placement error |
|---|---|---|---|---|---|
| SAC from scratch, 200,000 steps | 1/50 | not run | not run | 2% (0-10) | 211 mm |
| Imitation only (50 demonstrations) | 18/50 | 9/50 | 11/50 | 25% (19-33) | 70-99 mm |
| **Demo-guided SAC** (imitation, then RL) | **42/50** | **43/50** | **45/50** | **87% (80-91)** | **29-34 mm** |

![Learning curves](docs/images/rl_curves.png)

**Demo-guided SAC** ([`src/nexora/rl/demo_sac.py`](src/nexora/rl/demo_sac.py)) uses 50 demonstrations
from a hand-written controller in three standard ways: the policy first imitates them, half of every
training batch comes from them, and an extra imitation term pulls the policy towards them only where
the critic agrees the demonstration is better (Nair et al., 2018; Ball et al., 2023). RL then more
than triples the success of imitation alone, on every seed. From scratch, SAC almost never finds the
task by random exploration.

The reported policy is the checkpoint that scored best on separate validation scenes (500-519).
Seed 2 peaked at 80,000 steps and then slipped (its last model scores 30/50), which is why the
validation step exists. The policy still trails its teacher, the scripted controller (100%).

**The first attempt failed, and the reasons were in my code.** The first 9-hour runs (Kaggle logs)
scored 0-6%. Short diagnostic runs found three bugs before any more long runs:

1. **Reward hacking.** The reward paid about 3 per step for holding the cube above the target, and
   5 once for finishing. Hovering forever was worth more than finishing, so the agent learned not to
   finish. Now it is paid for *progress* (potential-based shaping, Ng et al., 1999): waiting costs a
   little, finishing pays.
2. **The reward dropped just before success.** Lowering the cube made it stop counting as "lifted",
   so putting it down looked like losing progress. The progress measure no longer drops on the way
   to success (a test checks this along the hand-written controller's path).
3. **Unscaled inputs.** Positions in metres made the last few centimetres a difference of about 0.01,
   which a network barely sees. Scaling the inputs more than doubled imitation success in a trial
   (12/50 to 30/50). The final version uses fixed scales from the workspace geometry, not from the
   demonstrations, so the agent trained from scratch gets no information from them.

The settings of demo-guided SAC were chosen in short trials watched on scenes 0-19, so the final
test uses held-out scenes that no trial saw.

## 3. Reusable skills and a two-step task

[`src/nexora/skills.py`](src/nexora/skills.py) splits manipulation into skills that report whether they
worked: **reach**, **grasp** (checked with the finger gap) and **place** (checked by looking again).
They compose into *"put the yellow cube on the green square, then stack the blue cube on it"*. To
test them under imperfect perception, every position the robot sees gets a random horizontal error:

![Stacking success vs. perception noise](docs/images/stack_ablation.png)

| Perception noise (std. dev.) | Look again, check, retry | Look again, check, no retry | Plan once, no checks |
|---|---|---|---|
| 0 cm | 50/50 | 50/50 | 50/50 |
| 0.5 cm | 47/50 | 40/50 | 43/50 |
| 1 cm | **35/50** | 21/50 | 24/50 |
| 1.5 cm | 17/50 | 5/50 | 12/50 |
| 2 cm | 4/50 | 1/50 | 4/50 |

- **Retrying is what helps:** at 1 cm of noise, 70% against 48% without checks.
- **Checking without retrying is worse than not checking.** A noisy check sometimes rejects a
  placement that was fine, and the robot gives up.
- **Checks can be fooled too.** At 1 cm, 13 episodes failed although every check passed.

## 4. Physics: how heavy and how slippery?

![Success vs. cube mass and friction](docs/images/physics_sweep.png)

The scripted policy succeeds 20/20 up to a 0.1 kg cube, 16/20 at 0.2 kg and never from 0.3 kg; and
20/20 down to a friction coefficient of 0.5, never at 0.4 or below. This points to the simulated
gripper's grip force as the limit, not the controller: friction times grip force must hold the
cube's weight.

## Failure analysis: the vision pipeline's one miss in 300 scenes

![Detector box on the right cube, with the decoy cylinder poking into it](docs/images/vision_failure_distractors.png)

In distractor scene 33 the detector found the **right** cube, but the yellow decoy cylinder stands
just in front of it and, from the camera's angle, its top overlaps the cube's detection box. The
localization step takes the highest points in the box as the cube's top face, and the cylinder is
1 cm taller than the cube, so the position estimate moved 80 mm and the grasp missed. This is a
geometric assumption in the localization ("the highest thing in the box is the object"), not a
detection error. It is reported rather than patched: changing code to fix a failure in the test set
would quietly bias the evaluation.

## How it works

| Step | What happens | Code |
|---|---|---|
| See | A fixed RGB-D camera renders colour and depth images | `src/nexora/sim/camera.py` |
| Find | Pretrained OWLv2 finds "a blue cube" and "a green square" from text | `src/nexora/perception/detector.py` |
| Locate | Depth turns each box into a 3D position; the cube's top face gives its rotation | `src/nexora/perception/localize.py` |
| Act | Inverse kinematics moves the gripper to pick and place | `src/nexora/control/`, `src/nexora/policies/` |
| Learn | SmolVLA fine-tuning (Kaggle GPU); SAC and demo-guided SAC (CPU) | `notebooks/`, `src/nexora/rl/` |
| Compose | Skills with checks and retries, chained into multi-step tasks | `src/nexora/skills.py` |
| Measure | Seeded scenes, 95% confidence intervals, which cube moved, versioned JSON reports | `scripts/evaluate.py`, `src/nexora/core/` |

Design decisions and the reasons for them are in [`docs/design.md`](docs/design.md).

| Colour camera | Depth camera | Pretrained detector |
|---|---|---|
| ![Camera colour image](docs/images/camera_rgb.png) | ![Camera depth image](docs/images/camera_depth.png) | ![Pretrained detector finding the cube and target](docs/images/detections.png) |

## Roadmap

Progress against the phases of the original project plan. The plan targets a humanoid eventually;
a Franka Panda arm serves as the development platform.

| Phase | Plan | Status |
|---|---|---|
| 0 Discovery | Benchmark, simulator, robot | Done: MuJoCo, Franka Panda, seeded pick-and-place |
| 1 Foundation | Package, tests, CI, logging, schemas | Done: CI on Python 3.11-3.13, versioned report schema |
| 2 Simulation slice | Scene, reset/step, success check, replay | Done |
| 3 Classical baseline | Scripted policy, metrics, evaluation command | Done: 100% |
| 4 Imitation learning | Demonstrations, training, comparison | Done: SmolVLA fine-tune with failure analysis |
| 5 Reinforcement learning | Environment, reward, training, comparison | Done: SAC, reward bugs found and fixed |
| 6 Combined learning and skills | Demos + RL, reusable skills, multi-step task, ablation | Done: demo-guided SAC (87%), stacking ablation |
| 7 Robustness | Variations, held-out tests | Done: distractors, lighting, colours, mass, friction |
| 8 Real robot | Hardware adapter and safety | Out of scope (no hardware) |
| 9 Release | Versioned release, notes, licence | Done: v0.2.0, [CHANGELOG](CHANGELOG.md), Apache-2.0 |

## Quick start

Requires Python 3.11+ and Git.

```bash
git clone https://github.com/Apoo3va/nexora.git
cd nexora
python -m venv .venv
.venv\Scripts\activate             # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -e ".[dev,vision,rl]"
python scripts/download_assets.py  # Franka Panda model (~44 MB)
pytest                             # 113 tests (2 slow model tests skipped by default)
```

Try it:

```bash
python scripts/demo_pick.py --seed 1 --difficulty hard          # watch a pick-and-place
python scripts/demo_pick.py --seed 0 --difficulty distractors   # with look-alike distractors
python scripts/evaluate.py --policy vision --difficulty hard    # full 50-scene evaluation
python scripts/evaluate_stack.py --episodes 5                   # skills and stacking ablation
python scripts/record_video.py                                  # demo video (needs ffmpeg)
python scripts/train_rl.py --method demo_sac --steps 20000      # demo-guided SAC (CPU)
```

The first vision run downloads OWLv2 (~600 MB). It runs on a CPU, about 5 s per detection. SmolVLA
fine-tuning needs a GPU, and the full RL runs take hours: both run on free Kaggle machines
([`notebooks/`](notebooks/)).

## Project structure

```text
src/nexora/
  sim/          MuJoCo scenes, cameras, pixel <-> 3D conversion
  tasks/        pick-and-place (layouts, variations, physics) and two-cube stacking
  perception/   pretrained detector and 3D localization from depth
  control/      inverse kinematics and Panda controller
  policies/     scripted baseline, vision policy, SmolVLA controller
  rl/           Gymnasium environment, demo-guided SAC, input scaling
  skills.py     reach, grasp and place with checks, and their composition
  data/         demonstration recorder (for fine-tuning SmolVLA)
  core/         report schemas, statistics, logging
scripts/        demos, evaluation, sweeps, RL training, plots and GIFs
tests/          unit and integration tests (run in CI on Python 3.11-3.13)
notebooks/      SmolVLA and RL runs on free Kaggle machines
docs/           design notes, images and evaluation reports
```

## What I learned

- **Measure, don't eyeball.** Bugs only showed up because every run was scored over 50 seeded
  scenes: the detector losing the green target, jerky SmolVLA motion, a reward that paid for
  hovering.
- **When RL fails, suspect the reward first.** The agent did exactly what my reward asked for. Short
  diagnostic runs that showed *how* episodes failed found three bugs that 9-hour runs had hidden.
- **Keep test scenes out of every decision.** Development, validation (checkpoint choice) and final
  test scenes are separate seed ranges, and settings tuned while watching some scenes are tested on
  others.
- **Check what a metric does not see.** The first SmolVLA reports said "the cube did not move". A GIF
  showed the robot had moved a different cube. Reports now record which cube moved.
- **Demonstrations change what is learnable.** Imitation alone reached 25% and RL alone 2%;
  together, 87%.
- **Pretrained does not mean plug-and-play.** A pretrained detector with depth and classical control
  reached 100% with no training. A pretrained robot model, with 100 demonstrations, learned the
  motion but not the instruction.

## Limitations

- Simulation only: no physical robot has been tested.
- Simple objects (coloured cubes) on a table, seen by a fixed, calibrated camera.
- The vision pipeline uses one camera view, so hidden objects cannot be found, and it assumes the
  highest surface in a detection box belongs to the object (see the failure analysis).
- The RL policies use exact positions rather than camera images, on the one-cube task.
- SmolVLA was fine-tuned on 100 scripted demonstrations only; it does not follow the instruction
  (each colour word shifts the reach by a fixed amount instead of picking out a cube).
- The perception noise in the stacking ablation is drawn fresh at every look; a real detector's
  errors are partly systematic, which retries would not fix.

## Third-party assets

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0), downloaded by `scripts/download_assets.py`, not stored in this repo.
- [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) open-vocabulary detector
  (Apache-2.0), downloaded from Hugging Face on first use.
- [SmolVLA](https://huggingface.co/lerobot/smolvla_base) and [LeRobot](https://github.com/huggingface/lerobot)
  (Apache-2.0), used for fine-tuning on Kaggle.
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3) and
  [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (MIT) for reinforcement learning.

## Licence and citation

Apache-2.0, see [`LICENSE`](LICENSE). To cite NEXORA, use [`CITATION.cff`](CITATION.cff) (GitHub shows a
"Cite this repository" button).
