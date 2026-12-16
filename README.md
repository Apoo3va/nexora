# NEXORA

[![CI](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml/badge.svg)](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/images/pick_place_hard.gif" alt="Franka Panda picking the blue cube from three rotated cubes and placing it on the green target" width="480">
</p>

**Language-guided robot pick-and-place with pretrained AI models, in simulation.**

Give the robot an instruction like *"put the blue cube on the green square"*. NEXORA compares two
ways of turning that into robot motion with pretrained models:

1. **Modular pipeline:** a pretrained open-vocabulary detector (OWLv2) finds the objects in the
   camera image, the depth image turns them into 3D positions and rotations, and inverse kinematics
   moves the arm. No training.
2. **End-to-end model:** a pretrained vision-language-action model (SmolVLA, 450M parameters),
   fine-tuned on 100 demonstrations, outputs joint targets directly from camera images and text.

Both are tested on the same seeded scenes, including scenes with look-alike distractors, changed
lighting and cube colours never seen before.

> **Status:** simulation only (MuJoCo), with a Franka Panda arm. The modular pipeline is complete
> and evaluated. The SmolVLA fine-tune is evaluated and its failure is analysed below; a longer
> training run is in progress.

## Results

50 scenes per entry, success rate with 95% confidence interval. **Easy:** one red cube. **Hard:**
red, blue and yellow cubes, all randomly rotated, and the instruction names one at random.

| Policy | Easy | Hard | Hard, held-out seeds | Mean placement error (hard) |
|---|---|---|---|---|
| Scripted (given exact positions) | 100% (93-100) | 100% (93-100) | not run | 5.5 mm |
| **Vision: OWLv2 + depth** | 100% (93-100) | **100% (93-100)** | **100% (93-100)** | **2.7 mm** |
| SmolVLA, fine-tuned 4,000 steps | not run | 0% (0-7) | 2% (0-10) | n/a |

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

### Ablation: does turning the gripper matter?

Without matching the cube's rotation, hard-scene success drops to **88%** (scripted) and **86%**
(vision). Estimating the rotation from the depth image recovers 100%.

Every number above comes from a JSON report in [`docs/results/`](docs/results/), with the seed,
instruction, outcome and software versions of each scene.

## Failure analysis

### Vision pipeline: one miss in 300 test scenes

![Detector box on the right cube, with the decoy cylinder poking into it](docs/images/vision_failure_distractors.png)

Across its six evaluations (easy, hard, held-out, distractors, lighting, unseen colours) the vision
pipeline failed once. In distractor scene 33 the detector found the **right** cube, but the yellow decoy cylinder stands
just in front of it and, from the camera's angle, its top overlaps the cube's detection box. The
localization step takes the highest points in the box as the cube's top face, and the cylinder is
1 cm taller than the cube, so the position estimate moved 80 mm and the grasp missed. This is a
geometric assumption in the localization ("the highest thing in the box is the object"), not a
detection error. It is reported rather than patched: changing code to fix a failure in the test set
would quietly bias the evaluation.

### SmolVLA: learns the motion, not the instruction

<p align="center">
  <img src="docs/images/smolvla_wrong_cube.gif" alt="SmolVLA picking the red cube although the instruction asked for the yellow one" width="320">
</p>

Asked to *"put the **yellow** cube on the green square"*, the fine-tuned SmolVLA picks up the
**red** cube and carries it to the target. Step by step:

1. **Execution bug, found and fixed.** SmolVLA gives joint targets every 0.1 s. Jumping straight to
   each one made the arm jerk; even perfect demonstration actions replayed that way succeeded in
   only 5/10 scenes. Gliding smoothly between targets gives 10/10. Success went from 0% to 0-2%,
   so this was a real bug but not the main problem.
2. **The inputs are correct.** The model's preprocessing maps our camera names to the ones it
   expects, and normalizes state and actions with the dataset statistics.
3. **The pipeline can work.** Trained on a single demonstration until memorized, SmolVLA reproduces
   it closed-loop: it picks the right cube and puts it down next to the target.
4. **The 4,000-step model is underfit.** It fails even on scenes it was trained on, and when it does
   act, it often grasps a cube other than the one named. 4,000 steps is about two passes over the
   100 demonstrations. It learned *how* to pick and place, but not *which* cube from the image and
   the words.

A longer run (10,000 steps) is in progress on Kaggle to measure whether more training fixes this.
The notebooks are in [`notebooks/`](notebooks/).

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. See | A fixed RGB-D camera renders colour and depth images | `src/nexora/sim/camera.py` |
| 2. Find | Pretrained OWLv2 finds "a blue cube" and "a green square" from text | `src/nexora/perception/detector.py` |
| 3. Locate | Depth turns each box into a 3D position; the cube's top face gives its rotation | `src/nexora/perception/localize.py` |
| 4. Act | Inverse kinematics moves the gripper to pick and place | `src/nexora/control/`, `src/nexora/policies/` |
| 5. Measure | Seeded scenes, success rates with 95% confidence intervals, which cube moved | `scripts/evaluate.py` |

Design decisions and the reasons for them are in [`docs/design.md`](docs/design.md).

| Colour camera | Depth camera | Pretrained detector |
|---|---|---|
| ![Camera colour image](docs/images/camera_rgb.png) | ![Camera depth image](docs/images/camera_depth.png) | ![Pretrained detector finding the cube and target](docs/images/detections.png) |

## Quick start

Requires Python 3.11+ and Git.

```bash
git clone https://github.com/Apoo3va/nexora.git
cd nexora
python -m venv .venv
.venv\Scripts\activate             # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -e ".[dev,vision]"
python scripts/download_assets.py  # Franka Panda model (~44 MB)
pytest                             # 47 tests (2 slow model tests skipped by default)
```

Try it:

```bash
python scripts/demo_pick.py --seed 1 --difficulty hard          # watch a pick-and-place
python scripts/demo_pick.py --seed 0 --difficulty distractors   # with look-alike distractors
python scripts/detect_objects.py --seed 7                       # pretrained detector on one image
python scripts/evaluate.py --policy vision --difficulty hard    # full 50-scene evaluation
```

The first vision run downloads OWLv2 (~600 MB). It runs on a CPU, about 5 s per detection; no GPU is
needed. SmolVLA fine-tuning needs a GPU: see [`notebooks/`](notebooks/).

## Project structure

```text
src/nexora/
  sim/          MuJoCo scenes, cameras, pixel <-> 3D conversion
  tasks/        pick-and-place task: seeded layouts, variations, success check
  perception/   pretrained detector and 3D localization from depth
  control/      inverse kinematics and Panda controller
  policies/     scripted baseline, vision policy, SmolVLA controller
  data/         demonstration recorder (for fine-tuning SmolVLA)
scripts/        demos, evaluation, demo recording, dataset conversion, images and GIFs
tests/          unit and integration tests (run in CI on Python 3.11-3.13)
notebooks/      SmolVLA fine-tuning and evaluation on a free Kaggle GPU
docs/           design notes, images and evaluation reports
```

## What I learned

- **Measure, don't eyeball.** Several bugs only showed up because every run was scored over 50
  seeded scenes: the detector losing the green target, a neighbouring cube being mistaken for the
  target, and the jerky SmolVLA motion.
- **Keep test scenes separate from development scenes.** Fixes found on seeds 0-49 were confirmed on
  unseen seeds 1000-1049, and training demonstrations never reuse a test seed.
- **Check what a metric does not see.** The first SmolVLA reports said "the cube did not move". A GIF
  showed the robot had moved a different cube. Reports now record which cube moved.
- **Debug learned policies from the bottom up.** Replaying perfect actions isolated the execution
  bug, and training on a single demonstration proved the pipeline could work before spending more
  GPU time.
- **Pretrained does not mean plug-and-play.** A pretrained detector with depth and classical control
  reached 100% with no training. A pretrained robot model still needed data, training time and
  careful deployment, and with 100 demonstrations it learned the motion but not the instruction.

## Limitations

- Simulation only: no physical robot has been tested.
- Simple objects (coloured cubes) on a table, seen by a fixed, calibrated camera.
- The vision pipeline uses one camera view, so hidden objects cannot be found, and it assumes the
  highest surface in a detection box belongs to the object (see the failure analysis).
- The scripted and vision motions are open-loop: they do not re-check the scene after grasping.
- SmolVLA was fine-tuned on 100 scripted demonstrations only; it does not yet follow the instruction.

## Third-party assets

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0), downloaded by `scripts/download_assets.py`, not stored in this repo.
- [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) open-vocabulary detector
  (Apache-2.0), downloaded from Hugging Face on first use.
- [SmolVLA](https://huggingface.co/lerobot/smolvla_base) and [LeRobot](https://github.com/huggingface/lerobot)
  (Apache-2.0), used for fine-tuning on Kaggle.

See `PROJECT_CONTEXT.md` for the original project plan.
