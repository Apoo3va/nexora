# NEXORA

[![CI](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml/badge.svg)](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/images/pick_place_hard.gif" alt="Franka Panda picking the blue cube from three rotated cubes and placing it on the green target" width="480">
</p>

**Language-guided robot pick-and-place using pretrained AI models, in simulation.**

Give the robot an instruction like *"put the blue cube on the green square"*. A pretrained
open-vocabulary detector finds the objects in the camera image, the depth image turns them into
3D positions and rotations, and a motion controller picks and places the cube. No model is trained.

NEXORA compares two ways of controlling a robot with pretrained models:

1. **Modular pipeline** (working): pretrained vision model + depth + classical motion planning.
2. **End-to-end model** (next): a pretrained vision-language-action model (SmolVLA) that outputs
   robot actions directly.

> **Status:** Simulation only (MuJoCo). A Franka Panda arm is used as a development stand-in for
> a future humanoid. The modular pipeline is complete and evaluated; the end-to-end comparison is
> in progress.

## Results

50 episodes per row. **Easy**: one red cube. **Hard**: red, blue and yellow cubes, all randomly
rotated, and the instruction names one at random.

| Policy | Scene | Seeds | Success rate (95% CI) | Mean placement error |
|---|---|---|---|---|
| Scripted (given exact positions) | Easy | 0-49 | 100% (93-100%) | 5.5 mm |
| Scripted (given exact positions) | Hard | 0-49 | 100% (93-100%) | 5.5 mm |
| **Vision (pretrained OWLv2 + depth)** | Easy | 0-49 | 100% (93-100%) | 3.0 mm |
| **Vision (pretrained OWLv2 + depth)** | Hard | 0-49 | 100% (93-100%) | 2.7 mm |
| **Vision (pretrained OWLv2 + depth)** | Hard | 1000-1049 (held out) | 100% (93-100%) | 2.9 mm |

The scripted policy is an upper reference: the simulator hands it the exact object positions.
The vision policy only sees camera images and the text instruction, and still matches it.

**Ablation: does turning the gripper matter?** Without matching the cube's rotation, success on
the hard scenes drops to **88%** (scripted) and **86%** (vision). Estimating rotation from the
depth image recovers the full 100%.

**What went wrong on the way (and was fixed):**
- OWLv2's default post-processing gives each box only its single best label. The slightly
  bluish green target was labelled "a blue cube", so the target was lost. Fix: score every
  query independently.
- A cube next to the target sometimes fell inside the target's box and was mistaken for it.
  Fix: treat the target as flat and use only pixels at table height.

Both fixes were found by studying seeds 0-49, so the final system was also tested on unseen
seeds 1000-1049 to check it was not tuned to those scenes.

Reproduce: `python scripts/evaluate.py --policy vision --difficulty hard --seed 1000`

Full per-episode reports (seed, instruction, success, error, software versions) are in
[`docs/results/`](docs/results/).

## How it works

| Step | What happens | Code |
|---|---|---|
| 1. See | A fixed RGB-D camera renders colour and depth images | `src/nexora/sim/camera.py` |
| 2. Find | Pretrained OWLv2 finds "a blue cube" and "a green square" from text | `src/nexora/perception/detector.py` |
| 3. Locate | Depth turns each box into a 3D position; the cube's top face gives its rotation | `src/nexora/perception/localize.py` |
| 4. Act | Inverse kinematics moves the gripper to pick and place | `src/nexora/control/`, `src/nexora/policies/` |
| 5. Measure | Seeded random scenes, success rate with 95% confidence intervals | `scripts/evaluate.py` |

### What the robot sees

| Colour camera | Depth camera |
|---|---|
| ![Camera colour image](docs/images/camera_rgb.png) | ![Camera depth image](docs/images/camera_depth.png) |

### Finding objects from text (pretrained, no training)

![Pretrained detector finding the cube and target](docs/images/detections.png)

The detector ([OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble), Apache-2.0)
finds objects from text. Combined with depth, positions are about 3 mm from the truth.

## Quick start

Requires Python 3.11+ and Git.

```bash
git clone https://github.com/Apoo3va/nexora.git
cd nexora
python -m venv .venv
.venv\Scripts\activate             # Windows (macOS/Linux: source .venv/bin/activate)
python -m pip install -e ".[dev,vision]"
python scripts/download_assets.py  # Franka Panda model (~44 MB)
pytest                             # 38 tests (2 slow model tests skipped by default)
```

Try it:

```bash
python scripts/view_scene.py                                   # open the scene
python scripts/demo_pick.py --seed 1 --difficulty hard         # watch a pick-and-place
python scripts/detect_objects.py --seed 7                      # pretrained detector on one image
python scripts/evaluate.py --policy vision --difficulty hard   # full 50-episode evaluation
```

The first vision run downloads the OWLv2 model (~600 MB). Vision runs on CPU (about 5 s per
detection); no GPU is needed.

## Project structure

```text
src/nexora/
  sim/          MuJoCo scenes, cameras, pixel <-> 3D conversion
  tasks/        pick-and-place task: seeded scene layout and success check
  perception/   pretrained detector and 3D localization from depth
  control/      inverse kinematics and Panda controller
  policies/     scripted baseline, vision-based policy, SmolVLA controller
  data/         demonstration recorder (for training SmolVLA)
scripts/        demos, evaluation, recording, dataset conversion, images and GIFs
tests/          unit and integration tests (run in CI on every push)
docs/           images and evaluation reports
```

## Limitations

- Simulation only: no physical robot has been tested.
- Simple objects (coloured cubes) and a fixed, known camera.
- One camera view for the vision pipeline: objects hidden behind others cannot be found.
- The scripted motion is open-loop: it does not re-check the scene after grasping.

## Third-party assets

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0), downloaded by `scripts/download_assets.py`, not stored in this repo.
- [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) open-vocabulary detector
  (Apache-2.0), downloaded from Hugging Face on first use.

See `PROJECT_CONTEXT.md` for the full project plan.
