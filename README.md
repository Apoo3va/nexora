# NEXORA
[![CI](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml/badge.svg)](https://github.com/Apoo3va/nexora/actions/workflows/ci.yml)
**Language-guided robot pick-and-place using pretrained AI models, in simulation.**

<p align="center">
  <img src="docs/images/pick_place.gif" alt="Franka Panda picking up a red cube and placing it on a green target" width="480">
</p>

NEXORA compares two ways of controlling a robot with pretrained models:

1. **Modular pipeline:** pretrained vision models find objects from a text instruction,
   then classical planning moves the robot.
2. **End-to-end model:** a pretrained vision-language-action model (SmolVLA) outputs robot
   actions directly.

Both are evaluated on the same simulated pick-and-place tasks (MuJoCo).

> **Status:** Project setup. No code, results or demos exist yet.
> Simulation only. Robot arm (Franka Panda) used as a development stand-in for a future humanoid.

See `PROJECT_CONTEXT.md` for the full project plan.
## What the robot sees

| Colour camera | Depth camera |
|---|---|
| ![Camera colour image](docs/images/camera_rgb.png) | ![Camera depth image](docs/images/camera_depth.png) |

The fixed front camera gives colour and depth. Depth lets a pixel be converted to a
3D position on the table, which the vision pipeline uses to locate objects.

## Finding objects from text (pretrained, no training)

![Pretrained detector finding the cube and target](docs/images/detections.png)

A pretrained open-vocabulary detector ([OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble),
Apache-2.0) finds objects from text such as "a red cube". The depth image then turns each box
into a 3D position: about 3 mm from the true position on average over 12 random scenes.

Try it: `python scripts/detect_objects.py --seed 7` (needs `pip install -e ".[vision]"`)

## Results so far

50 episodes per row. **Easy**: one red cube. **Hard**: red, blue and yellow cubes, all randomly
rotated, and the instruction names one at random ("put the blue cube on the green square").

| Policy | Scene | Seeds | Success rate (95% CI) | Mean placement error |
|---|---|---|---|---|
| Scripted (given exact positions) | Easy | 0-49 | 100% (93-100%) | 5.5 mm |
| Scripted (given exact positions) | Hard | 0-49 | 100% (93-100%) | 5.5 mm |
| **Vision (pretrained OWLv2 + depth)** | Easy | 0-49 | 100% (93-100%) | 3.0 mm |
| **Vision (pretrained OWLv2 + depth)** | Hard | 0-49 | 100% (93-100%) | 2.7 mm |
| **Vision (pretrained OWLv2 + depth)** | Hard | 1000-1049 (held out) | 100% (93-100%) | 2.8 mm |

<p align="center">
  <img src="docs/images/pick_place_hard.gif" alt="Panda picking the blue cube from three rotated cubes" width="480">
</p>

**Ablation: does turning the gripper matter?** Without matching the cube's rotation, success on
the hard scenes drops to **88%** for both policies (scripted 88%, vision 88%). Estimating
rotation from the depth image recovers the full 100%.

**What went wrong on the way (and was fixed):**
- OWLv2's default post-processing gives each box only its single best label. The slightly
  bluish green target was labelled "a blue cube", so the target was lost. Fix: score every
  query independently.
- A cube next to the target sometimes fell inside the target's box and was mistaken for it.
  Fix: treat the target as flat and use only pixels at table height.

Both fixes were found on seeds 0-49, so the final system was also tested on unseen seeds
1000-1049 to check it was not tuned to those scenes.

Reproduce: `python scripts/evaluate.py --policy vision --difficulty hard --seed 1000`
## Third-party assets

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0), downloaded by `scripts/download_assets.py`, not stored in this repo.
