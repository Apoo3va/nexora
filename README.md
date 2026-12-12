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

| Policy | Task | Episodes | Success rate |
|---|---|---|---|
| Scripted baseline (uses true object positions) | Pick-and-place, random cube and target | 50 | 100% |

The scripted baseline is an upper reference: it is given exact object positions by the
simulator. Vision-based and pretrained-model policies will be compared against it.

Reproduce: `python scripts/evaluate_scripted.py --episodes 50 --seed 0`
## Third-party assets

- Franka Emika Panda model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
  (Apache-2.0), downloaded by `scripts/download_assets.py`, not stored in this repo.
