# Changelog

## Unreleased

### Added
- Demo video (`docs/videos/nexora_demo.mp4`, `scripts/record_video.py`): the vision pipeline
  solving a hard scene, with the detector's boxes, then the fine-tuned SmolVLA moving the wrong cube.
- SmolVLA probe (`scripts/probe_smolvla.py`, `notebooks/06_probe_smolvla.ipynb`): the colour word
  shifts the predicted reach by a fixed amount instead of picking out the named cube.

## 0.2.0 - 2026-12-17

### Added
- Reinforcement learning: a Gymnasium environment for pick-and-place (`src/nexora/rl/env.py`), SAC
  training with learning curves, validation-based checkpoint choice and held-out test reports
  (`scripts/train_rl.py`), and the Kaggle CPU notebook `05_train_rl.ipynb`.
- Demonstration-guided SAC (`src/nexora/rl/demo_sac.py`): imitation warm start, demonstrations in
  half of every batch, Q-filtered imitation term. 87% on held-out scenes over 3 seeds, against 25%
  for imitation alone and 2% for SAC from scratch.
- Reusable skills with checks (`src/nexora/skills.py`), a two-cube stacking task
  (`src/nexora/tasks/stack.py`) and an ablation of checks and retries under perception noise
  (`scripts/evaluate_stack.py`).
- Physics sweep of cube mass and friction (`scripts/sweep_physics.py`).
- Versioned result schemas with validation (`src/nexora/core/schemas.py`), shared statistics and
  logging.
- SmolVLA trained to 10,000 steps, with a learning curve at 6k, 8k and 10k steps.
- Plots and GIFs: RL learning curves (`scripts/plot_rl_curves.py`), stacking (`record_gif.py --task stack`).
- Apache-2.0 licence and `CITATION.cff`.

### Fixed
- RL reward: holding the cube over the target paid more than finishing (reward hacking), and the
  reward dropped when the cube was lowered onto the target. Replaced with potential-based shaping.
- RL inputs are now scaled to a range networks learn from.
- `04_train_smolvla_longer.ipynb`: settings were not passed to shell commands; it now runs every
  command with explicit arguments and stops at the first failure.

## 0.1.0 - 2026-12-16

First release: MuJoCo scene with a Franka Panda, seeded pick-and-place task with variations
(distractors, lighting, unseen colours), scripted baseline, vision pipeline (OWLv2 + depth + inverse
kinematics), SmolVLA fine-tuning and evaluation on Kaggle, failure analysis, and CI.
