"""Train a reinforcement-learning policy (SAC) for pick-and-place, from scratch or with demos.

Phase 5 (RL baseline):       python scripts/train_rl.py --steps 300000
Phase 6 (demos + RL):        python scripts/train_rl.py --steps 300000 --demos 50

With --demos N, N successful demonstrations from a hand-written controller (scene seeds from
2000, never used for testing) are put into SAC's replay memory before training starts, so the
agent learns from good examples as well as from its own attempts.

Every --eval-every steps the policy is tested on scenes 0-19 (learning curve). At the end it is
tested on scenes 0-49 and a report in the standard schema is written. Outputs go to
runs/rl_<name>/: model.zip, curve.json and rl_<name>_<difficulty>_seed0.json.

Needs: pip install -e ".[rl]"   (Gymnasium and Stable-Baselines3, CPU is enough)
"""

import argparse
import json
import logging
import platform
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from nexora import __version__
from nexora.core.log import setup_logging
from nexora.core.schemas import SCHEMA_VERSION, EpisodeResult, EvaluationReport
from nexora.core.stats import wilson_interval
from nexora.rl.env import PickPlaceEnv, scripted_env_policy

DEMO_SEED_START = 2000  # same range as the SmolVLA demonstrations; tests use 0-49 and 1000+
MOVED_THRESHOLD_M = 0.02
log = logging.getLogger("train_rl")


def run_episode(env: PickPlaceEnv, scene_seed: int, act) -> tuple[dict, list]:
    """Run one episode with `act(obs) -> action`. Returns (result, transitions)."""
    obs, _ = env.reset(options={"scene_seed": scene_seed})
    start = env.task.cube_positions()
    transitions = []
    while True:
        action = act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        transitions.append((obs, next_obs, action, reward, terminated))
        obs = next_obs
        if terminated or truncated:
            break
    moved = [
        c
        for c, p in start.items()
        if np.linalg.norm(env.data.body(f"{c}_cube").xpos - p) > MOVED_THRESHOLD_M
    ]
    setup = env.setup
    result = {
        "seed": scene_seed,
        "instruction": setup.instruction,
        "cube_xy": list(setup.cube_xy),
        "cube_yaw_deg": round(float(np.degrees(setup.cube_yaw)), 1),
        "target_xy": list(setup.target_xy),
        "success": bool(info["is_success"]),
        "placement_error_m": round(float(info["placement_error_m"]), 4),
        "cubes_moved": moved,
    }
    return result, transitions


def evaluate(model: SAC, env: PickPlaceEnv, seeds: range) -> list[dict]:
    def act(obs):
        return model.predict(obs, deterministic=True)[0]

    return [run_episode(env, s, act)[0] for s in seeds]


def add_demos(model: SAC, env: PickPlaceEnv, n_demos: int) -> int:
    """Put n_demos successful hand-written demonstrations into the replay memory."""
    added, seed = 0, DEMO_SEED_START
    while added < n_demos:
        phase: dict = {}
        result, transitions = run_episode(env, seed, lambda o, p=phase: scripted_env_policy(o, p))
        seed += 1
        if not result["success"]:
            continue
        for obs, next_obs, action, reward, terminated in transitions:
            model.replay_buffer.add(
                obs[None],
                next_obs[None],
                np.asarray(action, dtype=np.float32)[None],
                np.array([reward]),
                np.array([terminated]),
                [{}],
            )
        added += 1
    return added


class CurveCallback(BaseCallback):
    """Tests the policy on fixed scenes every `every` steps and records the success rate."""

    def __init__(self, env: PickPlaceEnv, every: int, seeds: range, curve: list):
        super().__init__()
        self.env, self.every, self.seeds, self.curve = env, every, seeds, curve
        self.started = time.time()

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            results = evaluate(self.model, self.env, self.seeds)
            successes = sum(r["success"] for r in results)
            point = {
                "steps": self.num_timesteps,
                "successes": successes,
                "episodes": len(results),
                "mean_placement_error_m": round(
                    float(np.mean([r["placement_error_m"] for r in results])), 4
                ),
                "wall_time_s": round(time.time() - self.started, 1),
            }
            self.curve.append(point)
            log.info(
                "step %d: %d/%d success on test scenes",
                *[point[k] for k in ("steps", "successes", "episodes")],
            )
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--demos", type=int, default=0, help="demonstrations to start from")
    parser.add_argument("--difficulty", choices=["easy", "hard"], default="easy")
    parser.add_argument("--seed", type=int, default=0, help="training random seed")
    parser.add_argument("--eval-every", type=int, default=25_000)
    parser.add_argument("--name", help="output name (default: sac or sac_demos<N>)")
    args = parser.parse_args()
    setup_logging()
    torch.set_num_threads(1)

    name = args.name or ("sac" if args.demos == 0 else f"sac_demos{args.demos}")
    out = Path("runs") / f"rl_{name}"
    out.mkdir(parents=True, exist_ok=True)

    # Training scenes come from seeds 100_000+, so they never repeat a test scene (0-49, 1000+).
    env = PickPlaceEnv(args.difficulty, seed_offset=100_000)
    env.reset(seed=args.seed)
    test_env = PickPlaceEnv(args.difficulty)
    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        gamma=0.99,
        learning_starts=1_000,
        policy_kwargs={"net_arch": [256, 256]},
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    if args.demos:
        added = add_demos(model, env, args.demos)
        log.info("Added %d demonstrations (%d transitions)", added, model.replay_buffer.size())

    curve: list = []
    start = time.time()
    callback = CurveCallback(test_env, args.eval_every, range(20), curve)
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(out / "model.zip")
    train_time = time.time() - start

    results = evaluate(model, test_env, range(50))
    n, successes = len(results), sum(r["success"] for r in results)
    report = EvaluationReport(
        experiment=f"rl_{name}_{args.difficulty}_seed0",
        policy=f"rl_{name}",
        checkpoint=str(out / "model.zip"),
        difficulty=args.difficulty,
        use_rotation=True,
        nexora_version=__version__,
        mujoco_version=mujoco.__version__,
        python=platform.python_version(),
        episodes=n,
        successes=successes,
        success_rate=round(successes / n, 3),
        success_rate_95ci=list(wilson_interval(successes, n)),
        mean_placement_error_m=round(float(np.mean([r["placement_error_m"] for r in results])), 4),
        episodes_no_cube_moved=sum(not r["cubes_moved"] for r in results),
        episodes_wrong_cube_moved=sum(
            any(c not in r["instruction"].split() for c in r["cubes_moved"]) for r in results
        ),
        wall_time_s=round(train_time, 1),
        results=[EpisodeResult.from_dict(r) for r in results],
        schema_version=SCHEMA_VERSION,
    )
    report.save(out / f"{report.experiment}.json")
    (out / "curve.json").write_text(
        json.dumps(
            {
                "name": name,
                "demos": args.demos,
                "steps": args.steps,
                "difficulty": args.difficulty,
                "seed": args.seed,
                "curve": curve,
            },
            indent=2,
        )
        + "\n"
    )
    log.info(
        "Final: %d/%d success on scenes 0-49 (%.0f min training)", successes, n, train_time / 60
    )


if __name__ == "__main__":
    main()
