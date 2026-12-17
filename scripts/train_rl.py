"""Train a reinforcement-learning policy (SAC) for pick-and-place, from scratch or with demos.

Phase 5 (RL from scratch):        python scripts/train_rl.py --steps 200000
Phase 6 (demos + RL, DemoSAC):    python scripts/train_rl.py --steps 200000 --method demo_sac

Demonstrations come from a hand-written controller on scene seeds from 2000 (never tested on).
- `--method sac --demos N` only copies N demonstrations into SAC's replay memory (an earlier
  attempt, kept for comparison).
- `--method demo_sac` (see nexora/rl/demo_sac.py) first imitates the demonstrations, then keeps
  them in half of every training batch and keeps pulling the policy towards them. The imitation
  policy on its own is also tested and reported (`bc_<name>`), for comparison.

Scenes: training 100000+, learning curve (and choice of the best checkpoint) on validation
scenes 500-519, final test on the held-out scenes 1000-1049. The settings of demo_sac were
chosen in short trials watched on scenes 0-19, so the final test uses scenes no trial saw.
If no checkpoint beats the starting policy on validation, the starting policy is reported.
Outputs go to runs/rl_<name>/: model.zip (last), best_model.zip, curve.json and reports in the
standard schema (rl_<name>_<difficulty>_seed1000.json; for demo_sac also bc_model.zip and
bc_<name>_<difficulty>_seed1000.json for the imitation policy before RL).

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
from nexora.rl.demo_sac import DemoSAC
from nexora.rl.env import GAMMA, PickPlaceEnv, scripted_env_policy
from nexora.rl.networks import ScaledObservation

DEMO_SEED_START = 2000  # same range as the SmolVLA demonstrations; tests use 0-49 and 1000+
VALIDATION_START = 500  # learning curve and checkpoint choice use scenes 500, 501, ...
TEST_START = 1000  # final test on the held-out scenes 1000, 1001, ...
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


def collect_demos(env: PickPlaceEnv, n_demos: int) -> list:
    """Transitions of n_demos successful hand-written demonstrations (scene seeds from 2000)."""
    demos, added, seed = [], 0, DEMO_SEED_START
    while added < n_demos:
        phase: dict = {}
        result, transitions = run_episode(env, seed, lambda o, p=phase: scripted_env_policy(o, p))
        seed += 1
        if result["success"]:
            demos += transitions
            added += 1
    return demos


def add_to_replay(model: SAC, transitions: list) -> None:
    for obs, next_obs, action, reward, terminated in transitions:
        model.replay_buffer.add(
            obs[None],
            next_obs[None],
            np.asarray(action, dtype=np.float32)[None],
            np.array([reward]),
            np.array([terminated]),
            [{}],
        )


class CurveCallback(BaseCallback):
    """Tests the policy on the validation scenes every `every` steps, records the success rate
    and saves the best policy so far to `best_path`."""

    def __init__(self, env: PickPlaceEnv, every: int, seeds: range, curve: list, best_path: Path):
        super().__init__()
        self.env, self.every, self.seeds, self.curve = env, every, seeds, curve
        self.best_path = best_path
        self.started = time.time()
        self.best = -1

    def record(self, model: SAC, steps: int) -> None:
        results = evaluate(model, self.env, self.seeds)
        successes = sum(r["success"] for r in results)
        point = {
            "steps": steps,
            "successes": successes,
            "episodes": len(results),
            "mean_placement_error_m": round(
                float(np.mean([r["placement_error_m"] for r in results])), 4
            ),
            "wall_time_s": round(time.time() - self.started, 1),
        }
        self.curve.append(point)
        if successes > self.best:
            self.best = successes
            model.save(self.best_path)
        log.info("step %d: %d/%d success on validation scenes", steps, successes, len(results))

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every == 0:
            self.record(self.model, self.num_timesteps)
        return True


def make_report(name: str, difficulty: str, checkpoint: Path, results: list, seconds: float):
    n, successes = len(results), sum(r["success"] for r in results)
    return EvaluationReport(
        experiment=f"{name}_{difficulty}_seed{TEST_START}",
        policy=name,
        checkpoint=str(checkpoint),
        difficulty=difficulty,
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
        wall_time_s=round(seconds, 1),
        results=[EpisodeResult.from_dict(r) for r in results],
        schema_version=SCHEMA_VERSION,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--method", choices=["sac", "demo_sac"], default="sac")
    parser.add_argument(
        "--demos", type=int, help="demonstrations (default: 0 for sac, 50 for demo_sac)"
    )
    parser.add_argument("--difficulty", choices=["easy", "hard"], default="easy")
    parser.add_argument("--seed", type=int, default=0, help="training random seed")
    parser.add_argument("--eval-every", type=int, default=20_000)
    parser.add_argument("--name", help="output name (default: method and demos)")
    parser.add_argument("--test-scenes", type=int, default=50, help="from scene 1000")
    parser.add_argument("--validation-scenes", type=int, default=20, help="from scene 500")
    args = parser.parse_args()
    setup_logging()
    torch.set_num_threads(1)
    if args.demos is None:
        args.demos = 50 if args.method == "demo_sac" else 0
    if args.method == "demo_sac" and args.demos < 1:
        parser.error("demo_sac needs --demos of at least 1")

    name = args.name or (args.method if args.demos == 0 else f"{args.method}_demos{args.demos}")
    out = Path("runs") / f"rl_{name}"
    out.mkdir(parents=True, exist_ok=True)

    # Training scenes come from seeds 100_000+, so they never repeat a test scene (0-49, 1000+).
    env = PickPlaceEnv(args.difficulty, seed_offset=100_000)
    env.reset(seed=args.seed)
    test_env = PickPlaceEnv(args.difficulty)
    common = dict(
        learning_rate=3e-4,
        buffer_size=1_000_000,
        batch_size=256,
        gamma=GAMMA,  # must match the reward shaping in the environment
        learning_starts=1_000,
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    policy_kwargs = {"net_arch": [256, 256], "features_extractor_class": ScaledObservation}
    start = time.time()
    demos = collect_demos(env, args.demos) if args.demos else []
    if args.demos:
        log.info("Collected %d demonstrations (%d transitions)", args.demos, len(demos))
    if args.method == "demo_sac":
        # Settings chosen in short trial runs (see docs/design.md).
        model = DemoSAC(
            "MlpPolicy",
            env,
            policy_kwargs={**policy_kwargs, "n_critics": 5},
            ent_coef=0.01,
            actor_lr=1e-5,
            critic_warmup=10_000,
            bc_weight=1.0,
            q_filter=True,
            **common,
        )
        model.set_demos(demos)
        log.info("Imitation warm start: loss %.4f", model.pretrain(epochs=200))
    else:
        model = SAC("MlpPolicy", env, policy_kwargs=policy_kwargs, **common)
        add_to_replay(model, demos)

    test_seeds = range(TEST_START, TEST_START + args.test_scenes)
    validation_seeds = range(VALIDATION_START, VALIDATION_START + args.validation_scenes)
    curve: list = []
    callback = CurveCallback(
        test_env, args.eval_every, validation_seeds, curve, out / "best_model.zip"
    )
    callback.record(model, 0)  # before RL: the imitation policy for demo_sac, random for sac
    if args.method == "demo_sac":
        model.save(out / "bc_model.zip")
        bc_results = evaluate(model, test_env, test_seeds)
        bc_report = make_report(f"bc_{name}", args.difficulty, out / "bc_model.zip", bc_results, 0)
        bc_report.save(out / f"{bc_report.experiment}.json")
        log.info(
            "Imitation only: %d/%d success on test scenes", bc_report.successes, len(bc_results)
        )
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(out / "model.zip")
    train_time = time.time() - start

    last = evaluate(model, test_env, test_seeds)
    best_model = type(model).load(out / "best_model.zip", env=env, device="cpu")
    results = evaluate(best_model, test_env, test_seeds)
    report = make_report(f"rl_{name}", args.difficulty, out / "best_model.zip", results, train_time)
    report.save(out / f"{report.experiment}.json")
    best = max(curve, key=lambda p: p["successes"])  # first best, as saved by the callback
    (out / "curve.json").write_text(
        json.dumps(
            {
                "name": name,
                "method": args.method,
                "demos": args.demos,
                "steps": args.steps,
                "difficulty": args.difficulty,
                "seed": args.seed,
                "validation_seeds": [validation_seeds.start, validation_seeds.stop - 1],
                "best_checkpoint_steps": best["steps"],
                "last_model_test_successes": sum(r["success"] for r in last),
                "curve": curve,
            },
            indent=2,
        )
        + "\n"
    )
    log.info(
        "Final: %d/%d success on test scenes with the best checkpoint (step %d; last model %d/%d)"
        " after %.0f min",
        report.successes,
        len(results),
        best["steps"],
        sum(r["success"] for r in last),
        len(last),
        train_time / 60,
    )


if __name__ == "__main__":
    main()
