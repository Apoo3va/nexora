"""Evaluate the scripted pick-and-place baseline over many random episodes.

Usage:
    python scripts/evaluate_scripted.py --episodes 50 --seed 0

Writes a JSON report to runs/scripted_baseline_seed<seed>.json
"""

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco

from nexora import __version__
from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import PickPlaceTask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, data = load_panda_table()
    task = PickPlaceTask(model, data)
    episodes = []
    start = time.time()

    for i in range(args.episodes):
        seed = args.seed + i
        setup = task.reset(seed)
        ctrl = PandaController(model, data)
        reachable = scripted_pick_place(ctrl, task.cube_position(), task.target_position())
        success = reachable and task.is_success()
        episodes.append(
            {
                "seed": seed,
                "cube_xy": setup.cube_xy,
                "target_xy": setup.target_xy,
                "success": success,
                "placement_error_m": round(task.placement_error(), 4),
                "sim_time_s": round(data.time, 2),
            }
        )
        print(f"episode {i + 1:3d}/{args.episodes}  seed={seed:4d}  success={success}")

    n_success = sum(e["success"] for e in episodes)
    report = {
        "experiment": f"scripted_baseline_seed{args.seed}",
        "policy": "scripted (uses true object positions from simulator)",
        "nexora_version": __version__,
        "mujoco_version": mujoco.__version__,
        "python": platform.python_version(),
        "episodes": args.episodes,
        "successes": n_success,
        "success_rate": round(n_success / args.episodes, 3),
        "wall_time_s": round(time.time() - start, 1),
        "results": episodes,
    }
    out = Path("runs") / f"{report['experiment']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nSuccess rate: {n_success}/{args.episodes} = {report['success_rate']:.0%}")
    print(f"Report saved to {out}")


if __name__ == "__main__":
    main()
