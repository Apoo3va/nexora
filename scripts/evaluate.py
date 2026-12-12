"""Evaluate a pick-and-place policy over many random episodes.

Usage:
    python scripts/evaluate.py --policy scripted --episodes 50
    python scripts/evaluate.py --policy vision --episodes 50     (needs .[vision])

Writes a JSON report to runs/<policy>_seed<seed>.json
"""

import argparse
import json
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from nexora import __version__
from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, TABLE_TOP_Z, PickPlaceTask

OBJECT_QUERY = "a red cube"
TARGET_QUERY = "a green square"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["scripted", "vision"], default="scripted")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, data = load_panda_table()
    task = PickPlaceTask(model, data)

    if args.policy == "vision":
        from nexora.perception.detector import OpenVocabDetector
        from nexora.policies.vision import vision_pick_place
        from nexora.sim.camera import Camera

        camera = Camera(model, "front")
        detector = OpenVocabDetector()
        print(f"Detector {detector.model_id} on {detector.device}")

    episodes = []
    start = time.time()
    for i in range(args.episodes):
        seed = args.seed + i
        setup = task.reset(seed)
        ctrl = PandaController(model, data)
        record = {"seed": seed, "cube_xy": setup.cube_xy, "target_xy": setup.target_xy}

        if args.policy == "scripted":
            executed = scripted_pick_place(ctrl, task.cube_position(), task.target_position())
        else:
            true_cube, true_target = task.cube_position(), task.target_position()
            vr = vision_pick_place(
                ctrl,
                data,
                camera,
                detector,
                OBJECT_QUERY,
                TARGET_QUERY,
                table_z=TABLE_TOP_Z,
                grasp_depth=CUBE_HALF_SIZE,
            )
            executed = vr.executed
            record["found_object"] = vr.found_object
            record["found_target"] = vr.found_target
            if vr.object_estimate is not None:
                err = np.linalg.norm(vr.object_estimate[:2] - true_cube[:2])
                record["object_estimate_error_m"] = round(float(err), 4)
            if vr.target_estimate is not None:
                err = np.linalg.norm(vr.target_estimate[:2] - true_target[:2])
                record["target_estimate_error_m"] = round(float(err), 4)

        record["success"] = bool(executed and task.is_success())
        record["placement_error_m"] = round(task.placement_error(), 4)
        episodes.append(record)
        print(
            f"episode {i + 1:3d}/{args.episodes}  seed={seed:4d}  success={record['success']}"
            f"  placement error {record['placement_error_m'] * 1000:.1f} mm"
        )

    n_success = sum(e["success"] for e in episodes)
    rate = n_success / args.episodes
    # 95% confidence interval for the success rate (Wilson score interval).
    z, n = 1.96, args.episodes
    centre = (rate + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    report = {
        "experiment": f"{args.policy}_seed{args.seed}",
        "policy": args.policy,
        "object_query": OBJECT_QUERY if args.policy == "vision" else None,
        "target_query": TARGET_QUERY if args.policy == "vision" else None,
        "nexora_version": __version__,
        "mujoco_version": mujoco.__version__,
        "python": platform.python_version(),
        "episodes": n,
        "successes": n_success,
        "success_rate": round(rate, 3),
        "success_rate_95ci": [round(centre - half, 3), round(centre + half, 3)],
        "mean_placement_error_m": round(
            float(np.mean([e["placement_error_m"] for e in episodes])), 4
        ),
        "wall_time_s": round(time.time() - start, 1),
        "results": episodes,
    }
    out = Path("runs") / f"{report['experiment']}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    lo, hi = report["success_rate_95ci"]
    print(f"\nPolicy: {args.policy}")
    print(f"Success rate: {n_success}/{n} = {rate:.0%}  (95% CI {lo:.0%}-{hi:.0%})")
    print(f"Mean placement error: {report['mean_placement_error_m'] * 1000:.1f} mm")
    print(f"Report saved to {out}")


if __name__ == "__main__":
    main()
