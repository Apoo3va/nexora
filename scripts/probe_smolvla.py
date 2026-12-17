"""Does the fine-tuned SmolVLA use the instruction? Two measurements on hard scenes.

A. Open loop (language sensitivity). For each scene, the model sees the first camera images and
   robot state once, with each of the three instructions ("put the red / blue / yellow cube on the
   green square"). Each instruction gets the *same* random noise, so any difference in the
   predicted actions comes from the words alone. From each predicted 5-second action chunk we
   find where the gripper goes lowest (where it reaches down to grasp); if that is within 4 cm of
   a cube, that is the cube it is heading for. If the model ignores the words, it heads for the
   same place whatever the instruction.

B. Closed loop (manipulation). The same episodes as scripts/evaluate.py (same seeds, same noise),
   recording which cube, if any, ends up on the target. A model that delivers *some* cube but
   rarely the named one can manipulate but cannot ground the instruction.

Writes runs/smolvla_probe.json.

Usage (needs LeRobot and a GPU for the full run):
    python scripts/probe_smolvla.py --checkpoint PATH
    python scripts/probe_smolvla.py --checkpoint PATH --scenes 2 --noise-draws 1 --episodes 1
"""

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from nexora import __version__
from nexora.control.panda import ARM_JOINTS, GRIPPER_SITE
from nexora.core.log import setup_logging
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import (
    CUBE_COLOURS,
    CUBE_HALF_SIZE,
    SUCCESS_XY_TOLERANCE,
    SUCCESS_Z_TOLERANCE,
    TABLE_TOP_Z,
    PickPlaceTask,
)

REACH_DOWN_M = 0.10  # a chunk "reaches down" if the gripper gets this close to the table top
NEAR_CUBE_M = 0.04  # ...and heads for a cube if that point is this close to it (x-y)
log = logging.getLogger("probe_smolvla")


def instruction(colour: str) -> str:
    return f"put the {colour} cube on the green square"


class Kinematics:
    """Where the gripper would be for given arm joint targets."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.adr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]

    def gripper(self, joints: np.ndarray) -> np.ndarray:
        self.data.qpos[self.adr] = joints[:7]
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site(GRIPPER_SITE).xpos.copy()


def heading(chunk: np.ndarray, kin: Kinematics, cubes: dict) -> dict:
    """Which cube a predicted action chunk reaches down to, if any (None: it does not reach
    down, or reaches down away from every cube)."""
    points = np.array([kin.gripper(a) for a in chunk])
    low = int(np.argmin(points[:, 2]))
    point = points[low]
    nearest = min(cubes, key=lambda c: np.linalg.norm(cubes[c][:2] - point[:2]))
    distance = float(np.linalg.norm(cubes[nearest][:2] - point[:2]))
    reaches_cube = point[2] < TABLE_TOP_Z + REACH_DOWN_M and distance <= NEAR_CUBE_M
    return {
        "cube": nearest if reaches_cube else None,
        "point": [round(float(v), 4) for v in point],
        "nearest_cube": nearest,
        "distance_to_nearest_m": round(distance, 4),
    }


def open_loop(vla, task, kin, scenes: range, noise_draws: int) -> dict:
    torch = vla._torch
    cfg = vla.policy.config
    rows = []
    for seed in scenes:
        task.reset(seed)
        cubes = task.cube_positions()
        colours = [c for c in CUBE_COLOURS if c in cubes]
        for draw in range(noise_draws):
            generator = torch.Generator().manual_seed(seed * 1000 + draw)
            noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=generator)
            noise = noise.to(vla.device)
            row = {"seed": seed, "draw": draw, "by_instruction": {}}
            for colour in colours:
                vla.policy.reset()
                batch = vla.preprocess(vla._observation(instruction(colour)))
                with torch.inference_mode():
                    chunk = vla.policy.predict_action_chunk(batch, noise=noise)
                chunk = vla.postprocess(chunk).squeeze(0).cpu().numpy()
                row["by_instruction"][colour] = heading(chunk, kin, cubes)
            rows.append(row)
        log.info("open loop: scene %d done", seed)

    followed = total = 0
    distinct = Counter()
    for row in rows:
        heads = {c: h["cube"] for c, h in row["by_instruction"].items()}
        followed += sum(c == h for c, h in heads.items())
        total += len(heads)
        distinct[len(set(heads.values()))] += 1
    # Spread caused by the words (same noise) vs. by the noise (same words).
    word_spread = [
        np.mean(
            [
                np.linalg.norm(np.subtract(a["point"][:2], b["point"][:2]))
                for i, a in enumerate(r["by_instruction"].values())
                for b in list(r["by_instruction"].values())[i + 1 :]
            ]
        )
        for r in rows
    ]
    noise_spread = []
    for seed in scenes:
        same = [r for r in rows if r["seed"] == seed]
        for colour in same[0]["by_instruction"]:
            pts = [r["by_instruction"][colour]["point"][:2] for r in same]
            noise_spread += [
                np.linalg.norm(np.subtract(p, q)) for i, p in enumerate(pts) for q in pts[i + 1 :]
            ]
    return {
        "scenes": [scenes.start, scenes.stop - 1],
        "noise_draws": noise_draws,
        "heads_for_named_cube": followed,
        "predictions": total,
        "heads_for_named_cube_rate": round(followed / total, 3),
        "chance_rate_random_cube": round(1 / 3, 3),
        "heads_for_no_cube": sum(
            h["cube"] is None for r in rows for h in r["by_instruction"].values()
        ),
        "distinct_targets_across_3_instructions": {str(k): v for k, v in sorted(distinct.items())},
        "mean_xy_spread_between_instructions_m": round(float(np.mean(word_spread)), 4),
        "mean_xy_spread_between_noise_draws_m": (
            round(float(np.mean(noise_spread)), 4) if noise_spread else None
        ),
        "rows": rows,
    }


def on_target(task) -> list[str]:
    """Cubes resting on the green target at the end of an episode."""
    target = task.target_position()
    resting_z = TABLE_TOP_Z + CUBE_HALF_SIZE
    return [
        colour
        for colour, pos in task.cube_positions().items()
        if np.linalg.norm(pos[:2] - target[:2]) <= SUCCESS_XY_TOLERANCE
        and abs(pos[2] - resting_z) <= SUCCESS_Z_TOLERANCE
    ]


def closed_loop(vla, task, episodes: int, max_seconds: float) -> dict:
    rows = []
    for seed in range(episodes):
        setup = task.reset(seed)
        vla.run_episode(setup.instruction, max_seconds=max_seconds, seed=seed)  # as evaluate.py
        cubes = on_target(task)
        rows.append({"seed": seed, "named": setup.object_colour, "on_target": cubes})
        log.info("closed loop: scene %d, named %s, on target %s", seed, setup.object_colour, cubes)
    named = sum(r["named"] in r["on_target"] for r in rows)
    other = sum(bool(r["on_target"]) and r["named"] not in r["on_target"] for r in rows)
    return {
        "episodes": episodes,
        "max_seconds": max_seconds,
        "named_cube_on_target": named,
        "other_cube_on_target": other,
        "nothing_on_target": episodes - named - other,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="fine-tuned SmolVLA folder")
    parser.add_argument("--scenes", type=int, default=50, help="open loop: hard scenes 0..n-1")
    parser.add_argument("--noise-draws", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=50, help="closed loop; 0 to skip")
    parser.add_argument("--max-seconds", type=float, default=18.0, help="as in evaluate.py")
    args = parser.parse_args()
    setup_logging()

    from nexora.policies.smolvla import SmolVLAController

    model, data = load_panda_table()
    task = PickPlaceTask(model, data, "hard")
    vla = SmolVLAController(args.checkpoint, model, data)
    start = time.time()
    report = {
        "nexora_version": __version__,
        "checkpoint": args.checkpoint,
        "open_loop": open_loop(vla, task, Kinematics(model), range(args.scenes), args.noise_draws),
    }
    ol = report["open_loop"]
    log.info(
        "open loop: heads for the named cube %d/%d, for no cube %d; spread %.3f m by words,"
        " %s m by noise",
        ol["heads_for_named_cube"],
        ol["predictions"],
        ol["heads_for_no_cube"],
        ol["mean_xy_spread_between_instructions_m"],
        ol["mean_xy_spread_between_noise_draws_m"],
    )
    if args.episodes:
        report["closed_loop"] = closed_loop(vla, task, args.episodes, args.max_seconds)
        cl = report["closed_loop"]
        log.info(
            "closed loop: named cube on target %d, other cube %d, nothing %d (of %d)",
            cl["named_cube_on_target"],
            cl["other_cube_on_target"],
            cl["nothing_on_target"],
            cl["episodes"],
        )
    vla.close()
    report["wall_time_s"] = round(time.time() - start, 1)
    out = Path("runs")
    out.mkdir(exist_ok=True)
    (out / "smolvla_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    log.info("Report saved to %s", out / "smolvla_probe.json")


if __name__ == "__main__":
    main()
