"""Evaluate a pick-and-place policy over many random episodes.

Usage:
    python scripts/evaluate.py --policy scripted --difficulty easy
    python scripts/evaluate.py --policy vision --difficulty hard       (needs .[vision])
    python scripts/evaluate.py --policy vision --difficulty hard --no-rotation
    python scripts/evaluate.py --policy smolvla --checkpoint PATH --difficulty hard  (needs LeRobot)

Writes a JSON report (schema: nexora.core.schemas.EvaluationReport) to
runs/<policy>_<difficulty>[_norot]_seed<seed>.json
"""

import argparse
import logging
import platform
import time
from pathlib import Path

import mujoco
import numpy as np

from nexora import __version__
from nexora.control.panda import PandaController
from nexora.core.log import setup_logging
from nexora.core.schemas import SCHEMA_VERSION, EpisodeResult, EvaluationConfig, EvaluationReport
from nexora.core.stats import wilson_interval
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, DIFFICULTIES, TABLE_TOP_Z, PickPlaceTask

TARGET_QUERY = "a green square"
MOVED_THRESHOLD_M = 0.02  # a cube counts as moved if it ends up more than 2 cm from its start
log = logging.getLogger("evaluate")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["scripted", "vision", "smolvla"], default="scripted")
    parser.add_argument("--checkpoint", help="fine-tuned SmolVLA folder (for --policy smolvla)")
    parser.add_argument("--max-seconds", type=float, default=18.0, help="time limit (smolvla)")
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="easy")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-rotation", action="store_true", help="ablation: never turn the gripper"
    )
    args = parser.parse_args()
    setup_logging()
    config = EvaluationConfig(
        policy=args.policy,
        difficulty=args.difficulty,
        episodes=args.episodes,
        seed=args.seed,
        use_rotation=not args.no_rotation,
        checkpoint=args.checkpoint,
        max_seconds=args.max_seconds if args.policy == "smolvla" else None,
    )
    use_rotation = config.use_rotation
    log.info("Starting %s: %s", config.experiment, config)

    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty=args.difficulty)

    if args.policy == "vision":
        from nexora.perception.detector import OpenVocabDetector
        from nexora.policies.vision import vision_pick_place
        from nexora.sim.camera import Camera

        camera = Camera(model, "front")
        detector = OpenVocabDetector()
        log.info("Detector %s on %s", detector.model_id, detector.device)
    elif args.policy == "smolvla":
        from nexora.policies.smolvla import SmolVLAController

        if not args.checkpoint:
            parser.error("--policy smolvla needs --checkpoint")
        vla = SmolVLAController(args.checkpoint, model, data)
        log.info("SmolVLA from %s on %s", args.checkpoint, vla.device)

    episodes = []
    start = time.time()
    for i in range(args.episodes):
        seed = args.seed + i
        setup = task.reset(seed)
        ctrl = PandaController(model, data)
        object_query = f"a {setup.object_colour} cube"
        record = {
            "seed": seed,
            "instruction": setup.instruction,
            "cube_xy": setup.cube_xy,
            "cube_yaw_deg": round(float(np.degrees(setup.cube_yaw)), 1),
            "target_xy": setup.target_xy,
        }
        cubes_at_start = task.cube_positions()

        if args.policy == "scripted":
            yaw = task.cube_yaw() if use_rotation else 0.0
            executed = scripted_pick_place(ctrl, task.cube_position(), task.target_position(), yaw)
        elif args.policy == "smolvla":
            vla.run_episode(setup.instruction, max_seconds=args.max_seconds, seed=seed)
            executed = True
        else:
            true_cube, true_target = task.cube_position(), task.target_position()
            vr = vision_pick_place(
                ctrl,
                data,
                camera,
                detector,
                object_query,
                TARGET_QUERY,
                table_z=TABLE_TOP_Z,
                grasp_depth=CUBE_HALF_SIZE,
                use_rotation=use_rotation,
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
        moved = [
            colour
            for colour, start_pos in cubes_at_start.items()
            if np.linalg.norm(data.body(f"{colour}_cube").xpos - start_pos) > MOVED_THRESHOLD_M
        ]
        record["cubes_moved"] = moved
        episode = EpisodeResult.from_dict(record)
        episodes.append(episode)
        log.info(
            "episode %3d/%d  seed=%4d  success=%s  placement error %.1f mm  moved %s",
            i + 1,
            args.episodes,
            seed,
            episode.success,
            episode.placement_error_m * 1000,
            moved or "nothing",
        )

    n = args.episodes
    n_success = sum(e.success for e in episodes)
    report = EvaluationReport(
        experiment=config.experiment,
        policy=args.policy,
        checkpoint=args.checkpoint,
        difficulty=args.difficulty,
        use_rotation=use_rotation,
        nexora_version=__version__,
        mujoco_version=mujoco.__version__,
        python=platform.python_version(),
        episodes=n,
        successes=n_success,
        success_rate=round(n_success / n, 3),
        success_rate_95ci=list(wilson_interval(n_success, n)),
        mean_placement_error_m=round(float(np.mean([e.placement_error_m for e in episodes])), 4),
        episodes_no_cube_moved=sum(not e.cubes_moved for e in episodes),
        episodes_wrong_cube_moved=sum(
            any(c not in e.instruction.split() for c in e.cubes_moved) for e in episodes
        ),
        wall_time_s=round(time.time() - start, 1),
        results=episodes,
        schema_version=SCHEMA_VERSION,
    )
    out = Path("runs") / f"{report.experiment}.json"
    out.parent.mkdir(exist_ok=True)
    report.save(out)  # validates the report before writing it
    lo, hi = report.success_rate_95ci
    print(f"\nPolicy: {args.policy}, difficulty: {args.difficulty}, rotation: {use_rotation}")
    print(f"Success rate: {n_success}/{n} = {report.success_rate:.0%}  (95% CI {lo:.0%}-{hi:.0%})")
    print(f"Mean placement error: {report.mean_placement_error_m * 1000:.1f} mm")
    print(
        f"No cube moved: {report.episodes_no_cube_moved}/{n}, "
        f"wrong cube moved: {report.episodes_wrong_cube_moved}/{n}"
    )
    print(f"Report saved to {out}")


if __name__ == "__main__":
    main()
