"""Record scripted demonstrations for fine-tuning an end-to-end policy (SmolVLA).

Usage:
    python scripts/record_demos.py --episodes 100

Uses seeds starting at 2000, so training data never overlaps the evaluation seeds
(0-49 and 1000-1049). Only successful episodes are kept.
Writes runs/demos/episode_XXXX.npz + .json
"""

import argparse
import time
from pathlib import Path

from nexora.control.panda import PandaController
from nexora.data.recorder import EpisodeRecorder
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import DIFFICULTIES, PickPlaceTask

FIRST_TRAINING_SEED = 2000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="hard")
    parser.add_argument("--out", default="runs/demos")
    args = parser.parse_args()

    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty=args.difficulty)
    out = Path(args.out)
    saved, seed, start = 0, FIRST_TRAINING_SEED, time.time()

    while saved < args.episodes:
        setup = task.reset(seed)
        recorder = EpisodeRecorder(model, data)
        ctrl = PandaController(model, data, on_step=recorder.on_step)
        ok = scripted_pick_place(
            ctrl, task.cube_position(), task.target_position(), task.cube_yaw()
        )
        if ok and task.is_success():
            n = recorder.save(
                out / f"episode_{saved:04d}",
                {"seed": seed, "instruction": setup.instruction, "difficulty": args.difficulty},
            )
            saved += 1
            print(f"saved {saved:3d}/{args.episodes}  seed={seed}  frames={n}  {setup.instruction}")
        else:
            print(f"skipped seed={seed} (scripted policy failed)")
        recorder.close()
        seed += 1

    size_mb = sum(f.stat().st_size for f in out.glob("*.npz")) / 1e6
    print(f"\nDone: {saved} episodes, {size_mb:.0f} MB in {out}, {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
