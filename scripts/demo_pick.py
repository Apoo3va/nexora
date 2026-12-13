"""Watch the scripted baseline pick up the red cube and place it on the green target.

Usage:
    python scripts/demo_pick.py            # seed 0
    python scripts/demo_pick.py --seed 7   # different cube and target positions
    python scripts/demo_pick.py --seed 1 --difficulty hard   # three rotated cubes
"""

import argparse
import time

import mujoco.viewer

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import DIFFICULTIES, PickPlaceTask

FRAME_EVERY = 8  # physics steps per viewer frame (8 x 2 ms = 16 ms, about 60 fps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--difficulty", choices=DIFFICULTIES, default="easy")
    args = parser.parse_args()

    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty=args.difficulty)
    setup = task.reset(args.seed)
    print(f"Instruction: {setup.instruction}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        counter = {"n": 0}

        def on_step() -> None:
            counter["n"] += 1
            if counter["n"] % FRAME_EVERY == 0:
                viewer.sync()
                time.sleep(FRAME_EVERY * model.opt.timestep)  # play in real time

        ctrl = PandaController(model, data, on_step=on_step)
        scripted_pick_place(ctrl, task.cube_position(), task.target_position(), task.cube_yaw())

        result = "SUCCESS" if task.is_success() else "FAILED"
        print(f"{result}: placement error {task.placement_error() * 100:.1f} cm")
        print("Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
