"""Watch the Panda pick up the red cube using a scripted (hand-written) controller.

Usage:
    python scripts/demo_pick.py
"""

import time

import mujoco.viewer
import numpy as np

from nexora.control.panda import PandaController
from nexora.sim.scenes import load_panda_table

FRAME_EVERY = 8  # physics steps per viewer frame (8 x 2 ms = 16 ms, about 60 fps)


def main() -> None:
    model, data = load_panda_table()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        counter = {"n": 0}

        def on_step() -> None:
            counter["n"] += 1
            if counter["n"] % FRAME_EVERY == 0:
                viewer.sync()
                time.sleep(FRAME_EVERY * model.opt.timestep)  # play in real time

        ctrl = PandaController(model, data, on_step=on_step)
        ctrl.step(500)  # let the cube settle
        cube = data.body("red_cube").xpos.copy()

        print("Moving above the cube...")
        ctrl.move_to(cube + np.array([0.0, 0.0, 0.10]))
        print("Lowering...")
        ctrl.move_to(cube)
        print("Closing gripper...")
        ctrl.set_gripper(closed=True, duration_s=1.0)
        print("Lifting...")
        ctrl.move_to(cube + np.array([0.0, 0.0, 0.15]))

        lifted = data.body("red_cube").xpos[2] - cube[2]
        print(f"Cube lifted by {lifted * 100:.1f} cm. Close the window to exit.")
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)


if __name__ == "__main__":
    main()
