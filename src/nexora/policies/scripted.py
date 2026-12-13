"""Scripted pick-and-place baseline using known object positions (no learning, no vision).

This is the reference that learned and pretrained-model policies are compared against.
It uses the true cube position from the simulator, which a real robot would not have.
"""

import numpy as np

from nexora.control.panda import PandaController

APPROACH_HEIGHT = 0.10  # metres above the object before descending
LIFT_HEIGHT = 0.15
PLACE_HEIGHT = 0.005  # release the cube just above the table


def scripted_pick_place(
    ctrl: PandaController, cube: np.ndarray, target: np.ndarray, yaw: float = 0.0
) -> bool:
    """Pick the cube at `cube` (turned by `yaw` radians) and place it at `target`.

    Returns False if a move was unreachable.
    """
    up = np.array([0.0, 0.0, 1.0])
    place = np.array([target[0], target[1], cube[2] + PLACE_HEIGHT])
    steps = [
        lambda: ctrl.set_gripper(closed=False),
        lambda: ctrl.move_to(cube + APPROACH_HEIGHT * up, yaw),
        lambda: ctrl.move_to(cube, yaw),
        lambda: ctrl.set_gripper(closed=True, duration_s=1.0),
        lambda: ctrl.move_to(cube + LIFT_HEIGHT * up, yaw),
        lambda: ctrl.move_to(place + LIFT_HEIGHT * up, yaw),
        lambda: ctrl.move_to(place, yaw),
        lambda: ctrl.set_gripper(closed=False, duration_s=0.7),
        lambda: ctrl.move_to(place + APPROACH_HEIGHT * up, yaw),
    ]
    for step in steps:
        if step() is False:
            return False
    return True
