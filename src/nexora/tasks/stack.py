"""Two-step stacking task: put one cube on the green square, then stack a second cube on it.

Uses the `hard` pick-and-place layout (three rotated cubes) for the same seed. The base cube is
the one the pick-and-place task would ask for; the top cube is one of the other two, chosen
from a separate seeded draw so the layout itself is unchanged.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from nexora.tasks.pick_place import (
    CUBE_COLOURS,
    CUBE_HALF_SIZE,
    SUCCESS_XY_TOLERANCE,
    SUCCESS_Z_TOLERANCE,
    TABLE_TOP_Z,
    PickPlaceTask,
)

STACK_XY_TOLERANCE = 0.02  # top cube centre within 2 cm of the base cube centre


@dataclass(frozen=True)
class StackSetup:
    seed: int
    base_colour: str
    top_colour: str
    target_xy: tuple[float, float]

    @property
    def instruction(self) -> str:
        return (
            f"put the {self.base_colour} cube on the green square, "
            f"then stack the {self.top_colour} cube on top of it"
        )


class StackTask:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData):
        self.model = model
        self.data = data
        self.layout = PickPlaceTask(model, data, difficulty="hard")
        self.base_colour = "red"
        self.top_colour = "blue"

    def reset(self, seed: int) -> StackSetup:
        setup = self.layout.reset(seed)
        self.base_colour = setup.object_colour
        others = [c for c in CUBE_COLOURS if c != self.base_colour]
        rng = np.random.default_rng([seed, 1])  # separate stream: layout stays as in `hard`
        self.top_colour = str(rng.choice(others))
        return StackSetup(seed, self.base_colour, self.top_colour, setup.target_xy)

    def position(self, colour: str) -> np.ndarray:
        return self.data.body(f"{colour}_cube").xpos.copy()

    def target_position(self) -> np.ndarray:
        return self.layout.target_position()

    def base_on_target(self) -> bool:
        base = self.position(self.base_colour)
        xy_error = np.linalg.norm(base[:2] - self.target_position()[:2])
        on_table = abs(base[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE))
        return bool(xy_error <= SUCCESS_XY_TOLERANCE and on_table <= SUCCESS_Z_TOLERANCE)

    def top_on_base(self) -> bool:
        base, top = self.position(self.base_colour), self.position(self.top_colour)
        xy_error = np.linalg.norm(top[:2] - base[:2])
        height_error = abs(top[2] - base[2] - 2 * CUBE_HALF_SIZE)
        return bool(xy_error <= STACK_XY_TOLERANCE and height_error <= SUCCESS_Z_TOLERANCE)

    def is_success(self) -> bool:
        return self.base_on_target() and self.top_on_base()
