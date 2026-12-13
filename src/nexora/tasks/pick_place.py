"""Pick-and-place task: move the named cube onto the green target square.

Two difficulty levels:
- easy: only the red cube is on the table, unrotated.
- hard: red, blue and yellow cubes are all on the table, each randomly rotated, and the
  cube to move is chosen at random. A policy must pick the right one from its description.

All positions are in metres, world frame (+Z up). The table top is at z = 0.75 m.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

TABLE_TOP_Z = 0.75
CUBE_HALF_SIZE = 0.025
CUBE_COLOURS = ("red", "blue", "yellow")
DIFFICULTIES = ("easy", "hard")

# Region of the table where cubes and target are placed (reachable by the Panda).
SPAWN_X = (0.0, 0.25)
SPAWN_Y = (-0.25, 0.25)
MIN_CUBE_TARGET_DISTANCE = 0.12
MIN_CUBE_CUBE_DISTANCE = 0.09  # keeps the gripper fingers clear of neighbouring cubes

# Success: the chosen cube's centre within this horizontal distance of the target centre
# and resting on the table.
SUCCESS_XY_TOLERANCE = 0.03
SUCCESS_Z_TOLERANCE = 0.01


@dataclass(frozen=True)
class EpisodeSetup:
    seed: int
    difficulty: str
    object_colour: str
    cube_xy: tuple[float, float]  # the cube to move
    cube_yaw: float  # radians
    target_xy: tuple[float, float]

    @property
    def instruction(self) -> str:
        return f"put the {self.object_colour} cube on the green square"


def _round_xy(xy: np.ndarray) -> tuple[float, float]:
    return round(float(xy[0]), 4), round(float(xy[1]), 4)


class PickPlaceTask:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, difficulty: str = "easy"):
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}, got {difficulty!r}")
        self.model = model
        self.data = data
        self.difficulty = difficulty
        self.object_colour = "red"
        self._joints = {c: model.joint(f"{c}_cube_joint") for c in CUBE_COLOURS}
        self._parked = {c: model.body(f"{c}_cube").pos.copy() for c in CUBE_COLOURS}
        self._target_id = model.site("target").id
        self._home_key = model.key("panda/home").id

    @property
    def object_body(self) -> str:
        return f"{self.object_colour}_cube"

    def _sample_xy(self, rng: np.random.Generator, avoid: list[tuple[np.ndarray, float]]):
        lo, hi = [SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]]
        while True:
            xy = rng.uniform(lo, hi)
            if all(np.linalg.norm(xy - p) >= d for p, d in avoid):
                return xy

    def _set_cube(self, colour: str, pos: np.ndarray, yaw: float) -> None:
        joint = self._joints[colour]
        q, v = joint.qposadr[0], joint.dofadr[0]
        self.data.qpos[q : q + 3] = pos
        self.data.qpos[q + 3 : q + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qvel[v : v + 6] = 0.0

    def reset(self, seed: int) -> EpisodeSetup:
        """Reset the robot to home and lay out cubes and target from a seeded random draw."""
        rng = np.random.default_rng(seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        cube_z = TABLE_TOP_Z + CUBE_HALF_SIZE

        if self.difficulty == "easy":
            self.object_colour = "red"
            on_table = ["red"]
        else:
            self.object_colour = str(rng.choice(CUBE_COLOURS))
            on_table = list(CUBE_COLOURS)

        placed: dict[str, tuple[np.ndarray, float]] = {}
        for colour in on_table:
            xy = self._sample_xy(rng, [(p, MIN_CUBE_CUBE_DISTANCE) for p, _ in placed.values()])
            yaw = float(rng.uniform(-np.pi / 4, np.pi / 4)) if self.difficulty == "hard" else 0.0
            placed[colour] = (xy, yaw)
        avoid = [
            (xy, MIN_CUBE_TARGET_DISTANCE if c == self.object_colour else MIN_CUBE_CUBE_DISTANCE)
            for c, (xy, _) in placed.items()
        ]
        target_xy = self._sample_xy(rng, avoid)

        for colour in CUBE_COLOURS:
            if colour in placed:
                xy, yaw = placed[colour]
                self._set_cube(colour, np.array([xy[0], xy[1], cube_z]), yaw)
            else:
                self._set_cube(colour, self._parked[colour], 0.0)
        self.model.site_pos[self._target_id][:2] = target_xy
        mujoco.mj_forward(self.model, self.data)

        xy, yaw = placed[self.object_colour]
        return EpisodeSetup(
            seed=seed,
            difficulty=self.difficulty,
            object_colour=self.object_colour,
            cube_xy=_round_xy(xy),
            cube_yaw=round(yaw, 4),
            target_xy=_round_xy(target_xy),
        )

    def cube_position(self) -> np.ndarray:
        """Position of the cube that has to be moved."""
        return self.data.body(self.object_body).xpos.copy()

    def cube_yaw(self) -> float:
        """Rotation (radians) of the cube to move about the vertical, folded into [-45, 45] deg.

        A cube looks the same every 90 degrees, so any angle is equivalent to one in this range.
        """
        w, x, y, z = self.data.body(self.object_body).xquat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)

    def target_position(self) -> np.ndarray:
        return self.data.site_xpos[self._target_id].copy()

    def placement_error(self) -> float:
        """Horizontal distance (m) between the chosen cube's centre and the target centre."""
        return float(np.linalg.norm(self.cube_position()[:2] - self.target_position()[:2]))

    def is_success(self) -> bool:
        on_table = abs(self.cube_position()[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE))
        return bool(
            self.placement_error() <= SUCCESS_XY_TOLERANCE and on_table <= SUCCESS_Z_TOLERANCE
        )
