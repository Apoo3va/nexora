"""Pick-and-place task: move the red cube onto the green target square.

All positions are in metres, world frame (+Z up). The table top is at z = 0.75 m.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

TABLE_TOP_Z = 0.75
CUBE_HALF_SIZE = 0.025

# Region of the table where cube and target are placed (reachable by the Panda).
SPAWN_X = (0.0, 0.25)
SPAWN_Y = (-0.25, 0.25)
MIN_CUBE_TARGET_DISTANCE = 0.12

# Success: cube centre within this horizontal distance of the target centre
# and resting on the table.
SUCCESS_XY_TOLERANCE = 0.03
SUCCESS_Z_TOLERANCE = 0.01


@dataclass(frozen=True)
class EpisodeSetup:
    seed: int
    cube_xy: tuple[float, float]
    target_xy: tuple[float, float]


class PickPlaceTask:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        self._cube_qadr = model.joint("red_cube_joint").qposadr[0]
        self._cube_dadr = model.joint("red_cube_joint").dofadr[0]
        self._target_id = model.site("target").id
        self._home_key = model.key("panda/home").id

    def reset(self, seed: int) -> EpisodeSetup:
        """Reset robot to home and place cube and target at random (seeded) positions."""
        rng = np.random.default_rng(seed)
        cube_xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]])
        while True:
            target_xy = rng.uniform([SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]])
            if np.linalg.norm(target_xy - cube_xy) >= MIN_CUBE_TARGET_DISTANCE:
                break

        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        q = self._cube_qadr
        self.data.qpos[q : q + 3] = [cube_xy[0], cube_xy[1], TABLE_TOP_Z + CUBE_HALF_SIZE]
        self.data.qpos[q + 3 : q + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._cube_dadr : self._cube_dadr + 6] = 0.0
        self.model.site_pos[self._target_id][:2] = target_xy
        mujoco.mj_forward(self.model, self.data)
        return EpisodeSetup(
            seed=seed,
            cube_xy=(round(float(cube_xy[0]), 4), round(float(cube_xy[1]), 4)),
            target_xy=(round(float(target_xy[0]), 4), round(float(target_xy[1]), 4)),
        )

    def cube_position(self) -> np.ndarray:
        return self.data.body("red_cube").xpos.copy()

    def target_position(self) -> np.ndarray:
        return self.data.site_xpos[self._target_id].copy()

    def placement_error(self) -> float:
        """Horizontal distance (m) between cube centre and target centre."""
        return float(np.linalg.norm(self.cube_position()[:2] - self.target_position()[:2]))

    def is_success(self) -> bool:
        on_table = abs(self.cube_position()[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE))
        return bool(
            self.placement_error() <= SUCCESS_XY_TOLERANCE and on_table <= SUCCESS_Z_TOLERANCE
        )
