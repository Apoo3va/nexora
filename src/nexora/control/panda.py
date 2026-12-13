"""Simple position controller for the simulated Franka Panda."""

import mujoco
import numpy as np

from nexora.control.ik import solve_ik

ARM_JOINTS = [f"panda/joint{i}" for i in range(1, 8)]
GRIPPER_SITE = "panda/gripper"
GRIPPER_ACTUATOR = 7  # actuator8: 0 = closed, 255 = open
GRIPPER_OPEN = 255.0
GRIPPER_CLOSED = 0.0


class PandaController:
    """Moves the gripper to Cartesian targets by solving IK and sending joint position targets.

    The gripper points down (the orientation it had when the controller was created) and can
    be turned about the vertical axis to line up with an object.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, on_step=None) -> None:
        self.model = model
        self.data = data
        self.on_step = on_step  # optional callback after each physics step (e.g. viewer.sync)
        self._site_id = model.site(GRIPPER_SITE).id
        self._qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        mujoco.mj_forward(model, data)
        self.down_quat = np.zeros(4)
        mujoco.mju_mat2Quat(self.down_quat, data.site_xmat[self._site_id])

    def gripper_position(self) -> np.ndarray:
        return self.data.site_xpos[self._site_id].copy()

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            if self.on_step is not None:
                self.on_step()

    def grasp_quat(self, yaw: float) -> np.ndarray:
        """Gripper pointing down, turned by `yaw` radians about the world vertical axis."""
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, turn, self.down_quat)
        return quat

    def move_to(
        self,
        target: np.ndarray,
        yaw: float = 0.0,
        duration_s: float = 1.5,
        settle_s: float = 0.5,
    ) -> bool:
        """Move the gripper to `target` (metres, world frame), turned by `yaw` (radians)."""
        q_goal, ok = solve_ik(
            self.model,
            self.data,
            GRIPPER_SITE,
            ARM_JOINTS,
            np.asarray(target),
            self.grasp_quat(yaw),
        )
        if not ok:
            return False
        q_start = self.data.qpos[self._qadr].copy()
        n = max(1, int(duration_s / self.model.opt.timestep))
        for i in range(1, n + 1):
            s = i / n
            s = 3 * s**2 - 2 * s**3  # smooth start and stop
            self.data.ctrl[:7] = q_start + s * (q_goal - q_start)
            self.step()
        self.step(int(settle_s / self.model.opt.timestep))
        return True

    def set_gripper(self, closed: bool, duration_s: float = 0.5) -> None:
        self.data.ctrl[GRIPPER_ACTUATOR] = GRIPPER_CLOSED if closed else GRIPPER_OPEN
        self.step(int(duration_s / self.model.opt.timestep))
