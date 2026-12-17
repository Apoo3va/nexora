"""Gymnasium environment for learning pick-and-place with reinforcement learning.

The agent sees exact positions (like the scripted baseline, not camera images) and moves the
gripper in small Cartesian steps; inverse kinematics turns each step into joint targets.

Observation (20 values, metres unless noted):
    gripper position (3), gripper opening (1), cube position (3), cube minus gripper (3),
    target position x-y (2), target minus cube x-y (2), cube height above the table (1),
    cube yaw as sin and cos of 4x the angle (2; a cube looks the same every 90 degrees),
    commanded gripper position (3)
Action (4 values in [-1, 1]):
    change of the commanded gripper position x, y, z (at most MAX_STEP_M per step) and grip
    (> 0 closes). The commanded position is held between actions, like a real position
    controller, and is part of the observation, so the agent sees everything that matters.
Reward (potential-based shaping, Ng et al. 1999, plus a success bonus):
    progress towards reaching the cube, lifting it and carrying it over the target, i.e.
    GAMMA * potential(next state) - potential(state). Paying for *progress* rather than for
    *being* in a good state matters: an earlier version paid about 3 per step for holding the
    cube above the target, so hovering there forever was worth far more than finishing (5 once,
    then the episode ends), and SAC learned not to finish. The potential must also never drop
    on the way to success (see `_potential`).
"""

from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np

from nexora.control.ik import solve_ik
from nexora.control.panda import (
    ARM_JOINTS,
    GRIPPER_ACTUATOR,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_SITE,
    PandaController,
)
from nexora.sim.scenes import load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, TABLE_TOP_Z, PickPlaceTask

CONTROL_PERIOD_S = 0.1  # 10 actions per second, like the demonstrations
MAX_STEP_M = 0.03  # largest change of the commanded gripper position per action
MAX_LEAD_M = 0.02  # the command may run at most this far ahead of the real gripper
MAX_STEPS = 200  # 20 seconds per episode (a scripted pick-and-place takes about 14 s)
LIFTED_M = 0.03  # cube counts as lifted when its bottom is this far above the table
SUCCESS_BONUS = 10.0
GAMMA = 0.99  # discount used by the shaping; train with the same gamma
# Fixed input scaling for the networks, chosen from the workspace geometry (not from data):
# (observation - OBS_CENTER) / OBS_SCALE puts every value roughly in [-3, 3]. Without it the last
# few centimetres of a placement are differences of about 0.01 that a network barely sees.
_POS_CENTER, _POS_SCALE = [0.15, 0.0, TABLE_TOP_Z + 0.1], [0.1, 0.15, 0.15]
OBS_CENTER = np.array(
    _POS_CENTER
    + [0.065]
    + _POS_CENTER
    + [0, 0, 0]
    + _POS_CENTER[:2]
    + [0, 0]
    + [0.05]
    + [0, 0]
    + _POS_CENTER,
    dtype=np.float32,
)
OBS_SCALE = np.array(
    _POS_SCALE
    + [0.015]
    + _POS_SCALE
    + [0.05, 0.05, 0.1]
    + _POS_SCALE[:2]
    + [0.1, 0.1]
    + [0.05]
    + [1, 1]
    + _POS_SCALE,
    dtype=np.float32,
)
# Workspace the gripper may move in (world frame, metres): above the reachable table area.
WORKSPACE_LOW = np.array([-0.15, -0.35, TABLE_TOP_Z + 0.005])
WORKSPACE_HIGH = np.array([0.40, 0.35, TABLE_TOP_Z + 0.35])


class PickPlaceEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, difficulty: str = "easy", seed_offset: int = 0):
        super().__init__()
        self.model, self.data = load_panda_table()
        self.task = PickPlaceTask(self.model, self.data, difficulty)
        self.seed_offset = seed_offset
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(20,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self._site = self.model.site(GRIPPER_SITE).id
        self._fingers = [self.model.joint(f"panda/finger_joint{i}").qposadr[0] for i in (1, 2)]
        self._steps_per_action = round(CONTROL_PERIOD_S / self.model.opt.timestep)
        self._rng = np.random.default_rng()

    # --- helpers -------------------------------------------------------------------------
    def _gripper(self) -> np.ndarray:
        return self.data.site_xpos[self._site].copy()

    def _opening(self) -> float:
        return float(sum(self.data.qpos[a] for a in self._fingers))

    def _obs(self) -> np.ndarray:
        g = self._gripper()
        c = self.task.cube_position()
        t = self.task.target_position()
        yaw4 = 4 * self.task.cube_yaw()
        return np.concatenate(
            [
                g,
                [self._opening()],
                c,
                c - g,
                t[:2],
                t[:2] - c[:2],
                [c[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE)],
                [np.sin(yaw4), np.cos(yaw4)],
                self._command,
            ]
        ).astype(np.float32)

    def _lifted(self) -> bool:
        return self.task.cube_position()[2] - (TABLE_TOP_Z + CUBE_HALF_SIZE) > LIFTED_M

    def _potential(self) -> float:
        """How far along the task is (0-3). Rises as the gripper nears the cube, the cube is
        lifted, and the cube nears the target. Once the cube is over the target, being lifted
        stops counting, so lowering it onto the target does not look like losing progress."""
        g, c, t = self._gripper(), self.task.cube_position(), self.task.target_position()
        reach = 1.0 - np.tanh(10.0 * np.linalg.norm(c - g))
        over_target = 1.0 - np.tanh(10.0 * np.linalg.norm(t[:2] - c[:2]))
        lifted = float(self._lifted())
        return float(reach + lifted * (1.0 - over_target) + 2.0 * over_target)

    # --- gym API -------------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        scene_seed = (options or {}).get("scene_seed")
        if scene_seed is None:
            scene_seed = self.seed_offset + int(self._rng.integers(1_000_000))
        self.setup = self.task.reset(int(scene_seed))
        ctrl = PandaController(self.model, self.data)
        self._quat = ctrl.grasp_quat(self.task.cube_yaw())  # gripper lined up with the cube
        self.data.ctrl[GRIPPER_ACTUATOR] = GRIPPER_OPEN
        self._command = self._gripper()
        self._steps = 0
        self._phi = self._potential()
        return self._obs(), {"scene_seed": int(scene_seed)}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        command = np.clip(self._command + MAX_STEP_M * action[:3], WORKSPACE_LOW, WORKSPACE_HIGH)
        # Keep the command near the real gripper, so it cannot run away while the gripper is
        # blocked (for example pressing on the table).
        gripper = self._gripper()
        self._command = gripper + np.clip(command - gripper, -MAX_LEAD_M, MAX_LEAD_M)
        q_goal, _ = solve_ik(
            self.model, self.data, GRIPPER_SITE, ARM_JOINTS, self._command, self._quat, max_iters=50
        )
        start = self.data.ctrl[:7].copy()
        self.data.ctrl[GRIPPER_ACTUATOR] = GRIPPER_CLOSED if action[3] > 0 else GRIPPER_OPEN
        n = self._steps_per_action
        for i in range(1, n + 1):
            self.data.ctrl[:7] = start + (i / n) * (q_goal - start)
            mujoco.mj_step(self.model, self.data)
        self._steps += 1
        success = self.task.is_success() and action[3] <= 0  # resting on the target, let go
        fell = self.task.cube_position()[2] < TABLE_TOP_Z - 0.05  # knocked off the table
        terminated = bool(success or fell)
        phi = 0.0 if terminated else self._potential()  # the end of an episode has potential 0
        reward = GAMMA * phi - self._phi + (SUCCESS_BONUS if success else 0.0)
        self._phi = phi
        truncated = self._steps >= MAX_STEPS
        info = {"is_success": success, "placement_error_m": self.task.placement_error()}
        return self._obs(), reward, terminated, truncated, info


def scripted_env_policy(obs: np.ndarray, phase: dict) -> np.ndarray:
    """A hand-written controller that uses only the RL interface (observations in, actions out).

    Used to check that the environment is solvable before training. `phase` keeps its state.
    """
    cube, target_xy, g = obs[4:7], obs[10:12], obs[17:20]  # g: commanded gripper position
    rel = cube - g
    stage = phase.setdefault("stage", "above")
    move = np.zeros(3)
    grip = -1.0
    if stage == "above":
        goal = cube + [0, 0, 0.08]
        move = goal - g
        if np.linalg.norm(move) < 0.01:
            phase["stage"] = "down"
    elif stage == "down":
        move = rel
        if np.linalg.norm(rel) < 0.008:
            phase["stage"], phase["t"] = "grip", 0
    elif stage == "grip":
        grip = 1.0
        phase["t"] += 1
        if phase["t"] >= 8:
            phase["stage"] = "lift"
    elif stage == "lift":
        grip = 1.0
        move = np.array([0, 0, TABLE_TOP_Z + 0.15 - g[2]])
        if abs(move[2]) < 0.01:
            phase["stage"] = "carry"
    elif stage == "carry":
        grip = 1.0
        move = np.array([target_xy[0] - g[0], target_xy[1] - g[1], 0.0])
        if np.linalg.norm(move) < 0.005:
            phase["stage"] = "lower"
    elif stage == "lower":
        grip = 1.0
        move = np.array([0, 0, TABLE_TOP_Z + CUBE_HALF_SIZE + 0.005 - g[2]])
        if abs(move[2]) < 0.004:
            phase["stage"], phase["t"] = "release", 0
    elif stage == "release":
        grip = -1.0
    action = np.zeros(4)
    action[:3] = np.clip(move / MAX_STEP_M, -1, 1)
    action[3] = grip
    return action
