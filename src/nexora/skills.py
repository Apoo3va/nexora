"""Reusable manipulation skills: reach, grasp and place, plus the checks that make them safe
to chain.

Each skill does one thing and reports whether it worked (`SkillResult`). Skills see the world
only through `Perception`, which can add position noise to imitate an imperfect detector, so a
skill must look again rather than trust an old position. Checks use what a real robot can
measure: the finger gap (is something in the hand?) and a fresh look at the scene.

`move_cube` composes them into "pick this cube and put it there", with an optional number of
retries; `stack` composes two of those into the two-step stacking task.
"""

from dataclasses import dataclass

import numpy as np

from nexora.control.panda import PandaController
from nexora.tasks.pick_place import CUBE_HALF_SIZE, TABLE_TOP_Z

APPROACH_HEIGHT = 0.10  # metres above the grasp or place point
CARRY_CLEARANCE = 0.15  # carry height above the table top, clears a stacked cube
RELEASE_GAP = 0.005  # let go this far above the surface
HOLDING_MIN_GAP = 0.02  # finger gap (m) above which something is in the hand (cube = 0.05)
PLACE_XY_TOLERANCE = 0.025  # a placement checks out if the cube is seen this close
PLACE_Z_TOLERANCE = 0.015
FINGER_JOINTS = ("panda/finger_joint1", "panda/finger_joint2")


@dataclass(frozen=True)
class SkillResult:
    ok: bool
    reason: str = ""


class Perception:
    """Where things are, as a camera-based detector would report them.

    `noise_m` is the standard deviation of a horizontal position error, drawn fresh for every
    look. Height and rotation come back exact (depth gives height well; a turned gripper
    tolerates small angle errors).
    """

    def __init__(self, data, noise_m: float = 0.0, rng: np.random.Generator | None = None):
        self.data = data
        self.noise_m = noise_m
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def _noisy(self, pos: np.ndarray) -> np.ndarray:
        pos = pos.copy()
        if self.noise_m > 0:
            pos[:2] += self.rng.normal(0.0, self.noise_m, size=2)
        return pos

    def cube(self, colour: str) -> tuple[np.ndarray, float]:
        """(position, yaw folded into [-45, 45] degrees) of a cube."""
        body = self.data.body(f"{colour}_cube")
        w, x, y, z = body.xquat
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        yaw = float((yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        return self._noisy(body.xpos), yaw

    def site(self, name: str) -> np.ndarray:
        return self._noisy(self.data.site(name).xpos)


class Skills:
    def __init__(self, ctrl: PandaController, perception: Perception):
        self.ctrl = ctrl
        self.see = perception
        self._fingers = [ctrl.model.joint(j).qposadr[0] for j in FINGER_JOINTS]
        self._yaw = 0.0  # gripper rotation kept between skills

    # Proprioception -------------------------------------------------------------------
    def finger_gap(self) -> float:
        return float(sum(self.ctrl.data.qpos[a] for a in self._fingers))

    def holding(self) -> bool:
        return self.finger_gap() > HOLDING_MIN_GAP

    # Skills ---------------------------------------------------------------------------
    def reach(self, position: np.ndarray, yaw: float | None = None) -> SkillResult:
        """Move the gripper to `position`, optionally turned to `yaw`."""
        if yaw is not None:
            self._yaw = yaw
        if not self.ctrl.move_to(position, self._yaw):
            return SkillResult(False, "unreachable")
        return SkillResult(True)

    def grasp(self, colour: str) -> SkillResult:
        """Look for the cube, grasp it and lift it to carry height. Checks the finger gap."""
        cube, yaw = self.see.cube(colour)
        up = np.array([0.0, 0.0, 1.0])
        self.ctrl.set_gripper(closed=False)
        for point in (cube + APPROACH_HEIGHT * up, cube):
            result = self.reach(point, yaw)
            if not result.ok:
                return result
        self.ctrl.set_gripper(closed=True, duration_s=1.0)
        lifted = np.array([cube[0], cube[1], TABLE_TOP_Z + CARRY_CLEARANCE])
        result = self.reach(lifted)
        if not result.ok:
            return result
        if not self.holding():
            return SkillResult(False, "missed the cube")
        return SkillResult(True)

    def place(self, xy: np.ndarray, surface_z: float) -> SkillResult:
        """Carry the held cube over `xy`, set it down on a surface at height `surface_z`,
        let go and back off."""
        if not self.holding():
            return SkillResult(False, "nothing in the hand")
        centre_z = surface_z + CUBE_HALF_SIZE + RELEASE_GAP
        carry = np.array([xy[0], xy[1], TABLE_TOP_Z + CARRY_CLEARANCE])
        for point in (carry, np.array([xy[0], xy[1], centre_z])):
            result = self.reach(point)
            if not result.ok:
                return result
        self.ctrl.set_gripper(closed=False, duration_s=0.7)
        return self.reach(np.array([xy[0], xy[1], centre_z + APPROACH_HEIGHT]))

    def check_placed(self, colour: str, xy: np.ndarray, surface_z: float) -> SkillResult:
        """Look again: is the cube resting at `xy` on the surface?"""
        cube, _ = self.see.cube(colour)
        if np.linalg.norm(cube[:2] - xy[:2]) > PLACE_XY_TOLERANCE:
            return SkillResult(False, "cube not where it was put")
        if abs(cube[2] - (surface_z + CUBE_HALF_SIZE)) > PLACE_Z_TOLERANCE:
            return SkillResult(False, "cube not resting on the surface")
        return SkillResult(True)

    # Composition ----------------------------------------------------------------------
    def move_cube(self, colour: str, where, retries: int = 0, check: bool = True) -> SkillResult:
        """Grasp the cube and place it. `where()` gives (xy, surface height) and is called
        just before placing, so it can look again. With `check`, a failed grasp or a bad
        placement is detected and the whole move is retried up to `retries` times."""
        result = SkillResult(False, "not tried")
        for _ in range(retries + 1):
            result = self.grasp(colour)
            if not result.ok and check:
                self.ctrl.set_gripper(closed=False)
                continue
            xy, surface_z = where()
            result = self.place(xy, surface_z)
            if not check:
                return SkillResult(True, "not checked")
            if result.ok:
                result = self.check_placed(colour, xy, surface_z)
                if result.ok:
                    return result
        return result


STRATEGIES = ("checked_retry", "checked", "plan_once")


def stack(skills: Skills, base: str, top: str, strategy: str = "checked_retry") -> SkillResult:
    """Put `base` on the green target, then `top` on `base`.

    Strategies (the ablation):
    - checked_retry: look again before every step, check every step, retry a failed move twice.
    - checked: look again and check, but give up at the first failed check.
    - plan_once: look once at the start, plan the whole sequence from that, never check.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    cube_top = TABLE_TOP_Z + 2 * CUBE_HALF_SIZE
    if strategy == "plan_once":
        target = skills.see.site("target")
        skills.move_cube(base, lambda: (target[:2], TABLE_TOP_Z), check=False)
        # The base cube is assumed to be exactly where it was sent.
        skills.move_cube(top, lambda: (target[:2], cube_top), check=False)
        return SkillResult(True, "not checked")

    retries = 2 if strategy == "checked_retry" else 0
    result = skills.move_cube(
        base, lambda: (skills.see.site("target")[:2], TABLE_TOP_Z), retries=retries
    )
    if not result.ok:
        return SkillResult(False, f"base: {result.reason}")

    def on_base():
        position, _ = skills.see.cube(base)  # look again: where did the base cube end up?
        return position[:2], position[2] + CUBE_HALF_SIZE

    result = skills.move_cube(top, on_base, retries=retries)
    return result if result.ok else SkillResult(False, f"top: {result.reason}")
