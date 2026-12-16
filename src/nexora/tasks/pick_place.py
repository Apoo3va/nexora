"""Pick-and-place task: move the named cube onto the green target square.

Difficulty levels:
- easy: only the red cube is on the table, unrotated.
- hard: red, blue and yellow cubes are all on the table, each randomly rotated, and the
  cube to move is chosen at random. A policy must pick the right one from its description.

Generalisation variations. Each uses exactly the same cube and target layout as `hard` for the
same seed, then changes one thing, so results can be compared scene by scene:
- distractors: adds a green ball (same colour as the target) and a cylinder painted the same
  colour as the cube to move.
- lighting: random light brightness, direction and colour tint.
- colours: the cube to move is purple or orange, colours never used in the training demos.

Cube mass and friction can also be changed (`cube_mass`, `cube_friction`) to measure how much
the grasp tolerates; see scripts/sweep_physics.py.

All positions are in metres, world frame (+Z up). The table top is at z = 0.75 m.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

TABLE_TOP_Z = 0.75
CUBE_HALF_SIZE = 0.025
CUBE_COLOURS = ("red", "blue", "yellow")
UNSEEN_COLOURS = ("purple", "orange")
ALL_CUBE_COLOURS = CUBE_COLOURS + UNSEEN_COLOURS
VARIATIONS = ("distractors", "lighting", "colours")
DIFFICULTIES = ("easy", "hard") + VARIATIONS
DISTRACTORS = ("green_ball", "decoy_cylinder")
DISTRACTOR_HALF_HEIGHT = {"green_ball": 0.025, "decoy_cylinder": 0.03}
CUBE_RGBA = {
    "red": (0.9, 0.1, 0.1, 1),
    "blue": (0.1, 0.25, 0.9, 1),
    "yellow": (0.95, 0.85, 0.1, 1),
    "purple": (0.55, 0.15, 0.75, 1),
    "orange": (1.0, 0.5, 0.05, 1),
}

# Lighting from table_cube.xml (top light diffuse and direction, headlight ambient and diffuse).
# Kept here because the lighting variation changes the model in place.
DEFAULT_LIGHTING = ((0.7, 0.7, 0.7), (0.0, 0.0, -1.0), (0.4, 0.4, 0.4), (0.6, 0.6, 0.6))

# Cube physics. The cubes have contact priority (see table_cube.xml), so their own friction is
# used in every contact, including with the gripper fingers.
DEFAULT_CUBE_MASS = 0.1  # kg
DEFAULT_CUBE_FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling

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
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        difficulty: str = "easy",
        cube_mass: float = DEFAULT_CUBE_MASS,
        cube_friction: float = DEFAULT_CUBE_FRICTION[0],
    ):
        """cube_mass (kg) and cube_friction (sliding coefficient) apply to every cube."""
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"difficulty must be one of {DIFFICULTIES}, got {difficulty!r}")
        if cube_mass <= 0 or cube_friction <= 0:
            raise ValueError("cube_mass and cube_friction must be positive")
        self.model = model
        self.data = data
        self.difficulty = difficulty
        self.cube_mass = cube_mass
        self.cube_friction = cube_friction
        self.object_colour = "red"
        names = [f"{c}_cube" for c in ALL_CUBE_COLOURS] + list(DISTRACTORS)
        self._joints = {n: model.joint(f"{n}_joint") for n in names}
        self._parked = {n: model.body(n).pos.copy() for n in names}
        self._target_id = model.site("target").id
        self._home_key = model.key("panda/home").id
        self._decoy_geom = model.geom("decoy_cylinder").id
        self._light = model.light("top_light").id
        self._cube_bodies = [model.body(f"{c}_cube").id for c in ALL_CUBE_COLOURS]
        self._cube_geoms = [model.geom(f"{c}_cube").id for c in ALL_CUBE_COLOURS]

    @property
    def object_body(self) -> str:
        return f"{self.object_colour}_cube"

    def _sample_xy(self, rng: np.random.Generator, avoid: list[tuple[np.ndarray, float]]):
        lo, hi = [SPAWN_X[0], SPAWN_Y[0]], [SPAWN_X[1], SPAWN_Y[1]]
        while True:
            xy = rng.uniform(lo, hi)
            if all(np.linalg.norm(xy - p) >= d for p, d in avoid):
                return xy

    def _set_body(self, name: str, pos: np.ndarray, yaw: float) -> None:
        joint = self._joints[name]
        q, v = joint.qposadr[0], joint.dofadr[0]
        self.data.qpos[q : q + 3] = pos
        self.data.qpos[q + 3 : q + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
        self.data.qvel[v : v + 6] = 0.0

    def _set_lighting(self, rng: np.random.Generator | None) -> None:
        """Restore default lighting, or draw a random one when given a generator."""
        diffuse, direction, ambient, head_diffuse = (np.array(x) for x in DEFAULT_LIGHTING)
        if rng is not None:
            tint = rng.uniform(0.75, 1.0, size=3)  # uneven RGB = warm or cool light
            diffuse = diffuse * rng.uniform(0.3, 1.6) * tint
            tilt = rng.uniform(-0.6, 0.6, size=2)
            direction = np.array([tilt[0], tilt[1], -1.0]) / np.linalg.norm([*tilt, 1.0])
            ambient = ambient * rng.uniform(0.3, 1.5) * tint
            head_diffuse = head_diffuse * rng.uniform(0.3, 1.5) * tint
        self.model.light_diffuse[self._light] = diffuse
        self.model.light_dir[self._light] = direction
        self.model.vis.headlight.ambient[:] = ambient
        self.model.vis.headlight.diffuse[:] = head_diffuse

    def _set_cube_physics(self) -> None:
        """Apply this task's cube mass and friction (the model is shared, so always set both)."""
        mass = self.cube_mass
        friction = np.array(DEFAULT_CUBE_FRICTION)
        friction[0] = self.cube_friction
        side = 2 * CUBE_HALF_SIZE
        inertia = mass * side**2 / 6  # solid cube, same about every axis
        for body, geom in zip(self._cube_bodies, self._cube_geoms, strict=True):
            self.model.body_mass[body] = mass
            self.model.body_inertia[body] = inertia
            self.model.geom_friction[geom] = friction
        # Recompute quantities MuJoCo derives from masses (e.g. constraint scaling); without this
        # a changed mass makes the contact solver unstable.
        mujoco.mj_setConst(self.model, self.data)

    def reset(self, seed: int) -> EpisodeSetup:
        """Reset the robot to home and lay out cubes and target from a seeded random draw."""
        rng = np.random.default_rng(seed)
        # Physics first: mj_setConst (inside) overwrites the simulation state, so the robot is
        # put in its home pose only afterwards.
        self._set_cube_physics()
        mujoco.mj_resetDataKeyframe(self.model, self.data, self._home_key)
        cube_z = TABLE_TOP_Z + CUBE_HALF_SIZE

        # Same random draws as `hard` for every level except easy, so layouts match by seed.
        if self.difficulty == "easy":
            self.object_colour = "red"
            on_table = ["red"]
        else:
            self.object_colour = str(rng.choice(CUBE_COLOURS))
            on_table = list(CUBE_COLOURS)

        placed: dict[str, tuple[np.ndarray, float]] = {}
        for colour in on_table:
            xy = self._sample_xy(rng, [(p, MIN_CUBE_CUBE_DISTANCE) for p, _ in placed.values()])
            yaw = float(rng.uniform(-np.pi / 4, np.pi / 4)) if self.difficulty != "easy" else 0.0
            placed[colour] = (xy, yaw)
        avoid = [
            (xy, MIN_CUBE_TARGET_DISTANCE if c == self.object_colour else MIN_CUBE_CUBE_DISTANCE)
            for c, (xy, _) in placed.items()
        ]
        target_xy = self._sample_xy(rng, avoid)

        # Variation-specific changes, drawn after the shared layout.
        if self.difficulty == "colours":
            # Swap the chosen cube for an unseen colour, keeping its position and rotation.
            new_colour = str(rng.choice(UNSEEN_COLOURS))
            placed[new_colour] = placed.pop(self.object_colour)
            self.object_colour = new_colour
        distractors: dict[str, tuple[np.ndarray, float]] = {}
        if self.difficulty == "distractors":
            taken = [(xy, MIN_CUBE_CUBE_DISTANCE) for xy, _ in placed.values()]
            taken.append((target_xy, MIN_CUBE_CUBE_DISTANCE))
            for name in DISTRACTORS:
                xy = self._sample_xy(rng, taken)
                taken.append((xy, MIN_CUBE_CUBE_DISTANCE))
                distractors[name] = (xy, 0.0)
            self.model.geom_rgba[self._decoy_geom] = CUBE_RGBA[self.object_colour]
        self._set_lighting(rng if self.difficulty == "lighting" else None)

        for colour in ALL_CUBE_COLOURS:
            name = f"{colour}_cube"
            if colour in placed:
                xy, yaw = placed[colour]
                self._set_body(name, np.array([xy[0], xy[1], cube_z]), yaw)
            else:
                self._set_body(name, self._parked[name], 0.0)
        for name in DISTRACTORS:
            if name in distractors:
                xy, yaw = distractors[name]
                z = TABLE_TOP_Z + DISTRACTOR_HALF_HEIGHT[name]
                self._set_body(name, np.array([xy[0], xy[1], z]), yaw)
            else:
                self._set_body(name, self._parked[name], 0.0)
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

    def cube_positions(self) -> dict[str, np.ndarray]:
        """Positions of all cubes currently on the table (parked ones are left out), by colour."""
        return {
            c: self.data.body(f"{c}_cube").xpos.copy()
            for c in ALL_CUBE_COLOURS
            if self.data.body(f"{c}_cube").xpos[2] > TABLE_TOP_Z / 2
        }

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
