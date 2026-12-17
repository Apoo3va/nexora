"""The measurements of scripts/probe_smolvla.py (no LeRobot needed)."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

from nexora.control.ik import solve_ik
from nexora.control.panda import ARM_JOINTS, GRIPPER_SITE, PandaController
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import PickPlaceTask

pytestmark = pytest.mark.skipif(not PANDA_XML.is_file(), reason="Panda assets missing")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("probe", ROOT / "scripts" / "probe_smolvla.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


@pytest.fixture(scope="module")
def scene():
    model, data = load_panda_table()
    task = PickPlaceTask(model, data, "hard")
    task.reset(3)
    return model, data, task


def chunk_reaching(model, data, point):
    """An 8-value action chunk whose arm joints put the gripper at `point`."""
    quat = PandaController(model, data).grasp_quat(0.0)
    joints, converged = solve_ik(model, data, GRIPPER_SITE, ARM_JOINTS, point, quat)
    assert converged
    home = np.array([data.qpos[model.joint(j).qposadr[0]] for j in ARM_JOINTS])
    return np.array([[*home, 0.0], [*joints, 0.0], [*home, 0.0]])


def test_kinematics_matches_the_simulator(scene):
    model, data, _ = scene
    kin = probe.Kinematics(model)
    mujoco.mj_forward(model, data)
    joints = np.array([data.qpos[model.joint(j).qposadr[0]] for j in ARM_JOINTS])
    np.testing.assert_allclose(kin.gripper(joints), data.site(GRIPPER_SITE).xpos, atol=1e-9)


def test_reaching_down_to_a_cube_counts_as_heading_for_it(scene):
    model, data, task = scene
    cubes = task.cube_positions()
    for colour, pos in cubes.items():
        chunk = chunk_reaching(model, data, pos + np.array([0.01, 0.0, 0.0]))
        result = probe.heading(chunk, probe.Kinematics(model), cubes)
        assert result["cube"] == colour


def test_reaching_down_away_from_every_cube_counts_as_no_cube(scene):
    model, data, task = scene
    cubes = task.cube_positions()
    target = task.target_position()  # the target is apart from all cubes
    chunk = chunk_reaching(model, data, target + np.array([0.0, 0.0, 0.03]))
    result = probe.heading(chunk, probe.Kinematics(model), cubes)
    assert result["cube"] is None
    assert result["distance_to_nearest_m"] > probe.NEAR_CUBE_M


def test_staying_high_counts_as_no_cube(scene):
    model, data, task = scene
    cubes = task.cube_positions()
    above = next(iter(cubes.values())) + np.array([0.0, 0.0, 0.25])
    chunk = chunk_reaching(model, data, above)
    assert probe.heading(chunk, probe.Kinematics(model), cubes)["cube"] is None


def test_on_target_finds_the_cube_resting_on_the_target():
    model, data = load_panda_table()
    task = PickPlaceTask(model, data, "hard")
    setup = task.reset(3)
    assert probe.on_target(task) == []
    others = [c for c in task.cube_positions() if c != setup.object_colour]
    target = task.target_position()
    pos = np.array([target[0], target[1], task.cube_positions()[others[0]][2]])
    task._set_body(f"{others[0]}_cube", pos, 0.0)
    mujoco.mj_forward(model, data)
    assert probe.on_target(task) == [others[0]]
