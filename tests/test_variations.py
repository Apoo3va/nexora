"""Generalisation variations: same layout as `hard`, with one thing changed."""

import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import (
    CUBE_RGBA,
    DEFAULT_CUBE_FRICTION,
    DEFAULT_CUBE_MASS,
    DEFAULT_LIGHTING,
    DISTRACTORS,
    MIN_CUBE_CUBE_DISTANCE,
    UNSEEN_COLOURS,
    PickPlaceTask,
)

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


@pytest.fixture(scope="module")
def scene():
    return load_panda_table()


@pytest.mark.parametrize("variation", ["distractors", "lighting"])
def test_variation_keeps_hard_layout(scene, variation):
    model, data = scene
    for seed in range(10):
        hard = PickPlaceTask(model, data, "hard").reset(seed)
        varied = PickPlaceTask(model, data, variation).reset(seed)
        assert (varied.object_colour, varied.cube_xy, varied.target_xy) == (
            hard.object_colour,
            hard.cube_xy,
            hard.target_xy,
        )


def test_colours_swaps_in_unseen_colour_at_same_place(scene):
    model, data = scene
    for seed in range(10):
        hard = PickPlaceTask(model, data, "hard").reset(seed)
        task = PickPlaceTask(model, data, "colours")
        varied = task.reset(seed)
        assert varied.object_colour in UNSEEN_COLOURS
        assert (varied.cube_xy, varied.target_xy) == (hard.cube_xy, hard.target_xy)
        assert data.body(f"{hard.object_colour}_cube").xpos[2] < 0.1  # original cube parked
        assert np.allclose(task.cube_position()[:2], varied.cube_xy, atol=1e-3)


def test_distractors_are_on_table_and_clear_of_cubes(scene):
    model, data = scene
    task = PickPlaceTask(model, data, "distractors")
    for seed in range(10):
        setup = task.reset(seed)
        cubes = [data.body(f"{c}_cube").xpos[:2] for c in ("red", "blue", "yellow")]
        for name in DISTRACTORS:
            pos = data.body(name).xpos
            assert pos[2] > 0.7
            assert all(np.linalg.norm(pos[:2] - c) >= MIN_CUBE_CUBE_DISTANCE for c in cubes)
        decoy = model.geom_rgba[model.geom("decoy_cylinder").id]
        assert np.allclose(decoy, CUBE_RGBA[setup.object_colour])


def test_lighting_changes_and_is_restored(scene):
    model, data = scene
    light = model.light("top_light").id
    PickPlaceTask(model, data, "lighting").reset(seed=1)
    assert not np.allclose(model.light_diffuse[light], DEFAULT_LIGHTING[0])
    PickPlaceTask(model, data, "hard").reset(seed=1)
    assert np.allclose(model.light_diffuse[light], DEFAULT_LIGHTING[0])
    assert np.allclose(model.vis.headlight.ambient, DEFAULT_LIGHTING[2])


def test_scripted_baseline_handles_unseen_colour(scene):
    model, data = scene
    task = PickPlaceTask(model, data, "colours")
    task.reset(seed=0)
    ctrl = PandaController(model, data)
    assert scripted_pick_place(ctrl, task.cube_position(), task.target_position(), task.cube_yaw())
    assert task.is_success()


def test_cube_positions_lists_only_cubes_on_table(scene):
    model, data = scene
    easy = PickPlaceTask(model, data, "easy")
    easy.reset(0)
    assert set(easy.cube_positions()) == {"red"}
    task = PickPlaceTask(model, data, "colours")
    setup = task.reset(0)
    assert setup.object_colour in task.cube_positions()
    assert len(task.cube_positions()) == 3


def test_cube_mass_and_friction_are_applied_and_restored(scene):
    model, data = scene
    red = model.body("red_cube").id
    red_geom = model.geom("red_cube").id
    hard = PickPlaceTask(model, data, "hard").reset(3)
    changed = PickPlaceTask(model, data, "hard", cube_mass=0.5, cube_friction=0.3).reset(3)
    assert (changed.cube_xy, changed.target_xy) == (hard.cube_xy, hard.target_xy)
    assert model.body_mass[red] == pytest.approx(0.5)
    assert np.allclose(model.body_inertia[red], 0.5 * 0.05**2 / 6)
    assert model.geom_friction[red_geom][0] == pytest.approx(0.3)
    PickPlaceTask(model, data, "hard").reset(3)
    assert model.body_mass[red] == pytest.approx(DEFAULT_CUBE_MASS)
    assert np.allclose(model.geom_friction[red_geom], DEFAULT_CUBE_FRICTION)
    assert np.allclose(model.body_inertia[red], DEFAULT_CUBE_MASS * 0.05**2 / 6)


def test_changing_physics_keeps_robot_at_home(scene):
    model, data = scene
    PickPlaceTask(model, data, "hard").reset(0)
    expected = data.qpos.copy()  # robot at home, cubes laid out for seed 0
    PickPlaceTask(model, data, "hard", cube_mass=1.0).reset(0)
    assert np.allclose(data.qpos, expected)


def test_invalid_physics_rejected(scene):
    model, data = scene
    with pytest.raises(ValueError):
        PickPlaceTask(model, data, "hard", cube_mass=0)
