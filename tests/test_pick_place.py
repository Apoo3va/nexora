import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import (
    MIN_CUBE_CUBE_DISTANCE,
    MIN_CUBE_TARGET_DISTANCE,
    PickPlaceTask,
)

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


@pytest.fixture
def task():
    model, data = load_panda_table()
    return PickPlaceTask(model, data)


def test_reset_is_deterministic(task):
    a = task.reset(seed=3)
    b = task.reset(seed=3)
    c = task.reset(seed=4)
    assert a == b
    assert a != c


def test_cube_and_target_are_separated(task):
    for seed in range(20):
        setup = task.reset(seed)
        gap = np.linalg.norm(np.subtract(setup.cube_xy, setup.target_xy))
        assert gap >= MIN_CUBE_TARGET_DISTANCE


def test_not_successful_at_start(task):
    task.reset(seed=0)
    assert not task.is_success()


def test_scripted_baseline_places_cube_on_target(task):
    task.reset(seed=0)
    ctrl = PandaController(task.model, task.data)
    assert scripted_pick_place(ctrl, task.cube_position(), task.target_position())
    assert task.is_success()


@pytest.fixture
def hard_task():
    model, data = load_panda_table()
    return PickPlaceTask(model, data, difficulty="hard")


def test_unknown_difficulty_rejected():
    model, data = load_panda_table()
    with pytest.raises(ValueError):
        PickPlaceTask(model, data, difficulty="impossible")


def test_hard_puts_three_separated_cubes_on_table(hard_task):
    for seed in range(10):
        hard_task.reset(seed)
        xy = [hard_task.data.body(f"{c}_cube").xpos[:2] for c in ("red", "blue", "yellow")]
        for i in range(3):
            assert hard_task.data.body(["red_cube", "blue_cube", "yellow_cube"][i]).xpos[2] > 0.7
            for j in range(i + 1, 3):
                assert np.linalg.norm(xy[i] - xy[j]) >= MIN_CUBE_CUBE_DISTANCE


def test_hard_varies_colour_and_rotation(hard_task):
    setups = [hard_task.reset(seed) for seed in range(20)]
    assert len({s.object_colour for s in setups}) == 3
    assert any(abs(s.cube_yaw) > 0.3 for s in setups)
    assert setups[0].instruction.startswith("put the ")


def test_cube_yaw_matches_setup(hard_task):
    setup = hard_task.reset(seed=5)
    assert hard_task.cube_yaw() == pytest.approx(setup.cube_yaw, abs=1e-3)


def test_scripted_baseline_handles_rotated_cube(hard_task):
    hard_task.reset(seed=0)  # cube rotated by about 39 degrees
    ctrl = PandaController(hard_task.model, hard_task.data)
    cube, target = hard_task.cube_position(), hard_task.target_position()
    assert scripted_pick_place(ctrl, cube, target, hard_task.cube_yaw())
    assert hard_task.is_success()
