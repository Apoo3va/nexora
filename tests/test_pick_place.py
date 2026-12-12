import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import MIN_CUBE_TARGET_DISTANCE, PickPlaceTask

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
