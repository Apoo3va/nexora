import numpy as np
import pytest

from nexora.control.panda import ARM_JOINTS, PandaController
from nexora.sim.scenes import PANDA_XML, load_panda_table

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


@pytest.fixture
def setup():
    model, data = load_panda_table()
    return model, data, PandaController(model, data)


def test_gripper_reaches_point_above_cube(setup):
    model, data, ctrl = setup
    ctrl.step(500)  # let the cube land
    target = data.body("red_cube").xpos + np.array([0.0, 0.0, 0.10])
    assert ctrl.move_to(target)
    assert np.linalg.norm(ctrl.gripper_position() - target) < 0.01


def test_joints_stay_within_limits(setup):
    model, data, ctrl = setup
    ctrl.move_to(np.array([0.1, 0.2, 0.95]))
    for j in ARM_JOINTS:
        lo, hi = model.joint(j).range
        q = data.joint(j).qpos[0]
        assert lo - 1e-3 <= q <= hi + 1e-3


def test_unreachable_target_returns_false(setup):
    _, _, ctrl = setup
    assert ctrl.move_to(np.array([3.0, 0.0, 0.9])) is False


def test_scripted_grasp_lifts_cube(setup):
    model, data, ctrl = setup
    ctrl.step(500)
    cube = data.body("red_cube").xpos.copy()
    ctrl.move_to(cube + np.array([0.0, 0.0, 0.10]))
    ctrl.move_to(cube)
    ctrl.set_gripper(closed=True, duration_s=1.0)
    ctrl.move_to(cube + np.array([0.0, 0.0, 0.15]))
    assert data.body("red_cube").xpos[2] - cube[2] > 0.10
