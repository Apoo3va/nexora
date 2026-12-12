import mujoco
import numpy as np
import pytest

from nexora.sim.scenes import PANDA_XML, load_panda_table

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)

PANDA_JOINTS = [f"panda/joint{i}" for i in range(1, 8)]


def test_panda_scene_loads_with_robot_and_cube():
    model, _ = load_panda_table()
    assert model.nu == 8  # 7 arm joints + 1 gripper
    assert model.body("red_cube").id >= 0
    assert model.body("panda/link0").id >= 0


def test_panda_holds_home_pose_and_cube_stays_on_table():
    model, data = load_panda_table()
    home = np.array([data.joint(j).qpos[0] for j in PANDA_JOINTS])
    for _ in range(1000):  # 2 seconds
        mujoco.mj_step(model, data)
    after = np.array([data.joint(j).qpos[0] for j in PANDA_JOINTS])
    assert np.allclose(after, home, atol=0.05)
    assert data.body("red_cube").xpos[2] == pytest.approx(0.775, abs=0.005)
