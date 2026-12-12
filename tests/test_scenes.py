import mujoco
import pytest

from nexora.sim.scenes import load_scene

TABLE_TOP_Z = 0.75
CUBE_HALF_SIZE = 0.025


def test_unknown_scene_raises():
    with pytest.raises(FileNotFoundError):
        load_scene("does_not_exist")


def test_cube_falls_and_rests_on_table():
    model, data = load_scene("table_cube")
    for _ in range(1000):  # 1000 steps x 0.002 s = 2 seconds
        mujoco.mj_step(model, data)
    cube_z = data.body("red_cube").xpos[2]
    assert cube_z == pytest.approx(TABLE_TOP_Z + CUBE_HALF_SIZE, abs=0.005)
