import numpy as np
import pytest

from nexora.sim.camera import Camera
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, PickPlaceTask

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


@pytest.fixture
def scene():
    model, data = load_panda_table()
    task = PickPlaceTask(model, data)
    task.reset(seed=7)
    camera = Camera(model, "front")
    yield task, data, camera
    camera.close()


def test_render_shapes_and_types(scene):
    _, data, camera = scene
    rgb, depth = camera.render(data)
    assert rgb.shape == (480, 640, 3) and rgb.dtype == np.uint8
    assert depth.shape == (480, 640)
    assert depth.min() > 0.3  # nothing closer than 30 cm to the camera
    assert 0.8 < np.median(depth) < 3.0  # most pixels see the table or floor


def test_cube_appears_red_where_projected(scene):
    task, data, camera = scene
    rgb, _ = camera.render(data)
    u, v = camera.world_to_pixel(data, task.cube_position())
    r, g, b = rgb[int(v), int(u)].astype(int)
    assert r > 150 and g < 80 and b < 80


def test_pixel_to_world_recovers_cube_top(scene):
    task, data, camera = scene
    _, depth = camera.render(data)
    top = task.cube_position() + np.array([0.0, 0.0, CUBE_HALF_SIZE])
    u, v = camera.world_to_pixel(data, top)
    point = camera.pixel_to_world(data, u, v, depth[int(v), int(u)])
    assert np.linalg.norm(point - top) < 0.01
