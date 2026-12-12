"""Tests for 3D localization using exact boxes (no AI model needed, runs in CI)."""

import itertools

import numpy as np
import pytest

from nexora.perception.localize import locate_object
from nexora.sim.camera import Camera
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, TABLE_TOP_Z, PickPlaceTask

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


def exact_box(camera, data, corners):
    pixels = np.array([camera.world_to_pixel(data, c) for c in corners])
    return (*pixels.min(axis=0), *pixels.max(axis=0))


@pytest.fixture
def scene():
    model, data = load_panda_table()
    task = PickPlaceTask(model, data)
    camera = Camera(model, "front")
    yield task, data, camera
    camera.close()


@pytest.mark.parametrize("seed", [0, 7, 13])
def test_locates_cube_top_centre(scene, seed):
    task, data, camera = scene
    task.reset(seed)
    _, depth = camera.render(data)
    h = CUBE_HALF_SIZE
    corners = [task.cube_position() + np.array(s) * h for s in itertools.product([-1, 1], repeat=3)]
    estimate = locate_object(camera, data, depth, exact_box(camera, data, corners), TABLE_TOP_Z)
    assert np.linalg.norm(estimate[:2] - task.cube_position()[:2]) < 0.006
    assert estimate[2] == pytest.approx(task.cube_position()[2] + h, abs=0.005)


@pytest.mark.parametrize("seed", [0, 7, 13])
def test_locates_flat_target(scene, seed):
    task, data, camera = scene
    task.reset(seed)
    _, depth = camera.render(data)
    half = task.model.site("target").size[0]
    centre = task.target_position()
    corners = [centre + np.array([sx * half, sy * half, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
    estimate = locate_object(camera, data, depth, exact_box(camera, data, corners), TABLE_TOP_Z)
    assert np.linalg.norm(estimate[:2] - centre[:2]) < 0.006
