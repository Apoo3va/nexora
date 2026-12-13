"""Tests for 3D localization using exact boxes (no AI model needed, runs in CI)."""

import itertools

import numpy as np
import pytest

from nexora.perception.localize import estimate_yaw, locate_object, top_face_points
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
    estimate = locate_object(
        camera, data, depth, exact_box(camera, data, corners), TABLE_TOP_Z, flat=True
    )
    assert np.linalg.norm(estimate[:2] - centre[:2]) < 0.006


@pytest.mark.parametrize("seed", [0, 3, 16])
def test_estimates_cube_rotation(scene, seed):
    _, data, camera = scene
    task = PickPlaceTask(camera.model, data, difficulty="hard")
    task.reset(seed)
    _, depth = camera.render(data)
    h, yaw = CUBE_HALF_SIZE, task.cube_yaw()
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    corners = [
        task.cube_position() + rot @ (np.array(s) * h) for s in itertools.product([-1, 1], repeat=3)
    ]
    box = exact_box(camera, data, corners)
    estimate = estimate_yaw(top_face_points(camera, data, depth, box, TABLE_TOP_Z))
    error = (np.degrees(estimate - yaw) + 45) % 90 - 45  # a cube repeats every 90 degrees
    assert abs(error) < 2.0


def test_flat_target_ignores_cube_inside_its_box(scene):
    """Regression: a cube next to the target used to be mistaken for the target (seed 39)."""
    _, data, camera = scene
    task = PickPlaceTask(camera.model, data, difficulty="hard")
    task.reset(39)
    _, depth = camera.render(data)
    half = task.model.site("target").size[0]
    centre = task.target_position()
    corners = [centre + np.array([sx * half, sy * half, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
    x0, y0, x1, y1 = exact_box(camera, data, corners)
    box = (x0 - 4, y0 - 4, x1 + 4, y1 + 4)  # slightly loose, like a real detection
    as_solid = locate_object(camera, data, depth, box, TABLE_TOP_Z)
    as_flat = locate_object(camera, data, depth, box, TABLE_TOP_Z, flat=True)
    assert np.linalg.norm(as_solid[:2] - centre[:2]) > 0.05  # the neighbour cube fools it
    assert np.linalg.norm(as_flat[:2] - centre[:2]) < 0.008
