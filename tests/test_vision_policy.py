"""Tests the vision pick-and-place pipeline with a fake detector (no AI model, runs in CI).

The fake detector returns exact boxes, so this checks everything after detection:
3D localization, grasping and placing.
"""

import itertools

import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.perception.detector import Detection
from nexora.policies.vision import vision_pick_place
from nexora.sim.camera import Camera
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import CUBE_HALF_SIZE, TABLE_TOP_Z, PickPlaceTask

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


class FakeDetector:
    """Returns the true box of the cube to move and the target, or nothing if `blind` is set."""

    def __init__(self, task, camera, blind=False):
        self.task, self.camera, self.blind = task, camera, blind

    def _box(self, corners):
        px = np.array([self.camera.world_to_pixel(self.task.data, c) for c in corners])
        return (*px.min(axis=0), *px.max(axis=0))

    def detect(self, rgb, queries):
        if self.blind:
            return {q: None for q in queries}
        h, yaw = CUBE_HALF_SIZE, self.task.cube_yaw()
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        cube = [
            self.task.cube_position() + rot @ (np.array(s) * h)
            for s in itertools.product([-1, 1], repeat=3)
        ]
        half = self.task.model.site("target").size[0]
        t = self.task.target_position()
        target = [t + np.array([sx * half, sy * half, 0.0]) for sx in (-1, 1) for sy in (-1, 1)]
        return {
            queries[0]: Detection(queries[0], 0.9, self._box(cube)),
            queries[1]: Detection(queries[1], 0.9, self._box(target)),
        }


@pytest.fixture(params=["easy", "hard"])
def setup(request):
    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty=request.param)
    camera = Camera(model, "front")
    yield task, camera
    camera.close()


def run(task, camera, detector):
    ctrl = PandaController(task.model, task.data)
    return vision_pick_place(
        ctrl,
        task.data,
        camera,
        detector,
        f"a {task.object_colour} cube",
        "a green square",
        table_z=TABLE_TOP_Z,
        grasp_depth=CUBE_HALF_SIZE,
    )


@pytest.mark.parametrize("seed", [0, 7])
def test_vision_pipeline_succeeds_with_correct_boxes(setup, seed):
    task, camera = setup
    task.reset(seed)
    result = run(task, camera, FakeDetector(task, camera))
    assert result.found_object and result.found_target and result.executed
    assert task.is_success()


def test_does_not_move_when_nothing_is_detected(setup):
    task, camera = setup
    task.reset(0)
    cube_before = task.cube_position()
    result = run(task, camera, FakeDetector(task, camera, blind=True))
    assert not result.found_object and not result.executed
    assert np.allclose(task.cube_position(), cube_before, atol=1e-3)
