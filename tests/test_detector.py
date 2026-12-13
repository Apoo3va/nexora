"""Tests that run the real pretrained model. Slow (downloads ~600 MB on first run).

Skipped unless the vision packages are installed AND NEXORA_MODEL_TESTS=1 is set:
    $env:NEXORA_MODEL_TESTS=1; pytest tests/test_detector.py      (PowerShell)
"""

import importlib.util
import os

import numpy as np
import pytest

from nexora.sim.scenes import PANDA_XML

pytestmark = pytest.mark.skipif(
    os.environ.get("NEXORA_MODEL_TESTS") != "1"
    or importlib.util.find_spec("transformers") is None
    or not PANDA_XML.is_file(),
    reason="model tests disabled: set NEXORA_MODEL_TESTS=1 and install .[vision]",
)


def test_detects_and_locates_cube_and_target():
    from nexora.perception.detector import OpenVocabDetector
    from nexora.perception.localize import locate_object
    from nexora.sim.camera import Camera
    from nexora.sim.scenes import load_panda_table
    from nexora.tasks.pick_place import TABLE_TOP_Z, PickPlaceTask

    model, data = load_panda_table()
    task = PickPlaceTask(model, data)
    task.reset(seed=7)
    camera = Camera(model, "front")
    rgb, depth = camera.render(data)
    camera_result = OpenVocabDetector().detect(rgb, ["a red cube", "a green square"])

    cube, target = camera_result["a red cube"], camera_result["a green square"]
    assert cube is not None and target is not None
    cube_xyz = locate_object(camera, data, depth, cube.box, TABLE_TOP_Z)
    target_xyz = locate_object(camera, data, depth, target.box, TABLE_TOP_Z, flat=True)
    camera.close()
    assert np.linalg.norm(cube_xyz[:2] - task.cube_position()[:2]) < 0.01
    assert np.linalg.norm(target_xyz[:2] - task.target_position()[:2]) < 0.01


def test_finds_requested_colour_among_distractors():
    """Hard scene where "a blue cube" and "a green square" used to compete for one box."""
    from nexora.perception.detector import OpenVocabDetector
    from nexora.perception.localize import locate_object
    from nexora.sim.camera import Camera
    from nexora.sim.scenes import load_panda_table
    from nexora.tasks.pick_place import TABLE_TOP_Z, PickPlaceTask

    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty="hard")
    setup = task.reset(seed=6)
    camera = Camera(model, "front")
    rgb, depth = camera.render(data)
    query = f"a {setup.object_colour} cube"
    found = OpenVocabDetector().detect(rgb, [query, "a green square"])
    cube_xyz = locate_object(camera, data, depth, found[query].box, TABLE_TOP_Z)
    target_xyz = locate_object(
        camera, data, depth, found["a green square"].box, TABLE_TOP_Z, flat=True
    )
    camera.close()
    assert np.linalg.norm(cube_xyz[:2] - task.cube_position()[:2]) < 0.01
    assert np.linalg.norm(target_xyz[:2] - task.target_position()[:2]) < 0.01
