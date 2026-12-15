"""Recorded demo actions must reproduce the demo when executed the way SmolVLA's are."""

import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.data.recorder import EpisodeRecorder
from nexora.policies.scripted import scripted_pick_place
from nexora.policies.smolvla import execute_action
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import PickPlaceTask

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


class ActionsOnlyRecorder(EpisodeRecorder):
    """Records state and actions but skips rendering, to keep the test fast."""

    def _image(self, camera: str) -> np.ndarray:
        return np.zeros((1, 1, 3), np.uint8)


@pytest.mark.parametrize("seed", [0, 5])  # seed 5 failed before smooth execution was added
def test_replayed_demo_actions_succeed(seed):
    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty="hard")

    task.reset(seed)
    recorder = ActionsOnlyRecorder(model, data, image_size=8)
    ctrl = PandaController(model, data, on_step=recorder.on_step)
    scripted_pick_place(ctrl, task.cube_position(), task.target_position(), task.cube_yaw())
    actions = np.stack(recorder.frames["action"])
    recorder.close()

    task.reset(seed)
    for action in actions:
        execute_action(model, data, action)
    for _ in range(20):  # 2 s for the cube to settle, holding the last action
        execute_action(model, data, actions[-1])
    assert task.is_success(), f"placement error {task.placement_error() * 1000:.1f} mm"
