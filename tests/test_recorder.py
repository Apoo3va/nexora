import json

import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.data.recorder import EpisodeRecorder
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.tasks.pick_place import PickPlaceTask

pytestmark = pytest.mark.skipif(
    not PANDA_XML.is_file(), reason="Panda assets missing: run scripts/download_assets.py"
)


def test_records_and_saves_an_episode(tmp_path):
    model, data = load_panda_table()
    task = PickPlaceTask(model, data, difficulty="hard")
    setup = task.reset(seed=2000)
    recorder = EpisodeRecorder(model, data, fps=10, image_size=64)
    ctrl = PandaController(model, data, on_step=recorder.on_step)
    ctrl.move_to(task.cube_position() + np.array([0.0, 0.0, 0.1]), duration_s=1.0, settle_s=0.0)
    n = recorder.save(tmp_path / "episode_0000", {"instruction": setup.instruction})
    recorder.close()

    assert n == 10  # 1 second at 10 frames per second
    saved = np.load(tmp_path / "episode_0000.npz")
    assert saved["front"].shape == (10, 64, 64, 3) and saved["front"].dtype == np.uint8
    assert saved["wrist"].shape == (10, 64, 64, 3)
    assert saved["state"].shape == (10, 8) and saved["action"].shape == (10, 8)
    assert saved["state"][0, 7] == pytest.approx(0.08, abs=0.005)  # gripper starts open
    assert not np.allclose(saved["state"][0], saved["state"][-1])  # the arm moved
    meta = json.loads((tmp_path / "episode_0000.json").read_text())
    assert meta["instruction"].startswith("put the ") and meta["num_frames"] == 10
