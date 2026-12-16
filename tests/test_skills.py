"""Skills (reach, grasp, place), their checks, and the two-step stacking task."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from nexora.control.panda import PandaController
from nexora.sim.scenes import PANDA_XML, load_panda_table
from nexora.skills import STRATEGIES, Perception, Skills, stack
from nexora.tasks.pick_place import PickPlaceTask
from nexora.tasks.stack import StackTask

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not PANDA_XML.is_file(), reason="Panda assets missing")


@pytest.fixture(scope="module")
def scene():
    return load_panda_table()


def make_skills(model, data, perception=None):
    return Skills(PandaController(model, data), perception or Perception(data))


def test_stack_uses_the_hard_layout(scene):
    model, data = scene
    stack_task, hard = StackTask(model, data), PickPlaceTask(model, data, "hard")
    for seed in range(5):
        setup = stack_task.reset(seed)
        positions = {c: stack_task.position(c) for c in ("red", "blue", "yellow")}
        hard_setup = hard.reset(seed)
        assert setup.base_colour == hard_setup.object_colour
        assert setup.top_colour != setup.base_colour
        assert setup.target_xy == hard_setup.target_xy
        for colour, position in positions.items():
            np.testing.assert_allclose(position, hard.data.body(f"{colour}_cube").xpos)
        assert stack_task.reset(seed) == setup  # deterministic


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_strategy_stacks_without_noise(scene, strategy):
    model, data = scene
    task = StackTask(model, data)
    for seed in range(2):
        setup = task.reset(seed)
        assert not task.is_success()
        result = stack(make_skills(model, data), setup.base_colour, setup.top_colour, strategy)
        assert result.ok, result.reason
        assert task.is_success(), f"seed {seed}"


class OffsetPerception(Perception):
    """Sees every cube 6 cm away from where it is."""

    def cube(self, colour):
        position, yaw = super().cube(colour)
        return position + np.array([0.0, 0.06, 0.0]), yaw


def test_grasp_notices_a_miss_and_place_refuses_an_empty_hand(scene):
    model, data = scene
    task = StackTask(model, data)
    setup = task.reset(0)
    skills = make_skills(model, data, OffsetPerception(data))
    result = skills.grasp(setup.base_colour)
    assert not result.ok and result.reason == "missed the cube"
    assert not skills.holding()
    result = skills.place(task.target_position()[:2], 0.75)
    assert not result.ok and result.reason == "nothing in the hand"


def test_retries_are_bounded(scene):
    model, data = scene
    task = StackTask(model, data)
    setup = task.reset(0)
    skills = make_skills(model, data, OffsetPerception(data))
    result = stack(skills, setup.base_colour, setup.top_colour, "checked_retry")
    assert not result.ok and result.reason.startswith("base:")


def test_perception_noise_is_horizontal_and_seeded(scene):
    model, data = scene
    StackTask(model, data).reset(0)
    exact, _ = Perception(data).cube("red")
    a = [Perception(data, 0.01, np.random.default_rng(1)).cube("red")[0] for _ in range(2)]
    assert np.allclose(a[0], a[1])
    assert not np.allclose(a[0][:2], exact[:2])
    assert a[0][2] == exact[2]


def test_unknown_strategy_rejected(scene):
    model, data = scene
    with pytest.raises(ValueError):
        stack(make_skills(model, data), "red", "blue", "hope")


def test_ablation_script_writes_a_report(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_stack.py"), "--episodes", "1"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    report = json.loads((tmp_path / "runs" / "stack_ablation.json").read_text())
    assert len(report["results"]) == len(STRATEGIES) * len(report["noise_cm"])
    no_noise = [r for r in report["results"] if r["noise_cm"] == 0]
    assert all(r["successes"] == 1 for r in no_noise)
