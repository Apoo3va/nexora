"""The RL environment follows the Gymnasium API and can be solved through its interface."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from nexora.rl.env import MAX_LEAD_M, MAX_STEPS, PickPlaceEnv, scripted_env_policy  # noqa: E402
from nexora.sim.scenes import PANDA_XML  # noqa: E402

pytestmark = pytest.mark.skipif(not PANDA_XML.is_file(), reason="Panda assets missing")


def test_follows_gymnasium_api():
    from gymnasium.utils.env_checker import check_env

    env = PickPlaceEnv("easy")
    check_env(env, skip_render_check=True)
    obs, info = env.reset(options={"scene_seed": 3})
    assert obs.shape == (20,) and info["scene_seed"] == 3


def test_same_scene_seed_gives_same_scene():
    env = PickPlaceEnv("hard")
    first, _ = env.reset(options={"scene_seed": 7})
    second, _ = env.reset(options={"scene_seed": 7})
    assert np.allclose(first, second)


def test_command_never_runs_far_ahead_of_the_gripper():
    env = PickPlaceEnv("easy")
    obs, _ = env.reset(options={"scene_seed": 0})
    for _ in range(15):  # push straight down into the table
        obs, *_ = env.step(np.array([0.0, 0.0, -1.0, -1.0]))
    gripper, command = obs[0:3], obs[17:20]
    assert np.all(np.abs(command - gripper) <= MAX_LEAD_M + 1e-6)


@pytest.mark.parametrize("difficulty", ["easy", "hard"])
def test_hand_written_policy_solves_it_through_the_rl_interface(difficulty):
    env = PickPlaceEnv(difficulty)
    for seed in range(3):
        obs, _ = env.reset(options={"scene_seed": seed})
        phase: dict = {}
        for _ in range(MAX_STEPS):
            obs, reward, terminated, truncated, info = env.step(scripted_env_policy(obs, phase))
            if terminated or truncated:
                break
        assert info["is_success"], f"{difficulty} seed {seed} failed"
        assert terminated and reward > 5.0  # success ends the episode with the bonus
