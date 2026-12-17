"""Reward shaping, input scaling and the demonstration-guided SAC (DemoSAC)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gymnasium")
pytest.importorskip("stable_baselines3")

from nexora.rl.env import (  # noqa: E402
    GAMMA,
    MAX_STEPS,
    OBS_CENTER,
    OBS_SCALE,
    SUCCESS_BONUS,
    PickPlaceEnv,
    scripted_env_policy,
)
from nexora.sim.scenes import PANDA_XML  # noqa: E402

pytestmark = pytest.mark.skipif(not PANDA_XML.is_file(), reason="Panda assets missing")
ROOT = Path(__file__).resolve().parents[1]


def hand_episode(env, seed, hold_instead_of_release=False):
    """Run the hand-written controller. With hold_instead_of_release, it carries the cube onto
    the target but then keeps gripping until the episode times out. Returns rewards, potentials,
    stages and the final info."""
    obs, _ = env.reset(options={"scene_seed": seed})
    phase: dict = {}
    rewards, potentials, stages = [], [env._phi], []
    for _ in range(MAX_STEPS):
        action = scripted_env_policy(obs, phase)
        if hold_instead_of_release and phase["stage"] == "release":
            action = np.array([0.0, 0.0, 0.0, 1.0])
        stages.append(phase["stage"])
        obs, reward, terminated, truncated, info = env.step(action)
        rewards.append(reward)
        potentials.append(env._phi)
        if terminated or truncated:
            break
    return rewards, potentials, stages, info


def test_progress_never_drops_on_the_way_to_success():
    env = PickPlaceEnv("easy")
    for seed in range(3):
        _, potentials, stages, info = hand_episode(env, seed)
        assert info["is_success"]
        before_release = [p for p, s in zip(potentials[1:], stages, strict=True) if s != "release"]
        drops = np.diff(before_release)
        # Small dips (< 0.1 of 3) come from the gripper being a few mm off the cube's centre.
        # The earlier, buggy version dropped by about 2 when the cube was lowered.
        assert drops.min() > -0.1, f"seed {seed}: progress dropped by {-drops.min():.3f}"


def test_finishing_beats_hovering():
    """The reward-hacking bug: holding the cube over the target must not pay."""
    env = PickPlaceEnv("easy")
    finish, _, stages, info = hand_episode(env, 0)
    assert info["is_success"]
    hold, _, hold_stages, hold_info = hand_episode(env, 0, hold_instead_of_release=True)
    assert not hold_info["is_success"] and len(hold) == MAX_STEPS
    held = [r for r, s in zip(hold, hold_stages, strict=True) if s == "release"]
    assert sum(held) < 0  # waiting costs a little every step (GAMMA < 1), it never pays
    discounted = lambda rs: sum(r * GAMMA**t for t, r in enumerate(rs))  # noqa: E731
    # The bonus arrives after ~90 steps, so discounting shrinks it to ~0.4 of SUCCESS_BONUS.
    assert discounted(finish) > discounted(hold) + 0.2 * SUCCESS_BONUS


def test_scaled_observations_are_in_a_sensible_range():
    env = PickPlaceEnv("hard")
    for seed in range(3):
        obs, _ = env.reset(options={"scene_seed": seed})
        scaled = (obs - OBS_CENTER) / OBS_SCALE
        assert np.all(np.abs(scaled) < 5), scaled


def test_demo_buffer_mixes_demonstrations_into_every_batch():
    from nexora.rl.demo_sac import DemoSAC

    env = PickPlaceEnv("easy")
    model = DemoSAC("MlpPolicy", env, device="cpu", buffer_size=1000, learning_starts=0)
    obs, _ = env.reset(options={"scene_seed": 0})
    own = [(obs, obs, np.zeros(4), 0.0, False)] * 50
    demos = [(obs, obs, np.ones(4), 99.0, False)] * 50  # reward 99 marks a demonstration
    for o, n, a, r, d in own:
        model.replay_buffer.add(o[None], n[None], a[None], np.array([r]), np.array([d]), [{}])
    model.set_demos(demos)
    batch = model.replay_buffer.sample(64)
    assert int((batch.rewards == 99.0).sum()) == 32


def test_demo_sac_training_writes_reports(tmp_path):
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_rl.py"),
            *["--method", "demo_sac", "--demos", "2", "--steps", "600", "--eval-every", "600"],
            *["--test-scenes", "2", "--validation-scenes", "2", "--name", "smoke"],
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    out = tmp_path / "runs" / "rl_smoke"
    for name in ("model.zip", "best_model.zip", "bc_model.zip", "curve.json"):
        assert (out / name).is_file(), name
    from nexora.core.schemas import EvaluationReport

    for report in ("rl_smoke_easy_seed1000.json", "bc_smoke_easy_seed1000.json"):
        loaded = EvaluationReport.load(out / report)
        assert loaded.episodes == 2 and [r.seed for r in loaded.results] == [1000, 1001]
    curve = json.loads((out / "curve.json").read_text())
    assert [p["steps"] for p in curve["curve"]] == [0, 600]
    assert curve["validation_seeds"] == [500, 501]
