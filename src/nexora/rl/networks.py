"""Network input layer for the RL policies: scales observations to a range networks learn from."""

import gymnasium as gym
import torch as th
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from nexora.rl.env import OBS_CENTER, OBS_SCALE


class ScaledObservation(BaseFeaturesExtractor):
    """(observation - OBS_CENTER) / OBS_SCALE, with fixed constants saved inside the model."""

    def __init__(self, observation_space: gym.spaces.Box):
        super().__init__(observation_space, observation_space.shape[0])
        self.register_buffer("center", th.as_tensor(OBS_CENTER))
        self.register_buffer("scale", th.as_tensor(OBS_SCALE))

    def forward(self, observations: th.Tensor) -> th.Tensor:
        return (observations - self.center) / self.scale
