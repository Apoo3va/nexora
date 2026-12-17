"""SAC that learns from demonstrations as well as from its own attempts.

Only copying demonstrations into SAC's replay memory uses them weakly: after a few hundred
thousand steps they are about 1% of what it trains on. `DemoSAC` uses them in three standard
ways (as in Nair et al. 2018, "Overcoming exploration in reinforcement learning with
demonstrations", and Ball et al. 2023, "RLPD"):

1. Warm start: before RL, the policy imitates the demonstrations (behaviour cloning), and for
   the first `critic_warmup` updates only the critic learns, so a still-random critic cannot
   undo what the policy imitated.
2. Half and half: every training batch is `demo_fraction` demonstrations, the rest its own
   experience, however much of that there is.
3. Imitation term: after each SAC update, one extra policy update pulls the policy towards the
   demonstrated action. With `q_filter`, only on states where the critic rates that action
   higher than the policy's own, so RL is free to improve on the demonstrations where it can.
"""

from __future__ import annotations

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer

ACTION_CLIP = 0.97  # demonstrated actions sit on the +-1 limits; tanh cannot reach them exactly


class DemoReplayBuffer(ReplayBuffer):
    """Replay memory that mixes a fixed set of demonstrations into every batch."""

    demo_fraction = 0.5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.demos: ReplayBuffer | None = None

    def set_demos(self, transitions: list) -> None:
        """transitions: (obs, next_obs, action, reward, terminated) tuples."""
        demos = ReplayBuffer(
            len(transitions), self.observation_space, self.action_space, device=self.device
        )
        for obs, next_obs, action, reward, terminated in transitions:
            demos.add(
                obs[None],
                next_obs[None],
                np.asarray(action, dtype=np.float32)[None],
                np.array([reward]),
                np.array([terminated]),
                [{}],
            )
        self.demos = demos

    def sample(self, batch_size: int, env=None):
        if self.demos is None or self.size() == 0:
            return super().sample(batch_size, env)
        n_demo = int(round(batch_size * self.demo_fraction))
        own = super().sample(batch_size - n_demo, env)
        demo = self.demos.sample(n_demo, env)
        return type(own)(
            *[a if a is None else th.cat([a, b]) for a, b in zip(own, demo, strict=True)]
        )


class DemoSAC(SAC):
    """SAC with a behaviour-cloning warm start and Q-filtered imitation of demonstrations.

    Call `set_demos(transitions)` and `pretrain(epochs)` before `learn()`. `actor_lr` lets the
    policy learn more slowly than the critic; with the defaults of SAC (both 3e-4) the critic's
    early mistakes undid the imitation within a few thousand steps in trials.
    """

    def __init__(
        self,
        *args,
        bc_weight: float = 1.0,
        q_filter: bool = True,
        critic_warmup: int = 5_000,
        actor_lr: float | None = None,
        bc_lr: float = 3e-4,
        **kwargs,
    ):
        kwargs.setdefault("replay_buffer_class", DemoReplayBuffer)
        super().__init__(*args, **kwargs)
        self.bc_weight = bc_weight
        self.q_filter = q_filter
        self.critic_warmup = critic_warmup
        self.actor_lr = actor_lr  # slower than the critic, so the critic cannot drag it off
        self.bc_lr = bc_lr
        self.bc_optimizer: th.optim.Optimizer | None = None  # created when first needed
        self._demo_obs: th.Tensor | None = None
        self._demo_actions: th.Tensor | None = None

    def _excluded_save_params(self) -> list[str]:
        # Demonstrations and the imitation optimizer are training-time only: keep model files
        # small and loadable.
        return [*super()._excluded_save_params(), "bc_optimizer", "_demo_obs", "_demo_actions"]

    def set_demos(self, transitions: list) -> None:
        self.replay_buffer.set_demos(transitions)
        self._demo_obs = th.as_tensor(np.array([t[0] for t in transitions]), dtype=th.float32)
        actions = np.clip(np.array([t[2] for t in transitions]), -ACTION_CLIP, ACTION_CLIP)
        self._demo_actions = th.as_tensor(actions, dtype=th.float32)

    def pretrain(self, epochs: int = 200, batch_size: int = 256, lr: float = 1e-3) -> float:
        """Behaviour cloning: make the demonstrated actions likely under the policy, both its
        mean action and its spread (so exploration starts near the demonstrations)."""
        optimizer = th.optim.Adam(self.actor.parameters(), lr=lr)
        n = len(self._demo_obs)
        loss = th.tensor(0.0)
        for _ in range(epochs):
            order = th.randperm(n)
            for i in range(0, n, batch_size):
                idx = order[i : i + batch_size]
                obs, demo_actions = self._demo_obs[idx], self._demo_actions[idx]
                mean, log_std, kwargs = self.actor.get_action_dist_params(obs)
                dist = self.actor.action_dist.proba_distribution(mean, log_std, **kwargs)
                nll = -dist.log_prob(demo_actions).mean()
                mse = F.mse_loss(th.tanh(mean), demo_actions)
                loss = mse + 0.01 * nll
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        return mse.item()

    def _update_learning_rate(self, optimizers) -> None:
        super()._update_learning_rate(optimizers)
        if self.actor_lr is not None:
            for group in self.actor.optimizer.param_groups:
                group["lr"] = self.actor_lr

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        for _ in range(gradient_steps):
            if self._n_updates < self.critic_warmup:  # critic learns, the policy is kept
                kept = [p.detach().clone() for p in self.actor.parameters()]
                super().train(1, batch_size)
                with th.no_grad():
                    for p, k in zip(self.actor.parameters(), kept, strict=True):
                        p.copy_(k)
                continue
            super().train(1, batch_size)
            if self.bc_weight > 0 and self._demo_obs is not None:
                self._imitation_step(batch_size)

    def _imitation_step(self, batch_size: int) -> None:
        idx = th.randint(len(self._demo_obs), (batch_size,))
        obs, demo_actions = self._demo_obs[idx], self._demo_actions[idx]
        actions = self.actor(obs, deterministic=True)
        better = th.ones(len(obs))
        if self.q_filter:  # imitate only where the demonstration looks better to the critic
            with th.no_grad():
                q_demo = th.min(th.cat(self.critic(obs, demo_actions), dim=1), dim=1).values
                q_policy = th.min(th.cat(self.critic(obs, actions), dim=1), dim=1).values
                better = (q_demo > q_policy).float()
        loss = self.bc_weight * (better * ((actions - demo_actions) ** 2).sum(dim=1)).mean()
        if self.bc_optimizer is None:
            self.bc_optimizer = th.optim.Adam(self.actor.parameters(), lr=self.bc_lr)
        self.bc_optimizer.zero_grad()
        loss.backward()
        self.bc_optimizer.step()
