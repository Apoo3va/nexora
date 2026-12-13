"""Run a fine-tuned SmolVLA policy (end-to-end vision-language-action model) in the simulator.

Needs LeRobot: pip install "lerobot[smolvla,dataset,training]" (done on Google Colab).
The policy sees the same two cameras and robot state that were recorded in the demonstrations,
plus the text instruction, and outputs joint targets and a gripper command directly.
"""

import mujoco
import numpy as np

from nexora.control.panda import GRIPPER_ACTUATOR, GRIPPER_OPEN
from nexora.data.recorder import EpisodeRecorder


class SmolVLAController:
    def __init__(
        self,
        checkpoint: str,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        device: str | None = None,
        actions_per_plan: int = 10,
    ) -> None:
        """actions_per_plan: how many of each predicted 50-action chunk to execute before
        looking again (10 actions = 1 second). Smaller reacts faster but runs the model more."""
        import torch
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).to(self.device).eval()
        self.policy.config.n_action_steps = actions_per_plan
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config,
            pretrained_path=checkpoint,
            preprocessor_overrides={"device_processor": {"device": self.device}},
        )
        self.model = model
        self.data = data
        # Same cameras, image size and state layout as the recorded demonstrations.
        self.sensors = EpisodeRecorder(model, data, fps=10, image_size=256)

    def reset(self) -> None:
        self.policy.reset()  # clears the queue of planned actions

    def _observation(self, instruction: str) -> dict:
        def image(camera: str):
            rgb = self.sensors._image(camera)
            return self._torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        return {
            "observation.images.front": image("front"),
            "observation.images.wrist": image("panda/wrist"),
            "observation.state": self._torch.from_numpy(self.sensors.state()),
            "task": instruction,
        }

    def act(self, instruction: str) -> np.ndarray:
        """Compute and apply one action. Returns it (7 joint targets + gripper command)."""
        batch = self.preprocess(self._observation(instruction))
        with self._torch.inference_mode():
            action = self.policy.select_action(batch)
        action = self.postprocess(action).squeeze(0).cpu().numpy()
        self.data.ctrl[:7] = action[:7]
        closed = action[7] > 0.5
        self.data.ctrl[GRIPPER_ACTUATOR] = 0.0 if closed else GRIPPER_OPEN
        return action

    def run_episode(self, instruction: str, max_seconds: float = 20.0, on_step=None) -> int:
        """Run the policy at 10 Hz for up to max_seconds. Returns the number of actions taken."""
        self.reset()
        steps_per_action = round(0.1 / self.model.opt.timestep)
        n = int(max_seconds * 10)
        for _ in range(n):
            self.act(instruction)
            for _ in range(steps_per_action):
                mujoco.mj_step(self.model, self.data)
                if on_step is not None:
                    on_step()
        return n

    def close(self) -> None:
        self.sensors.close()
