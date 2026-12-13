"""Record demonstrations: camera images, robot state and actions at a fixed rate.

Each episode is saved as one compressed .npz file plus a small .json with its metadata:
    front   uint8  (T, H, W, 3)  fixed front camera
    wrist   uint8  (T, H, W, 3)  camera on the robot's hand
    state   float32 (T, 8)       7 arm joint angles (rad) + gripper opening (m)
    action  float32 (T, 8)       7 arm joint targets (rad) + gripper command (0 open, 1 closed)
"""

import json
from pathlib import Path

import mujoco
import numpy as np

from nexora.control.panda import ARM_JOINTS, GRIPPER_ACTUATOR, GRIPPER_OPEN

FINGER_JOINTS = ["panda/finger_joint1", "panda/finger_joint2"]


class EpisodeRecorder:
    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        fps: int = 10,
        image_size: int = 256,
    ) -> None:
        self.model = model
        self.data = data
        self.fps = fps
        self.steps_per_frame = round(1 / (fps * model.opt.timestep))
        self._renderer = mujoco.Renderer(model, height=image_size, width=image_size)
        self._arm = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self._fingers = np.array([model.joint(j).qposadr[0] for j in FINGER_JOINTS])
        self._step = 0
        self.frames: dict[str, list] = {"front": [], "wrist": [], "state": [], "action": []}

    def _image(self, camera: str) -> np.ndarray:
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def state(self) -> np.ndarray:
        arm = self.data.qpos[self._arm]
        gripper = self.data.qpos[self._fingers].sum()  # distance between fingers (m)
        return np.append(arm, gripper).astype(np.float32)

    def action(self) -> np.ndarray:
        arm_targets = self.data.ctrl[:7]
        closed = 1.0 - self.data.ctrl[GRIPPER_ACTUATOR] / GRIPPER_OPEN
        return np.append(arm_targets, closed).astype(np.float32)

    def on_step(self) -> None:
        """Call after every physics step; records a frame every 1/fps seconds."""
        if self._step % self.steps_per_frame == 0:
            self.frames["front"].append(self._image("front"))
            self.frames["wrist"].append(self._image("panda/wrist"))
            self.frames["state"].append(self.state())
            self.frames["action"].append(self.action())
        self._step += 1

    def save(self, path: Path, metadata: dict) -> int:
        """Save the episode to <path>.npz and <path>.json. Returns the number of frames."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.stack(v) for k, v in self.frames.items()}
        np.savez_compressed(path.with_suffix(".npz"), **arrays)
        metadata = {**metadata, "fps": self.fps, "num_frames": len(self.frames["state"])}
        path.with_suffix(".json").write_text(json.dumps(metadata, indent=2))
        return metadata["num_frames"]

    def close(self) -> None:
        self._renderer.close()
