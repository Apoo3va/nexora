"""RGB-D camera rendering and pixel <-> world conversions for a fixed MuJoCo camera.

Conventions: image row 0 is the top of the image; u = column, v = row (pixels).
Depth images are in metres, measured along the camera's viewing axis.
"""

import mujoco
import numpy as np


class Camera:
    def __init__(self, model: mujoco.MjModel, name: str, width: int = 640, height: int = 480):
        self.model = model
        self.name = name
        self.width = width
        self.height = height
        self._cam_id = model.camera(name).id
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        fovy = np.deg2rad(model.cam_fovy[self._cam_id])
        self.focal = (height / 2) / np.tan(fovy / 2)  # pixels (square pixels)
        self.cx = width / 2
        self.cy = height / 2

    def render(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """Return (rgb uint8 HxWx3, depth float32 HxW in metres)."""
        self._renderer.update_scene(data, camera=self._cam_id)
        rgb = self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(data, camera=self._cam_id)
        depth = self._renderer.render().copy()
        self._renderer.disable_depth_rendering()
        return rgb, depth

    def _pose(self, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        return data.cam_xpos[self._cam_id].copy(), data.cam_xmat[self._cam_id].reshape(3, 3)

    def world_to_pixel(self, data: mujoco.MjData, point: np.ndarray) -> tuple[float, float]:
        """Project a world point (metres) to pixel coordinates (u, v)."""
        pos, rot = self._pose(data)
        p = rot.T @ (np.asarray(point) - pos)  # camera frame: x right, y up, looks along -z
        u = self.cx + self.focal * p[0] / -p[2]
        v = self.cy - self.focal * p[1] / -p[2]
        return float(u), float(v)

    def pixel_to_world(self, data: mujoco.MjData, u: float, v: float, depth: float) -> np.ndarray:
        """Back-project pixel (u, v) with depth (metres) to a world point (metres)."""
        pos, rot = self._pose(data)
        p = np.array(
            [(u - self.cx) * depth / self.focal, -(v - self.cy) * depth / self.focal, -depth]
        )
        return pos + rot @ p

    def close(self) -> None:
        self._renderer.close()
