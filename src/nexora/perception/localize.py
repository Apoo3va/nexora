"""Turn a 2D bounding box plus a depth image into a 3D position on the table."""

import mujoco
import numpy as np

from nexora.sim.camera import Camera

RAISED_MARGIN = 0.005  # metres above the table for a pixel to count as "on top of" it
MIN_RAISED_PIXELS = 10
TOP_FACE_BAND = 0.005  # metres below the highest points that still count as the top face


def box_points(
    camera: Camera, data: mujoco.MjData, depth: np.ndarray, box: tuple[float, ...]
) -> np.ndarray:
    """Back-project every pixel inside the box to 3D world points (N x 3, metres)."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, camera.width - 1), min(y1, camera.height - 1)
    points = [
        camera.pixel_to_world(data, u + 0.5, v + 0.5, depth[v, u])
        for v in range(y0, y1 + 1)
        for u in range(x0, x1 + 1)
    ]
    return np.array(points)


def locate_object(
    camera: Camera,
    data: mujoco.MjData,
    depth: np.ndarray,
    box: tuple[float, ...],
    table_z: float,
) -> np.ndarray:
    """Estimate the centre of an object's top surface (x, y, z in metres) from a detection box.

    1. Keep pixels that stick up above the table (the object itself). For flat things like
       a target marker nothing sticks up, so all pixels in the box are kept.
    2. Keep only the highest layer (the top face). Side faces are skipped because they
       would pull the estimate towards the camera.
    3. Return the median of those points.
    """
    points = box_points(camera, data, depth, box)
    raised = points[points[:, 2] > table_z + RAISED_MARGIN]
    if len(raised) >= MIN_RAISED_PIXELS:
        points = raised
    top_z = np.percentile(points[:, 2], 95)
    top_face = points[points[:, 2] >= top_z - TOP_FACE_BAND]
    return np.median(top_face, axis=0)
