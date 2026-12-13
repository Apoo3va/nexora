"""Turn a 2D bounding box plus a depth image into a 3D position (and rotation) on the table."""

import mujoco
import numpy as np

from nexora.sim.camera import Camera

RAISED_MARGIN = 0.005  # metres above the table for a pixel to count as "on top of" it
MIN_RAISED_PIXELS = 10
TOP_FACE_BAND = 0.005  # metres below the highest points that still count as the top face
NEIGHBOUR_RADIUS = 0.04  # metres; top-face points further than this from the centre are dropped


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


def top_face_points(
    camera: Camera,
    data: mujoco.MjData,
    depth: np.ndarray,
    box: tuple[float, ...],
    table_z: float,
    flat: bool = False,
) -> np.ndarray:
    """3D points on the top surface of the object inside a detection box.

    1. Solid objects (flat=False): keep pixels that stick up above the table, then only the
       highest layer (the top face). Side faces would pull the estimate towards the camera.
       Flat objects (flat=True), like a target marker: keep only pixels at table height, so
       a cube that happens to fall inside the box is ignored.
    2. Drop points far from the middle, in case the box also caught part of a neighbour.
    """
    points = box_points(camera, data, depth, box)
    if flat:
        on_table = points[np.abs(points[:, 2] - table_z) <= RAISED_MARGIN]
        top = on_table if len(on_table) >= MIN_RAISED_PIXELS else points
    else:
        raised = points[points[:, 2] > table_z + RAISED_MARGIN]
        if len(raised) >= MIN_RAISED_PIXELS:
            points = raised
        top_z = np.percentile(points[:, 2], 95)
        top = points[points[:, 2] >= top_z - TOP_FACE_BAND]
    for _ in range(2):
        centre = np.median(top[:, :2], axis=0)
        near = np.linalg.norm(top[:, :2] - centre, axis=1) <= NEIGHBOUR_RADIUS
        if near.sum() >= MIN_RAISED_PIXELS:
            top = top[near]
    return top


def locate_object(
    camera: Camera,
    data: mujoco.MjData,
    depth: np.ndarray,
    box: tuple[float, ...],
    table_z: float,
    flat: bool = False,
) -> np.ndarray:
    """Centre of the object's top surface (x, y, z in metres): median of its top-face points."""
    return np.median(top_face_points(camera, data, depth, box, table_z, flat), axis=0)


def estimate_yaw(points: np.ndarray) -> float:
    """Rotation about the vertical (radians, in [-45, 45] deg) of a square seen from above.

    Tries every angle in 1-degree steps and keeps the one whose axis-aligned bounding box
    around the rotated points is smallest; that is when the box edges line up with the square.
    """
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    best_angle, best_area = 0.0, np.inf
    for angle in np.deg2rad(np.arange(-45, 45, 1.0)):
        c, s = np.cos(angle), np.sin(angle)
        rotated = xy @ np.array([[c, -s], [s, c]])
        area = np.ptp(rotated[:, 0]) * np.ptp(rotated[:, 1])
        if area < best_area:
            best_angle, best_area = angle, area
    return float(best_angle)
