"""Vision-based pick-and-place: find objects with a pretrained detector, then act.

Unlike the scripted baseline, this policy is NOT given object positions by the simulator.
It only sees the camera's colour and depth images and a text description of each object.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from nexora.control.panda import PandaController
from nexora.perception.detector import OpenVocabDetector
from nexora.perception.localize import estimate_yaw, locate_object, top_face_points
from nexora.policies.scripted import scripted_pick_place
from nexora.sim.camera import Camera


@dataclass
class VisionResult:
    found_object: bool
    found_target: bool
    object_estimate: np.ndarray | None = None  # grasp point (metres, world frame)
    target_estimate: np.ndarray | None = None
    yaw_estimate: float = 0.0  # radians
    object_score: float = 0.0
    executed: bool = False


def vision_pick_place(
    ctrl: PandaController,
    data: mujoco.MjData,
    camera: Camera,
    detector: OpenVocabDetector,
    object_query: str,
    target_query: str,
    table_z: float,
    grasp_depth: float,
    use_rotation: bool = True,
) -> VisionResult:
    """Look, find both objects, then pick and place.

    grasp_depth: how far below the object's visible top surface to grasp (metres).
    use_rotation: turn the gripper to match the object's estimated rotation.
    """
    rgb, depth = camera.render(data)
    found = detector.detect(rgb, [object_query, target_query])
    obj, tgt = found[object_query], found[target_query]
    result = VisionResult(found_object=obj is not None, found_target=tgt is not None)
    if obj is None or tgt is None:
        return result

    top_face = top_face_points(camera, data, depth, obj.box, table_z)
    result.object_score = obj.score
    result.object_estimate = np.median(top_face, axis=0) - np.array([0.0, 0.0, grasp_depth])
    result.yaw_estimate = estimate_yaw(top_face) if use_rotation else 0.0
    result.target_estimate = locate_object(camera, data, depth, tgt.box, table_z, flat=True)
    result.executed = scripted_pick_place(
        ctrl, result.object_estimate, result.target_estimate, result.yaw_estimate
    )
    return result
