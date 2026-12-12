"""Damped least-squares inverse kinematics for a MuJoCo site (position + orientation)."""

import mujoco
import numpy as np


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site: str,
    joints: list[str],
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    max_iters: int = 300,
    tol: float = 1e-4,
    damping: float = 1e-3,
) -> tuple[np.ndarray, bool]:
    """Find joint angles that put `site` at target_pos with orientation target_quat (w, x, y, z).

    Works on a scratch copy, so `data` is not modified.
    Returns (joint_angles, converged).
    """
    scratch = mujoco.MjData(model)
    scratch.qpos[:] = data.qpos
    site_id = model.site(site).id
    qadr = np.array([model.joint(j).qposadr[0] for j in joints])
    dadr = np.array([model.joint(j).dofadr[0] for j in joints])
    limits = np.array([model.joint(j).range for j in joints])

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    site_quat = np.zeros(4)
    neg_quat = np.zeros(4)
    err_quat = np.zeros(4)
    err = np.zeros(6)

    for _ in range(max_iters):
        mujoco.mj_fwdPosition(model, scratch)
        err[:3] = target_pos - scratch.site_xpos[site_id]
        mujoco.mju_mat2Quat(site_quat, scratch.site_xmat[site_id])
        mujoco.mju_negQuat(neg_quat, site_quat)
        mujoco.mju_mulQuat(err_quat, target_quat, neg_quat)
        mujoco.mju_quat2Vel(err[3:], err_quat, 1.0)
        if np.linalg.norm(err) < tol:
            return scratch.qpos[qadr].copy(), True

        mujoco.mj_jacSite(model, scratch, jacp, jacr, site_id)
        jac = np.vstack([jacp, jacr])[:, dadr]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(6), err)
        scratch.qpos[qadr] = np.clip(scratch.qpos[qadr] + dq, limits[:, 0], limits[:, 1])

    return scratch.qpos[qadr].copy(), False
