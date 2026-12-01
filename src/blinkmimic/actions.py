"""Sharpa wrist actions: bounded translation and rotation in the reference wrist frame."""

import torch

from .rotations import mm3, mv3, so3_exp, so3_log


WRIST_DIM = 6
WRIST_TRANSLATION = 0.02
WRIST_ROTATION = 0.1745
WRIST_TRANSLATION_STEP = 0.005
WRIST_ROTATION_STEP = 0.05235987755982989  # 3 degrees


def wrist_residual(logits, previous):
    """Apply total and per-step limits to each wrist component, in metres and radians."""
    previous_p, previous_r = previous.split(3, dim=-1)
    desired_p, desired_r = logits.tanh().split(3, dim=-1)
    p = previous_p + (WRIST_TRANSLATION * desired_p - previous_p).clamp(-WRIST_TRANSLATION_STEP, WRIST_TRANSLATION_STEP)
    r = previous_r + (WRIST_ROTATION * desired_r - previous_r).clamp(-WRIST_ROTATION_STEP, WRIST_ROTATION_STEP)
    return torch.cat((p.clamp(-WRIST_TRANSLATION, WRIST_TRANSLATION),
                      r.clamp(-WRIST_ROTATION, WRIST_ROTATION)), dim=-1)


def normalize_wrist_delta(delta):
    return torch.cat((delta[..., :3] / WRIST_TRANSLATION, delta[..., 3:6] / WRIST_ROTATION,
                      delta[..., WRIST_DIM:]), dim=-1)


def fixed_wrist(wrist, previous):
    """A reference interval with zero offset at both endpoints uses the legacy wrist velocities."""
    return ((wrist == 0) & (previous == 0)).all(dim=-1, keepdim=True)


def wrist_target(start, reference, residual, dt, use_reference_velocity=None):
    """Shared physical and imagined target pose and world-frame interval velocities."""
    p, R = start[:2]
    ref_p, ref_R = reference[:2]
    dp, dr = residual.split(3, dim=-1)
    target_p = ref_p + mv3(ref_R, dp)
    target_R = mm3(ref_R, so3_exp(dr))
    v = (target_p - p) / dt
    w = so3_log(mm3(target_R, R.transpose(-1, -2))) / dt
    if use_reference_velocity is not None:
        v = torch.where(use_reference_velocity, reference[2], v)
        w = torch.where(use_reference_velocity, reference[3], w)
    return target_p, target_R, v, w
