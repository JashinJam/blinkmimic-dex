"""Sharpa wrist actions: bounded translation and rotation in the reference wrist frame."""

import math

import torch

from .rotations import mm3, mv3, so3_exp, so3_log


WRIST_DIM = 6
WRIST_TRANSLATION = 0.02
WRIST_ROTATION = 0.1745
WRIST_TRANSLATION_STEP = 0.002
WRIST_ROTATION_STEP = 0.0174532925  # one degree


def validate_wrist_limits(translation_limit, rotation_limit):
    if not all(math.isfinite(value) and value > 0 for value in (translation_limit, rotation_limit)):
        raise ValueError("wrist residual limits must be finite and positive")


def wrist_residual(logits, previous, ema=1.0, translation_limit=WRIST_TRANSLATION, rotation_limit=WRIST_ROTATION):
    """Apply total and per-step limits to each wrist component, in metres and radians."""
    previous_p, previous_r = previous.split(3, dim=-1)
    desired_p, desired_r = logits.tanh().split(3, dim=-1)
    dp = ema * (translation_limit * desired_p - previous_p)
    dr = ema * (rotation_limit * desired_r - previous_r)
    p = previous_p + dp.clamp(-WRIST_TRANSLATION_STEP, WRIST_TRANSLATION_STEP)
    r = previous_r + dr.clamp(-WRIST_ROTATION_STEP, WRIST_ROTATION_STEP)
    return torch.cat((p.clamp(-translation_limit, translation_limit),
                      r.clamp(-rotation_limit, rotation_limit)), dim=-1)


def dex_raw_residual(action: torch.Tensor, scale: float, clip: float) -> torch.Tensor:
    return torch.clamp(scale * torch.tanh(action), -clip, clip)


def filtered_dex_action(logits, previous, scale, clip, ema, translation_limit=WRIST_TRANSLATION,
                        rotation_limit=WRIST_ROTATION):
    """Executed wrist-first residual, including the fingers' shared filter state."""
    wrist = wrist_residual(logits[..., :WRIST_DIM], previous[..., :WRIST_DIM], ema,
                           translation_limit, rotation_limit)
    old_fingers = previous[..., WRIST_DIM:]
    raw = dex_raw_residual(logits[..., WRIST_DIM:], scale, clip)
    fingers = old_fingers + ema * (raw - old_fingers)
    return torch.cat((wrist, fingers), dim=-1)


def normalize_wrist_delta(delta, translation_limit=WRIST_TRANSLATION, rotation_limit=WRIST_ROTATION):
    return torch.cat((delta[..., :3] / translation_limit, delta[..., 3:6] / rotation_limit,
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


def wrist_step_target(motion, state, f, f1, executed, previous, dt, anchor=None, *, bias=None):
    """Use the current command for O1 and the original O2 reference interval otherwise."""
    wrist = executed[..., :WRIST_DIM]
    if motion.human_commands is not None:
        return wrist_target(state, motion.command_root(f, anchor, bias=bias), wrist, dt), None
    legacy = fixed_wrist(wrist, previous[..., :WRIST_DIM])
    return wrist_target(state, motion.ref_state(f1)[:4], wrist, dt, legacy), legacy
