"""Context and schedules used by training, independently of the deployed policy."""

import os

import torch
from torch.nn.functional import one_hot


def open_training_log(path, start_iteration, header):
    stream = open(path, "a")
    if start_iteration == 0 or os.fstat(stream.fileno()).st_size == 0:
        stream.write(header + "\n")
        stream.flush()
    return stream


def finger_pd_target(reference, executed_action):
    """The fingers are the last J channels of a wrist-first executed action."""
    return reference + executed_action[..., -reference.shape[-1]:]


def object_error_floor():
    return torch.tensor([1e-3] * 3 + [5e-3] * 3 + [2e-2] * 3 + [5e-2] * 3 + [1.0])


def normalized_model_error(error, std, has_object):
    if has_object:
        error, std = error[..., :-1], std[:-1]  # the active flag is held constant
    return (error / std).square().mean(-1)


def scene_context_table(clip_names, clip_object_ids, device):
    """One row per clip: object identity followed by the clip/fixture slot."""
    if len(clip_names) != len(clip_object_ids) or not clip_names or any(x is None for x in clip_object_ids):
        raise ValueError("scene context requires an object ID for each motion clip")
    objects = sorted(set(clip_object_ids))
    indices = {name: index for index, name in enumerate(objects)}
    object_slots = torch.tensor([indices[name] for name in clip_object_ids], device=device)
    object_code = one_hot(object_slots, len(objects))
    clip_code = torch.eye(len(clip_names), device=device)
    table = torch.cat((object_code.float(), clip_code), dim=-1)
    mapping = {"objects": objects, "clips": list(clip_names), "clip_object_slots": object_slots.tolist()}
    return table, mapping


def rollout_horizon(iteration, wm_only_iters, initial, final, ramp_iters):
    """Four stages, rounding intermediate boundaries down to five-round marks."""
    if initial is None or ramp_iters == 0:
        return final
    elapsed = iteration - wm_only_iters
    quantum = 5 if ramp_iters >= 15 else 1
    first = (ramp_iters // 3 // quantum) * quantum
    second = (2 * ramp_iters // 3 // quantum) * quantum
    stage = sum(elapsed >= boundary for boundary in (first, second, ramp_iters))
    return round(initial + (final - initial) * stage / 3)
