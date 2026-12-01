"""Context and schedules used by training, independently of the deployed policy."""

import torch
from torch.nn.functional import one_hot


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
