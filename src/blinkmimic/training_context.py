"""Context and schedules used by training, independently of the deployed policy."""

import os
import time

import torch
from torch.nn.functional import one_hot

from .actions import WRIST_ROTATION, WRIST_TRANSLATION, dex_raw_residual, filtered_dex_action


def imagined_action(logits, previous, action_mode, wrist_residual, scale, clip, ema,
                    translation_limit=WRIST_TRANSLATION, rotation_limit=WRIST_ROTATION):
    """Map the Actor output to the replay action parametrization."""
    if wrist_residual:
        return filtered_dex_action(logits, previous, scale, clip, ema, translation_limit, rotation_limit)
    if action_mode == "dex_residual":
        return dex_raw_residual(logits, scale, clip)
    return logits


class StageTimings:
    """Stage wall times on CPU, or elapsed stream times without per-stage CUDA synchronization."""

    fields = ("collect_ms", "wm_ms", "pi_ms")

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.pending = []

    def mark(self):
        cpu = time.perf_counter()
        event = torch.cuda.Event(enable_timing=True) if self.cuda else None
        if event is not None:
            event.record()
        return cpu, event

    def add(self, start, collected, modeled, finished):
        self.pending.append((start, collected, modeled, finished))

    def mean_ms(self):
        if self.cuda:
            self.pending[-1][-1][1].synchronize()
        totals = [0.0] * len(self.fields)
        for marks in self.pending:
            for i, ((t0, e0), (t1, e1)) in enumerate(zip(marks, marks[1:])):
                totals[i] += e0.elapsed_time(e1) if self.cuda else (t1 - t0) * 1000
        means = [total / len(self.pending) for total in totals]
        self.pending.clear()
        return means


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
