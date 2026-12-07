"""Merge independent native evaluation shards using their original denominators."""

import hashlib
from pathlib import Path

import numpy as np


def wrist_smoothness(phase_sums, phase_counts, contact_d2):
    means = np.divide(phase_sums, phase_counts, out=np.zeros(4), where=np.asarray(phase_counts) > 0)
    return {
        "mod4_ratio": float(means.max() / means.min()) if means.min() > 0 else None,
        "mod4_step_mm": means.tolist(),
        "wrist_d2_contact_mm": float(np.mean(contact_d2)) if len(contact_d2) else None,
    }


def contact_error_metrics(names, errors):
    return {name: dict(mean=float(values.mean()), median=float(np.median(values))) if len(values) else None
            for name, values in zip(names, errors.T)}


def merge_evaluations(results, stats):
    combined = dict(results[0])
    count = [len(row["per_clip_metrics"]) for row in results]
    for key in ("n_failed", "n_tracking_failed", "n_object_failed", "n_task_failed"):
        combined[key] = sum(row[key] for row in results)
    for key in ("failed", "object_failed", "task_failed", "object_early_failed"):
        combined[key] = sorted(name for row in results for name in row[key])
    for key in ("per_clip", "per_clip_fail_rate", "per_clip_mt_rate", "per_clip_mt_obj_rate",
                "per_clip_metrics", "human_command_sha256", "h3_mass_samples"):
        if key in combined:
            combined[key] = dict(sorted((name, value) for row in results for name, value in row[key].items()))
    if len(combined["per_clip_metrics"]) != sum(count):
        raise ValueError("evaluation shards contain duplicate clip names")
    for key in ("norm_return", "wrist_d2_mm", "finger_d2_deg",
                "fail_rate", "task_success_rate", "sr_mt", "sr_mt_obj"):
        combined[key] = float(np.average([row[key] for row in results], weights=count))
    combined["norm_return_framew"] = float(np.average(
        [row["norm_return_framew"] for row in results], weights=[s["nominal_steps"] for s in stats],
    ))
    for key in ("max_object_pos_error_m", "max_object_rot_error_deg"):
        if key in combined:
            combined[key] = max(row[key] for row in results)
    if "evaluation_dr" in combined:
        context = merge_perturbations([row["evaluation_dr"] for row in results])
        combined["evaluation_dr"] = context
    combined.update(wrist_smoothness(
        np.sum([s["phase_sums"] for s in stats], axis=0), np.sum([s["phase_counts"] for s in stats], axis=0),
        [v for s in stats for v in s["contact_d2"]],
    ))
    if "tacdfm_h3" in combined:
        contact_by_clip = dict(sorted((name, value) for row in results
                                      for name, value in row["tacdfm_h3"]["contact_frames_by_clip"].items()))
        errors = np.concatenate([s["h3_errors"] for s in stats])
        if len(errors) != sum(contact_by_clip.values()):
            raise ValueError("sharded H3 must preserve the number of real contact frames")
        combined["tacdfm_h3"] = dict(contact_frames=len(errors),
                                     clips_with_contact=sum(n > 0 for n in contact_by_clip.values()),
                                     contact_frames_by_clip=contact_by_clip,
                                     metrics=contact_error_metrics(combined["tacdfm_h3"]["metrics"], errors))
    combined["evaluation_shards"] = [list(row["per_clip_metrics"]) for row in results]
    return combined


def merge_perturbations(records):
    params = {key: value for key, value in records[0].items() if key != "command_bias_by_clip"}
    if any(any(record[key] != value for key, value in params.items()) for record in records):
        raise ValueError("evaluation shards used different perturbations")
    return dict(params, command_bias_by_clip={
        clip: bias for record in records for clip, bias in record["command_bias_by_clip"].items()
    })


def merge_traces(inputs, output, *, starts, lengths, frames, time_fields, clip_fields, refs=(), repeats=1, hold=0):
    """Keep clip order and global frame offsets in the combined NPZ."""
    records = []
    for path in inputs:
        with np.load(path, allow_pickle=False) as data:
            records.append({key: data[key] for key in data.files})
    clips = sorted((name, index, i) for index, data in enumerate(records)
                   for i, name in enumerate(data["names"]))
    names = [name for name, _, _ in clips]
    if len(set(names)) != len(names):
        raise ValueError("trace shards have duplicate clips")
    size = np.array([records[index][lengths][i] for _, index, i in clips], dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(size[:-1] + hold)))
    horizon = max(len(data[frames]) for data in records)
    merged = {"names": np.array(names), lengths: size}
    if starts is not None:
        merged[starts] = offsets
    for key in clip_fields:
        merged[key] = np.array([records[index][key][i] for _, index, i in clips])
    for key in refs:
        merged[key] = np.concatenate([records[index][key][start:start+n]
                                      for (_, index, i), n in zip(clips, size)
                                      for start in (records[index][starts][i],)])
    for key in (frames, *time_fields):
        columns = []
        for repeat in range(repeats):
            for (_, index, i), new_start in zip(clips, offsets):
                data = records[index]
                col = data[key][:, i + repeat * len(data["names"])]
                if key == frames:
                    local_start = data[starts][i] if starts else col[0] - 1
                    col = col - local_start + new_start
                merged_column = np.empty((horizon, *col.shape[1:]), dtype=col.dtype)
                merged_column[:len(col)] = col
                merged_column[len(col):] = False if key in ("alive", "contact") else col[-1]
                columns.append(merged_column)
        merged[key] = np.stack(columns, axis=1)
    np.savez_compressed(output, **merged)


def checkpoint_for_nominal_commands(checkpoint, evaluation_commands, hold_steps=50):
    """Verify the training cache and its nominal prefix before loading the Actor."""
    saved = checkpoint["args"]
    training_commands = Path(saved["human_command_dir"])
    if training_commands.name != "commands_train_hold50":
        raise ValueError("nominal prefix verification requires a train-only hold50 checkpoint")
    hashes = dict(saved["human_command_sha256"])
    for nominal_path in sorted(Path(evaluation_commands).glob("*.npz")):
        name = nominal_path.stem
        if name not in hashes:
            continue
        training_path = training_commands / nominal_path.name
        if hashlib.sha256(training_path.read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"{name}: hold training command hash differs from the checkpoint")
        with np.load(training_path, allow_pickle=False) as train, np.load(nominal_path, allow_pickle=False) as nominal:
            n = len(nominal["control_tick"])
            if (len(train["control_tick"]) != n + hold_steps or int(train["nominal_control_frames"]) != n
                    or int(train["hold_frames"]) != hold_steps or int(nominal["hold_frames"]) != 0):
                raise ValueError(f"{name}: invalid original and extended command lengths")
            for field in ("command_root_pos", "command_root_quat_wxyz", "command_q_geo",
                          "human_source_frame", "control_tick"):
                expected, actual = train[field][:n], nominal[field]
                if expected.dtype != actual.dtype or expected.shape != actual.shape or expected.tobytes() != actual.tobytes():
                    raise ValueError(f"{name}: nominal {field} differs from the checkpoint's training prefix")
        hashes[name] = hashlib.sha256(nominal_path.read_bytes()).hexdigest()
    return dict(checkpoint, args=dict(saved, human_command_sha256=hashes))
