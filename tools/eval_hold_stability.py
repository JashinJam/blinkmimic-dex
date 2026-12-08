"""Run native strict Sharpa evaluation and an additional 50-step closed-loop hold."""

from __future__ import annotations

import argparse
import csv
import gc
from dataclasses import replace
import json
from pathlib import Path
import runpy
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from blinkmimic.env import TrackingSim
from blinkmimic.evaluation_aggregation import checkpoint_for_nominal_commands, merge_evaluations, merge_traces
from blinkmimic.motion import CONTROL_DT
from blinkmimic.rotations import mat_to_quat


HOLD_STEPS = 50
EARLY_FAIL_M = .20
HOLD_ERROR_M = .05


def extend_motion(motion, steps):
    """Append static targets in memory. Keep every original pose and derivative."""
    ends = motion.clip_end
    terminal = torch.zeros((motion.num_frames,), device=ends.device, dtype=torch.long)
    terminal[ends] = steps
    repeats = terminal + 1
    source = torch.arange(motion.num_frames, device=ends.device).repeat_interleave(repeats)
    tail = torch.arange(len(source), device=ends.device) > (repeats.cumsum(0) - repeats)[source]

    def extend(values, velocity=False):
        if values is None:
            return None
        result = values[source]
        if velocity:
            result[tail] = 0
        return result

    poses = ("root_p", "root_R", "root_gz", "q", "body_p", "body_R", "evaluation_site_p",
             "object_p", "object_R", "frame_bin")
    velocities = ("root_v", "root_w", "qd", "body_v", "body_w", "object_v", "object_w",
                  "root_v_local", "root_w_local", "goal_root_v", "goal_root_w",
                  "goal_root_v_local", "goal_root_w_local", "goal_qd")
    for name in poses + velocities:
        setattr(motion, name, extend(getattr(motion, name), name in velocities))
    commands = motion.human_commands
    if commands is not None:
        motion.human_commands = replace(
            commands, p=extend(commands.p), R=extend(commands.R), q=extend(commands.q),
            v_local=extend(commands.v_local, True), w_local=extend(commands.w_local, True),
            qd=extend(commands.qd, True),
        )
    offset = torch.arange(len(ends), device=ends.device) * steps
    motion.bin_start = motion.bin_start + offset[motion.bin_clip]
    motion.clip_id = motion.clip_id[source]
    motion.clip_start = motion.clip_start + offset
    motion.clip_len = motion.clip_len + steps
    motion.clip_end = ends + offset + steps
    motion.num_frames = len(source)


def measure_clip(pos, vz, contact, ref, final_index, strict_mt):
    """Rows are post-step states, starting one control interval after reset."""
    final = pos[final_index] - ref
    hold = pos[final_index + 1:]
    if len(hold) != HOLD_STEPS or final_index < 4:
        raise ValueError("expected a five-step terminal velocity window and exactly 50 hold steps")
    if not (np.isfinite(pos).all() and np.isfinite(vz).all() and np.isfinite(ref).all()):
        raise FloatingPointError("nonfinite object state in final or hold trajectory")
    errors = np.linalg.norm(hold - ref, axis=-1)
    early = np.flatnonzero(errors > EARLY_FAIL_M)
    drop = float(hold[-1, 2] - ref[2])
    passed = strict_mt and not len(early) and errors[-1] <= HOLD_ERROR_M and drop >= -HOLD_ERROR_M
    return dict(
        strict_mt_pass=bool(strict_mt), final_pos_cm=float(np.linalg.norm(final) * 100),
        final_z_lag_cm=float(final[2] * 100),
        final_vz_mps=float(np.mean(vz[final_index-4:final_index+1])),
        hold_1s_final_pos_cm=float(errors[-1] * 100), hold_1s_z_drop_cm=drop * 100,
        hold_1s_contact_frac=float(np.mean(contact[final_index+1:])),
        hold_1s_early_fail_step=int(early[0] + 1) if len(early) else None,
        hold_1s_pass=bool(passed),
    )


def run(args):
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if args.nominal_from_hold50:
        ck = checkpoint_for_nominal_commands(ck, args.human_command_dir)
    with TemporaryDirectory(prefix="blinkmimic-hold-") as tmp:
        native = ["blinkmimic.evaluate", "--prepare_only", "--eval_asset_limit", str(args.eval_asset_limit), "--robot", "sharpa", "--run_dir", tmp,
                  "--motion_dir", str(args.motion_dir), "--object_mjcf_dir", str(args.object_mjcf_dir),
                  "--context_manifest", str(args.context_manifest), "--dynamic_object", "--object_ref_velocity",
                  "--action_mode", "dex_residual", "--wrist_residual", "--action_residual_ema", ".4",
                  "--goal_frames", "5", "--success_criterion", "mt", "--mt_grace_steps", "15",
                  "--object_early_fail_m", str(EARLY_FAIL_M), "--reward_profile", "wuji_v1", "--seed", "0"]
        if args.eval_init_human_command:
            native += ["--human_command_dir", str(args.human_command_dir), "--eval_init_human_command"]
        if args.live_policy:
            native.append("--live_policy")
        for flag in ("blind_actor", "tacdfm", "tacdfm_v2", "dual_dr"):
            if ck["args"].get(flag):
                native.append("--" + flag)
        for name in ("object_mass_scale", "object_friction_scale", "command_bias_seed"):
            if (value := getattr(args, name, None)) is not None:
                native += ["--" + name, str(value)]
        with patch.object(sys, "argv", native):
            module = runpy.run_module("blinkmimic.evaluate", run_name="__main__")
        result, strict_results, strict_stats, traces = [], [], [], []
        for i, subset in enumerate(module["motion_shards"]):
            env = module["make_evaluation_env"](subset)
            path = Path(tmp) / f"{i}.npz"
            rows, strict, stats = measure_shard(env, module["evaluate"], ck, path, record_hand=args.record_hand)
            result.extend(rows)
            strict_results.append(strict)
            strict_stats.append(stats)
            traces.append(path)
            del env
            gc.collect()
            torch.cuda.empty_cache()
        strict = strict_results[0] if len(traces) == 1 else merge_evaluations(strict_results, strict_stats)
        args.output.mkdir(parents=True, exist_ok=False)
        trace = args.output / "object_trace.npz"
        if len(traces) == 1:
            copyfile(traces[0], trace)
        else:
            merge_traces(traces, trace, starts=None, lengths="nominal_frames", frames="frames",
                         time_fields=("pos", "vz", "contact") + (("root_p", "root_quat", "q", "object_quat")
                                                                   if args.record_hand else ()),
                         clip_fields=("ref_final_pos",), hold=HOLD_STEPS)
    result.sort(key=lambda row: row["clip"])
    with (args.output / "per_clip.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    summary = dict(
        checkpoint=str(args.ckpt), iteration=ck["iteration"], policy=strict["policy_weights"],
        init_pose="q_geo" if args.eval_init_human_command else "q_phys", n_clips=len(result),
        strict_mt_passed=sum(row["strict_mt_pass"] for row in result),
        hold_1s_passed=sum(row["hold_1s_pass"] for row in result), hold_steps=HOLD_STEPS,
        hold_seconds=HOLD_STEPS * CONTROL_DT, object_early_fail_m=EARLY_FAIL_M,
        **({"evaluation_dr": strict["evaluation_dr"]} if "evaluation_dr" in strict else {}),
        final_pos_cm_mean=float(np.mean([row["final_pos_cm"] for row in result])),
        final_z_lag_cm_mean=float(np.mean([row["final_z_lag_cm"] for row in result])),
        hold_1s_final_pos_cm_mean=float(np.mean([row["hold_1s_final_pos_cm"] for row in result])),
    )
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    (args.output / "native_strict.json").write_text(json.dumps(strict, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


def measure_shard(env, evaluate, ck, trace, *, record_hand=False):
    if not ck["args"].get("causal_goal"):
        raise ValueError("hold replay requires a checkpoint using causal goal history")
    model = env.sim.mj_model
    collision_geoms = [
        i for i in range(model.ngeom)
        if (model.geom_contype[i] or model.geom_conaffinity[i])
        and ("collision_" in model.geom(i).name or model.geom(i).name.startswith("fixed_context_"))
    ]
    if not (env.eval_mode and env.object_ref_velocity and not env.randomize and env.object_assist is None
            and not env.push_enabled and env.human_anchor is None
            and collision_geoms and (model.geom_condim[collision_geoms] == 4).all()):
        raise ValueError("hold replay requires deterministic, unassisted condim=4 physical evaluation")

    stats = {}
    strict = evaluate(env, ck, shard_stats=stats)
    motion = env.motion
    lengths = motion.clip_len.tolist()
    reference = motion.object_p[motion.clip_end].cpu().numpy()
    extend_motion(motion, HOLD_STEPS)
    rows = []
    q_addresses = torch.stack([obj.indexing.free_joint_q_adr[:3] for obj in env.objects])
    z_addresses = torch.stack([obj.indexing.free_joint_v_adr[2] for obj in env.objects])
    if record_hand:
        quat_addresses = torch.stack([obj.indexing.free_joint_q_adr[3:7] for obj in env.objects])
    hand_rows = []

    def step_to_hold_end(sim, action):
        # Keep native policy inference, history, reset and physics. Ignore early
        # termination here so even failed clips have a measured full endpoint.
        out = sim.step_core(action)
        sim.done_eval |= sim.f == motion.clip_end
        position = sim.sim.data.qpos.gather(1, q_addresses[sim.active_object_index]) - sim.scene.env_origins
        vz = sim.sim.data.qvel.gather(1, z_addresses[sim.active_object_index, None]).squeeze(1)
        contact = out["contact_any"] if "contact_any" in out else out["tactile1"].bool().any(-1)
        rows.append((sim.f.clone(), position, vz, contact))
        if record_hand:
            root_p, root_R, _, _, q, _ = sim.state()
            object_quat = sim.sim.data.qpos.gather(1, quat_addresses[sim.active_object_index])
            hand_rows.append((root_p, mat_to_quat(root_R), q, object_quat))
        return out

    with patch.object(TrackingSim, "step", step_to_hold_end):
        evaluate(env, ck)
    frame, pos, vz, contact = (torch.stack(items).cpu().numpy() for items in zip(*rows))
    result = []
    for i, name in enumerate(motion.names):
        transitions = lengths[i] - 1 + HOLD_STEPS
        np.testing.assert_array_equal(frame[:transitions, i], int(motion.clip_start[i]) + np.arange(1, transitions+1))
        values = measure_clip(pos[:transitions, i], vz[:transitions, i], contact[:transitions, i],
                              reference[i], lengths[i] - 2, strict["per_clip_metrics"][name]["mt_rate"] == 1)
        result.append(dict(clip=name, object_asset_id=motion.clip_object_ids[i], frames=lengths[i],
                           hold_steps=HOLD_STEPS, **values))
    if sum(row["strict_mt_pass"] for row in result) != len(result) - strict["n_task_failed"]:
        raise AssertionError("strict MT denominator mismatch")
    hand = {}
    if record_hand:
        hand = {key: torch.stack(items).cpu().numpy()
                for key, items in zip(("root_p", "root_quat", "q", "object_quat"), zip(*hand_rows))}
    np.savez_compressed(trace, names=motion.names, frames=frame, pos=pos, vz=vz,
                        contact=contact, ref_final_pos=reference, nominal_frames=lengths, **hand)
    return result, strict, stats

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ckpt", "motion_dir", "object_mjcf_dir", "context_manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--human_command_dir", type=Path)
    parser.add_argument("--eval_init_human_command", action="store_true")
    parser.add_argument("--live_policy", action="store_true")
    parser.add_argument("--record_hand", action="store_true",
                        help="include hand and object poses for each post-reset frame in the replay trace")
    parser.add_argument("--object_mass_scale", type=float)
    parser.add_argument("--object_friction_scale", type=float)
    parser.add_argument("--command_bias_seed", type=int)
    parser.add_argument("--eval_asset_limit", type=int, default=25)
    parser.add_argument("--nominal_from_hold50", action="store_true",
                        help="verify unextended inputs against the checkpoint's extended training command prefix")
    args = parser.parse_args()
    if args.eval_init_human_command != (args.human_command_dir is not None):
        parser.error("O1 evaluation requires --human_command_dir and --eval_init_human_command together")
    if args.nominal_from_hold50 and not args.eval_init_human_command:
        parser.error("--nominal_from_hold50 requires --eval_init_human_command")
    if args.output.exists():
        parser.error("--output must be a new directory")
    run(args)


if __name__ == "__main__":
    main()
