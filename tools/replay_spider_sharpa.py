"""Replay aligned source finger commands in the unchanged native TrackingSim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from blinkmimic.actions import WRIST_DIM
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MAX_STEP_REWARD, MDP, RewardCfg
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_quat, mm3, mv3, yaw_mat


ACTION_SCALE = .5
ACTION_CLIP = .6
GRACE_STEPS = 15
EARLY_FAIL_M = .20


def spider_ctrl_logits(finger_ctrl: torch.Tensor, joint_pos: torch.Tensor):
    """Encode the prescribed normalized residual for TrackingSim's tanh interface."""
    raw = (finger_ctrl - joint_pos) / ACTION_SCALE
    normalized = raw.clamp(-1, 1)
    max_input = 1 - torch.finfo(normalized.dtype).eps
    logits = torch.atanh(normalized.clamp(-max_input, max_input))
    wrist = torch.zeros_like(logits[..., :WRIST_DIM])
    return torch.cat((wrist, logits), dim=-1), normalized * ACTION_SCALE, raw.abs() > 1


def load_aligned_motions(files, robot, kin, device, mode):
    joint_pos, finger_ctrl, frame_count = [], [], []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            q = data["joint_pos"]
            if float(data["fps"]) != 50 or q.ndim != 2 or q.shape[1] != 22 or len(q) <= GRACE_STEPS:
                raise ValueError(f"{path}: expected a 50 Hz 22-joint reference")
            joint_pos.append(q)
            frame_count.append(len(q))
            if mode == "spider_ctrl":
                ctrl = data["finger_ctrl"]
                if ctrl.shape != q.shape or not np.isfinite(ctrl).all():
                    raise ValueError(f"{path}: invalid aligned finger_ctrl")
                finger_ctrl.append(ctrl)

    def load_motion(path):
        p, quat, q, fps = robot.load_motion(path)
        # Native floor can remove the last frame when floating-point division
        # produces an integer minus one ULP at exactly 50 Hz.
        if int(np.floor((len(q) - 1) / fps / CONTROL_DT)) + 1 < len(q):
            fps = np.nextafter(float(fps), 0.)
        return p, quat, q, fps

    motion = MotionLib(files, kin, device, load_motion, causal_goal=True)
    qpos = torch.as_tensor(np.concatenate(joint_pos), dtype=torch.float32, device=device)
    if motion.clip_len.tolist() != frame_count or not torch.allclose(motion.q, qpos, rtol=0, atol=1e-5):
        raise ValueError("native reference frame indices do not match aligned qpos")
    ctrl = torch.as_tensor(np.concatenate(finger_ctrl), dtype=qpos.dtype, device=device) if finger_ctrl else qpos
    return motion, qpos, ctrl, max(frame_count)


@torch.no_grad()
def replay(env, kin, qpos, ctrl, max_frames, mode, *, stability_only=False):
    motion, device = env.motion, qpos.device
    count = len(motion.names)
    ids = torch.arange(count, device=device)
    env.reset(ids, motion.clip_start.clone())
    end = motion.clip_end
    steps = torch.zeros_like(ids)
    contact_frames = torch.zeros_like(ids)
    valid_frames = torch.zeros_like(ids)
    jitter_frames = torch.zeros_like(ids)
    early_step = torch.full_like(ids, -1)
    clipped_channels = torch.zeros_like(ids)
    results = {key: torch.zeros(count, device=device) for key in (
        "object_pos_m", "object_rot_deg", "tip_m", "keypoint_m", "wrist_d2_mm", "finger_d2_deg",
        "norm_return", "ctrl_applied_error_rad",
    )}
    nonfinite = torch.zeros_like(ids, dtype=torch.bool)
    just_finished = nonfinite.clone()
    peak_object_speed = torch.zeros(count, device=device)
    peak_object_step = torch.zeros(count, device=device)
    previous_object = None
    traj = {name: [] for name in (
        "root_p", "root_quat", "q", "f", "alive", "object_q", "object_pos_error", "object_rot_error",
    )}
    free_q = torch.stack([obj.indexing.free_joint_q_adr for obj in env.objects]).to(device)
    free_v = (torch.stack([obj.indexing.free_joint_v_adr for obj in env.objects]).to(device)
              if stability_only else None)
    previous_state = env.state()
    previous_p, previous_q = previous_state[0], previous_state[4]
    previous_dp, previous_dq = torch.zeros_like(previous_p), torch.zeros_like(previous_q)

    for index in range(max_frames):
        # Observe each terminal state exactly once, including a hand termination.
        active = ~env.done_eval
        observed = active | just_finished
        f = env.f
        state = env.state()
        p, rotation, _, _, q, _ = state
        object_q = env.sim.data.qpos[ids[:, None], free_q[env.active_object_index]]
        object_pos = object_q[:, :3] - env.scene.env_origins
        if stability_only:
            object_velocity = env.sim.data.qvel[ids[:, None], free_v[env.active_object_index]]
            nonfinite |= observed & ~(torch.isfinite(env.sim.data.qacc).all(-1)
                                     & torch.isfinite(env.sim.data.qvel).all(-1)
                                     & torch.isfinite(env.sim.data.qpos).all(-1))
            speed = object_velocity[:, :3].norm(dim=-1)
            peak_object_speed = torch.maximum(peak_object_speed, torch.where(observed, speed, 0.))
            if previous_object is not None:
                jump = (object_pos - previous_object).norm(dim=-1)
                peak_object_step = torch.maximum(peak_object_step, torch.where(observed, jump, 0.))
            previous_object = object_pos
        err = (object_pos - motion.object_p[f]).norm(dim=-1)
        ref_quat = mat_to_quat(motion.object_R[f])
        err_rot = 2.0 * torch.acos((object_q[:, 3:] * ref_quat).sum(-1).abs().clamp(0, 1))
        valid = observed & (steps >= GRACE_STEPS)
        early_step = torch.where((early_step < 0) & valid & (err > EARLY_FAIL_M), steps, early_step)
        valid_frames.add_(valid)
        results["object_pos_m"].add_(torch.where(valid, err, 0))
        results["object_rot_deg"].add_(torch.where(valid, torch.rad2deg(err_rot), 0))

        ref_p, ref_rot = motion.root_p[f], motion.root_R[f]
        yaw = yaw_mat(mm3(rotation, ref_rot.transpose(-1, -2)))
        anchor = torch.cat((p[:, :2], ref_p[:, 2:]), -1)
        reference = anchor[:, None] + mv3(yaw[:, None], motion.evaluation_site_p[f] - ref_p[:, None])
        site_error = (kin.evaluation_sites(*state) - reference).norm(dim=-1)
        for metric, sites in (("tip_m", motion.evaluation_tip_indices),
                              ("keypoint_m", motion.evaluation_keypoint_indices)):
            results[metric].add_(torch.where(valid, site_error[:, sites].mean(-1), 0))

        dp, dq = p - previous_p, q - previous_q
        jitter_valid = observed & (steps >= 2)
        jitter_frames.add_(jitter_valid)
        results["wrist_d2_mm"].add_(torch.where(jitter_valid, (dp - previous_dp).norm(dim=-1) * 1000, 0))
        results["finger_d2_deg"].add_(torch.where(jitter_valid, torch.rad2deg((dq - previous_dq).abs().mean(-1)), 0))
        previous_p, previous_q, previous_dp, previous_dq = p, q, dp, dq
        nonfinite |= observed & ~(torch.isfinite(err + err_rot) & torch.isfinite(site_error).all(-1))
        for key, value in zip(traj, (p, mat_to_quat(rotation), q, f, observed, object_q, err, err_rot)):
            traj[key].append(value)
        if index == max_frames - 1 or not bool(active.any()):
            break
        # Finished environments remain allocated and must stay within their own clip.
        env.f = torch.minimum(f, end - 1)
        logits, desired, clipped = spider_ctrl_logits(ctrl[env.f], qpos[env.f])
        if mode == "zero_residual":
            logits.zero_()
            desired.zero_()
            clipped.zero_()
        if stability_only:
            out = env.step_core(logits)
            env.failed_eval |= active & out["term"]
            env.done_eval |= env.f >= end
        else:
            out = env.step(logits)
        actual = out["a"]
        error = (actual[:, WRIST_DIM:] - desired).abs().amax(-1)
        error = torch.maximum(error, actual[:, :WRIST_DIM].abs().amax(-1))
        results["ctrl_applied_error_rad"] = torch.maximum(results["ctrl_applied_error_rad"], torch.where(active, error, 0))
        nonfinite |= active & ~torch.isfinite(error + out["r"])
        results["norm_return"].add_(torch.where(active, out["r"], 0))
        contact_frames.add_(active & out["tactile1"].bool().any(dim=-1))
        clipped_channels.add_(torch.where(active, clipped.sum(-1), 0))
        steps.add_(active)
        just_finished = active & env.done_eval

    for key in ("object_pos_m", "object_rot_deg", "tip_m", "keypoint_m"):
        results[key] /= valid_frames.clamp_min(1)
    for key in ("wrist_d2_mm", "finger_d2_deg"):
        results[key] /= jitter_frames.clamp_min(1)
    possible_steps = motion.clip_len - 1
    results["norm_return"] /= possible_steps * MAX_STEP_REWARD
    results["hand_contact_frac"] = contact_frames / possible_steps
    results["ctrl_clip_frac"] = clipped_channels / (steps.clamp_min(1) * qpos.size(-1))
    results["contact_frames"] = contact_frames
    results["frames_executed"] = steps
    results["early_fail"] = early_step >= 0
    results["early_fail_step"] = early_step
    results["tracking_failed"] = env.failed_eval
    results["full_replay"] = (steps == possible_steps) & ~nonfinite & (valid_frames > 0)
    if stability_only:
        results["nonfinite_native"] = nonfinite
        results["peak_object_speed_mps"] = peak_object_speed
        results["peak_object_displacement_per_step_m"] = peak_object_step
    if not bool(torch.all(results["ctrl_applied_error_rad"] <= 1e-6)):
        raise RuntimeError(f"native applied action deviates from requested residual: {results['ctrl_applied_error_rad'].tolist()}")
    obj_ok = ((results["object_pos_m"] <= .03) & (results["object_rot_deg"] <= 30.)
              & ~results["early_fail"] & (valid_frames > 0) & ~nonfinite)
    results["mt_obj_rate"] = obj_ok.float()
    results["mt_rate"] = (obj_ok & ~env.failed_eval & (results["tip_m"] <= .06)
                          & (results["keypoint_m"] <= .08)).float()
    columns = {key: value.tolist() for key, value in results.items()}
    per_clip = {}
    for i, name in enumerate(motion.names):
        row = {key: values[i] for key, values in columns.items()}
        if row["early_fail_step"] < 0:
            row["early_fail_step"] = None
        # JSON has no non-finite numbers. Such a trajectory is always rejected.
        for key, value in row.items():
            if isinstance(value, float) and not np.isfinite(value):
                row[key] = None
        per_clip[name] = row
    return per_clip, {key: torch.stack(values).cpu().numpy() for key, values in traj.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("motion-dir", "object-root", "context-manifest", "record", "metrics"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--replay-mode", choices=("spider_ctrl", "zero_residual"), required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda:0"
    robot = get_robot("sharpa")
    kin = Kinematics(robot, device)
    files = sorted(str(path) for path in args.motion_dir.glob(robot.motion_glob))
    motion, qpos, ctrl, max_frames = load_aligned_motions(files, robot, kin, device, args.replay_mode)
    object_mjcfs = resolve_object_mjcfs(str(args.object_root), motion.clip_object_ids, True)
    context_mjcfs = resolve_context_mjcfs(str(args.context_manifest), motion.names)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device),
              XiLayout(robot, device).dim, robot.sensing, cfg=RewardCfg(profile="wuji_v1"),
              include_root_position_error=robot.include_root_position_error, wrist_residual=True)
    sim = make_sim(robot, object_count=len(object_mjcfs) + len(set(context_mjcfs.values())))
    env = TrackingSim(sim, len(files), robot, motion, mdp, device, eval_mode=True, randomize=False,
                      dynamic_object=True, object_mjcfs=object_mjcfs, object_ref_velocity=True,
                      action_mode="dex_residual", residual_scale=ACTION_SCALE, residual_clip=ACTION_CLIP,
                      residual_ema=1., context_mjcfs=context_mjcfs)
    per_clip, traj = replay(env, kin, qpos, ctrl, max_frames, args.replay_mode)
    np.savez_compressed(args.record, names=np.array(motion.names), object_ids=np.array(motion.clip_object_ids),
                        ref_object_p=motion.object_p.cpu().numpy(), ref_object_R=motion.object_R.cpu().numpy(),
                        ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(),
                        ref_q=qpos.cpu().numpy(), clip_start=motion.clip_start.cpu().numpy(),
                        clip_len=motion.clip_len.cpu().numpy(), **traj)
    report = dict(policy_weights=args.replay_mode, replay_mode=args.replay_mode, reward_profile="wuji_v1",
                  action_scale=ACTION_SCALE, residual_ema=1., object_ref_velocity=True, success_criterion="mt",
                  mt_grace_steps=GRACE_STEPS, object_early_fail_m=EARLY_FAIL_M, per_clip_metrics=per_clip)
    args.metrics.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
