"""Checkpoint evaluation (SuperMimic paper Appendix F.1) on all motions of the library.

Each motion plays once from its first frame with friction 1.0, no domain randomization, no
observation or action noise. A motion fails if the rollout triggers the training termination.
Normalized return is the undiscounted reward sum divided by its maximum attainable value.

Run as a watcher: ``python -m blinkmimic.evaluate --run_dir logs/<run> --watch``.

Robustness: ``--dr_from <robot>`` evaluates under that robot's training randomization and sensing
(``self`` for the evaluated robot's own), still one start per clip from its first frame;
``--repeats n`` runs every clip n times to average the randomness.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1", help="robot package under blinkmimic/ (g1)")
parser.add_argument("--run_dir", type=str, required=True)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--ckpt", type=str, default=None, help="evaluate one checkpoint")
parser.add_argument("--live_policy", action="store_true", help="load pi_live instead of the averaged pi in a full checkpoint")
parser.add_argument("--blind_actor", action="store_true", help="build the Phase 3 reference-free proprioception path in watch mode")
parser.add_argument("--tacdfm", action="store_true", help="enable physical pads when building a Phase 3 evaluator without a checkpoint")
parser.add_argument("--diagnose_tacdfm", action="store_true", help="score the separate training-only reconstruction on physical contact frames")
parser.add_argument("--tacdfm_v2", action="store_true")
parser.add_argument("--dual_dr", action="store_true")
parser.add_argument("--object_mass_scale", type=float, default=1.)
parser.add_argument("--object_friction_scale", type=float, default=1.)
parser.add_argument("--command_bias_seed", type=int)
parser.add_argument("--mass_sensitivity", action="store_true", help="record contact-frame mass estimates for the paired H3 test")
parser.add_argument("--zero_residual", action="store_true", help="run the zero-action reference policy without a checkpoint")
parser.add_argument("--goal_frames", type=int, default=None, help="reference history length; training checkpoint has priority")
parser.add_argument("--reward_profile", choices=["blinkmimic", "wuji_v1"], default="blinkmimic")
parser.add_argument("--record", type=str, default=None, help="save trajectories (npz) for rendering")
parser.add_argument("--eval_asset_limit", type=int, default=25, help="maximum physical assets in a single evaluation scene")
parser.add_argument("--prepare_only", action="store_true", help=argparse.SUPPRESS)
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--human_command_dir", type=str, default=None,
                    help="separate prerecorded causal human wrist and finger commands, aligned to the motion clips")
parser.add_argument("--eval_init_human_command", action="store_true",
                    help="start each evaluation clip at its causal hand command, with zero hand velocity")
parser.add_argument("--nominal_from_hold50", action="store_true",
                    help="verify seen evaluation commands against their extended training prefixes")
parser.add_argument("--wrist_translation_limit", type=float, default=None)
parser.add_argument("--wrist_rotation_limit", type=float, default=None)
parser.add_argument("--human_command_anchor", action="store_true",
                    help="engage human wrist and finger deltas from the robot's observed pose at reset")
parser.add_argument("--object_mjcf", type=str, default=None, help="optional reference or dynamic object MJCF")
parser.add_argument("--object_mjcf_dir", type=str, default=None,
                    help="directory containing <object_id>/.isaac_usd/blinkmimic_{dynamic,reference}.xml")
parser.add_argument("--context_manifest", type=str, default=None,
                    help="CSV with clip and context_xml; fixture paths are relative to the working directory")
parser.add_argument("--dynamic_object", action="store_true",
                    help="use a free-root collidable object and leave it to physics after reset")
parser.add_argument("--object_ref_velocity", action="store_true",
                    help="initialize dynamic-object reset velocity from finite differences of the recorded object pose")
parser.add_argument("--every", type=int, default=1, help="evaluate every n-th checkpoint")
parser.add_argument("--dr_from", type=str, default=None, help="evaluate under this robot's training randomization ('self': own)")
parser.add_argument("--dr_parts", type=str, default="all", choices=["all", "dynamics", "sensing"],
                    help="with --dr_from: take only its simulator randomization or only its sensing")
parser.add_argument("--repeats", type=int, default=1, help="rollouts per clip")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--success_criterion", choices=("mt", "obj"), default="mt",
                    help="strict MT uses object, fingertip, and hand-keypoint means; obj reports the object-only criterion")
parser.add_argument("--mt_grace_steps", type=int, default=15,
                    help="steps skipped before strict metrics and early object failure are accumulated")
parser.add_argument("--object_early_fail_m", type=float, default=0.20,
                    help="object translation error that records an early task failure")
parser.add_argument("--no_object_early_fail", action="store_true",
                    help="judge the complete clip using its mean errors without an early object failure")
parser.add_argument("--action_mode", type=str, default="legacy", choices=["legacy", "dex_residual"],
                    help="must match the checkpoint's action parameterization")
parser.add_argument("--wrist_residual", action="store_true",
                    help="use the checkpoint's 28-dimensional wrist-first residual action")
parser.add_argument("--action_residual_scale", type=float, default=0.5)
parser.add_argument("--action_residual_clip", type=float, default=0.6)
parser.add_argument("--action_residual_ema", type=float, default=None, help="default to the checkpoint's EMA")
args = parser.parse_args()
if args.zero_residual and (args.ckpt or args.watch or args.live_policy or args.action_mode != "dex_residual"):
    parser.error("--zero_residual is a standalone dex_residual evaluation")

# Frozen dynamic-object task-success thresholds. These are deliberately separate
# from the original robot tracking termination and reward score.
OBJECT_POS_SUCCESS_M = 0.03
OBJECT_ROT_SUCCESS_DEG = 30.0
TIP_SUCCESS_M = 0.06
KEYPOINT_SUCCESS_M = 0.08

if args.object_mjcf and args.object_mjcf_dir:
    raise ValueError("pass either --object_mjcf or --object_mjcf_dir, not both")
if args.dynamic_object and not (args.object_mjcf or args.object_mjcf_dir):
    raise ValueError("--dynamic_object requires --object_mjcf or --object_mjcf_dir")
if args.context_manifest and not args.dynamic_object:
    raise ValueError("--context_manifest requires --dynamic_object")
if args.nominal_from_hold50 and not (args.ckpt and args.eval_init_human_command and args.human_command_dir):
    parser.error("--nominal_from_hold50 requires a checkpoint and strict human-command evaluation")

import dataclasses
import re

import numpy as np
import torch

import blinkmimic.networks as networks
from blinkmimic.actions import WRIST_ROTATION, WRIST_TRANSLATION
from blinkmimic.dr import ObjectCommandPerturbation, XiLayout
from blinkmimic.env import TACTILE_DIM, TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.evaluation_aggregation import (
    checkpoint_for_nominal_commands, contact_error_metrics, merge_evaluations, merge_traces, wrist_smoothness,
)
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MAX_STEP_REWARD, MDP, RewardCfg, flashdex_object_error_features, flashdex_object_features
from blinkmimic.motion import MotionLib
from blinkmimic.networks import Policy, TacReconstruction, policy_kwargs
from blinkmimic.robot import RobotSpec, get_robot
from blinkmimic.rotations import mat_to_quat, mm3, mv3, yaw_mat
from blinkmimic.sharding import evaluation_shards
from blinkmimic.tacdfm import (
    PAD_COUNT, PAD_WIDTH, WRIST_HISTORY_DIM, reconstruction_errors, reconstruction_proprio, reconstruction_target,
)


def transfer_dr(target: RobotSpec, source: RobotSpec, parts: str = "all") -> RobotSpec:
    """``source``'s randomization and/or sensing on ``target``. PD-gain ranges are given per actuator group,
    so each target group takes the range of the source entry that covers most of its joints."""
    if parts == "sensing":
        return dataclasses.replace(target, sensing=source.sensing)
    if parts == "dynamics":
        return dataclasses.replace(transfer_dr(target, source), sensing=target.sensing)
    if target.name == source.name:
        return target
    src_acts = source.robot_cfg().articulation.actuators
    tgt_acts = target.robot_cfg().articulation.actuators
    joints = lambda act, names: {n for n in names if any(re.fullmatch(p, n) for p in act.target_names_expr)}  # noqa: E731
    entries = [(set().union(*(joints(src_acts[i], source.joint_names) for i in ids)), kp, kd) for ids, kp, kd in source.dr.pd_gain_scale]
    groups: dict[int, list[int]] = {}
    for i, act in enumerate(tgt_acts):
        tj = joints(act, target.joint_names)
        best = max(range(len(entries)), key=lambda e: len(tj & entries[e][0]))
        groups.setdefault(best, []).append(i)
    pd = tuple((tuple(ids), entries[e][1], entries[e][2]) for e, ids in sorted(groups.items()))
    dr = dataclasses.replace(source.dr, pd_gain_scale=pd)
    return dataclasses.replace(target, dr=dr, sensing=source.sensing, com_range=source.com_range)


torch.backends.cuda.matmul.allow_tf32 = True
torch.manual_seed(args.seed)
dev = "cuda:0"
robot = get_robot(args.robot)
loaded_checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True) if args.ckpt else None
if args.nominal_from_hold50:
    loaded_checkpoint = checkpoint_for_nominal_commands(loaded_checkpoint, args.human_command_dir)
phase3 = loaded_checkpoint["args"] if loaded_checkpoint is not None else vars(args)
blind_actor = bool(phase3.get("blind_actor", False))
physical_tactile = bool(phase3.get("tacdfm", False))
tactile_v2 = bool(phase3.get("tacdfm_v2", False))
dual_dr = bool(phase3.get("dual_dr", False))
perturbation = ObjectCommandPerturbation(args.object_mass_scale, args.object_friction_scale, args.command_bias_seed)
if args.mass_sensitivity and not (args.diagnose_tacdfm and tactile_v2 and not phase3.get("tacdfm_scale")):
    raise ValueError("--mass_sensitivity requires Phase 3.5 H3 diagnostics")
if args.dr_from:
    robot = transfer_dr(robot, robot if args.dr_from == "self" else get_robot(args.dr_from), args.dr_parts)
    print("pd_gain_scale on this robot:", robot.dr.pd_gain_scale)
kin = Kinematics(robot, dev)
files = sorted(glob.glob(os.path.join(args.motion_dir or robot.motion_dir, robot.motion_glob)))
motion_shards = evaluation_shards(files, args.eval_asset_limit) if args.object_mjcf_dir else [files]


def make_evaluation_env(files):
    motion = MotionLib(files, kin, dev, robot.load_motion)
    if args.human_command_dir:
        motion.load_human_commands(args.human_command_dir)
    object_mjcfs = resolve_object_mjcfs(args.object_mjcf_dir, motion.clip_object_ids, args.dynamic_object)
    context_mjcfs = resolve_context_mjcfs(args.context_manifest, motion.names)
    object_count = len(object_mjcfs) if object_mjcfs is not None else int(args.object_mjcf is not None)
    object_count += len(set(context_mjcfs.values()))
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev),
              XiLayout(robot, dev, object_dr=dual_dr).dim, robot.sensing, cfg=RewardCfg(profile=args.reward_profile),
              include_root_position_error=robot.include_root_position_error, wrist_residual=args.wrist_residual,
              proprio_only=blind_actor)
    return TrackingSim(make_sim(robot, object_count=object_count), len(files) * args.repeats, robot, motion, mdp,
                       dev, eval_mode=True, randomize=args.dr_from is not None,
                       object_mjcf=args.object_mjcf, dynamic_object=args.dynamic_object, object_mjcfs=object_mjcfs,
                       object_ref_velocity=args.object_ref_velocity, action_mode=args.action_mode,
                       residual_scale=args.action_residual_scale, residual_clip=args.action_residual_clip,
                       residual_ema=.5 if args.action_residual_ema is None else args.action_residual_ema,
                       context_mjcfs=context_mjcfs, human_command_anchor=args.human_command_anchor,
                       eval_init_human_command=args.eval_init_human_command, physical_tactile=physical_tactile,
                       tactile_v2=tactile_v2, dual_dr=dual_dr, perturbation=perturbation)


@torch.no_grad()
def evaluate(env: TrackingSim, ck: dict | None, record: str | None = None, *, shard_stats=None) -> dict:
    motion, mdp = env.motion, env.mdp
    C, N = len(motion.names), env.num_envs
    clip_of = torch.arange(N, device=dev) % C
    a_ = ck["args"] if ck is not None else {
        "wrist_residual": args.wrist_residual, "causal_goal": True, "goal_frames": args.goal_frames or 5, "hist": 1,
    }
    tacdfm = bool(a_.get("tacdfm", False))
    if a_.get("blind_actor") and (not env.mdp.proprio_only or not a_.get("causal_goal")
                                 or env.motion.human_commands is None or env.human_anchor is not None
                                 or any(a_.get(flag) for flag in ("pi_object_state", "pi_object_error", "tactile_gru",
                                                                  "pi_object_rotation_goal", "pi_object_pose_goal"))):
        raise ValueError("Phase 3 requires an unanchored causal, object-blind Actor")
    if tacdfm and (not a_.get("blind_actor") or env.pad_sensor is None):
        raise ValueError("TacDFM requires the physical pad simulation and the blind proprioception path")
    if bool(a_.get("wrist_residual", False)) != args.wrist_residual:
        raise ValueError("checkpoint and evaluation must use the same --wrist_residual setting")
    if ck is not None and a_.get("action_residual_ema") is not None:
        trained_ema = float(a_["action_residual_ema"])
        if args.action_residual_ema is not None and args.action_residual_ema != trained_ema:
            raise ValueError("checkpoint and evaluation must use the same action residual EMA")
        env.residual_ema = trained_ema
    limits = []
    for key, default in (("wrist_translation_limit", WRIST_TRANSLATION), ("wrist_rotation_limit", WRIST_ROTATION)):
        requested = getattr(args, key)
        saved = float(a_.get(key, default))
        if ck is not None and requested is not None and requested != saved:
            raise ValueError(f"checkpoint and evaluation must use the same --{key}")
        limits.append(saved if ck is not None or requested is None else requested)
    env.mdp.set_wrist_limits(*limits)
    commands = motion.human_commands
    if a_.get("human_command_sha256") and commands is None:
        raise ValueError("this checkpoint requires --human_command_dir")
    if "human_command_anchor" in a_ and bool(a_["human_command_anchor"]) != args.human_command_anchor:
        raise ValueError("checkpoint and evaluation must use the same human-command anchoring mode")
    if commands is not None:
        if a_.get("pi_object_error") or (a_.get("pi_object_state") and a_.get("tactile_gru")):
            raise ValueError("human-command Actor accepts object truth or touch independently, without teacher-relative object error")
        recorded = a_.get("human_command_sha256", {})
        if any(recorded[name] != digest for name, digest in commands.sha256.items() if name in recorded):
            raise ValueError("shared command cache differs from the one used by this checkpoint")
    motion.set_causal_goal(a_.get("causal_goal", False))
    motion.legacy_goal = ck is not None and a_.get("reference_layout") != "past_frames_3d_v4"
    rotation_goal = bool(a_.get("pi_object_rotation_goal", False))
    object_pose_goal = bool(a_.get("pi_object_pose_goal", False))
    if args.eval_init_human_command and (rotation_goal or object_pose_goal):
        raise ValueError("strict human-command evaluation cannot use reference-derived object goals")
    if rotation_goal and not args.dynamic_object:
        raise ValueError("an object rotation goal requires free-object evaluation")
    motion.set_object_rotation_goal(rotation_goal)
    if object_pose_goal and (not args.dynamic_object or not a_.get("pi_object_state") or a_.get("tactile_gru")):
        raise ValueError("object pose goals are only available to the privileged free-object Actor")
    motion.set_object_pose_goal(object_pose_goal)
    K, Hh = a_["goal_frames"], a_["hist"]
    if args.goal_frames is not None and args.goal_frames != K:
        raise ValueError("checkpoint and evaluation must use the same reference history length")
    tactile = bool(a_.get("tactile_gru", False))
    privileged_object = bool(a_.get("pi_object_state", False))
    limit_object_velocity = bool(a_.get("pi_object_velocity_tanh", False))
    privileged_error = bool(a_.get("pi_object_error", False))
    privileged_object = privileged_object or privileged_error
    tactile_z_dim = int(a_.get("tactile_z_dim", 32))
    kinematics_only = bool(a_.get("tacdfm_scale", False))
    tactile_hidden = int(a_.get("tactile_hidden", 128))
    networks.AMP_DTYPE = torch.bfloat16 if a_.get("amp", "none") == "bf16" else None
    widths = lambda key, default: tuple(int(x) for x in a_.get(key, default).split(","))  # noqa: E731
    pi, weights = None, "zero_residual"
    decoder = None
    if ck is not None:
        pi = Policy(mdp.obs_dim, env.goal_dim(K), mdp.action_dim, hist=Hh,
                    enc_hidden=widths("enc_hidden", "2048,1024,512,256"), dec_hidden=widths("dec_hidden", "2048,1024,512,256"),
                    context_dim=tactile_z_dim if tactile or tacdfm else 0,
                    context_input_dim=mdp.obs_dim + TACTILE_DIM if tactile else 0,
                    context_hidden=tactile_hidden, context_z_dim=tactile_z_dim,
                    context_target_dim=13, object_state_dim=13 if privileged_object else 0, physical_tactile=tacdfm,
                    tactile_v2=bool(a_.get("tacdfm_v2", False)),
                    **policy_kwargs(a_, robot)).to(dev)  # fmt: skip
        weights = "pi_live" if args.live_policy else "pi"
        if weights not in ck:
            raise ValueError(f"checkpoint does not contain {weights}")
        pi.load_state_dict(ck[weights])
        pi.eval()
    if args.diagnose_tacdfm:
        if args.repeats != 1:
            raise ValueError("--diagnose_tacdfm requires one rollout per clip")
        if not tacdfm:
            raise ValueError("--diagnose_tacdfm requires the paired TacDFM Actor and reconstruction weights")
        proprio_width = mdp.obs_dim + (WRIST_HISTORY_DIM if kinematics_only else 0)
        decoder = TacReconstruction(proprio_width * Hh, tactile_z_dim, kinematics_only=kinematics_only).to(dev)
        decoder.load_state_dict(ck["rec_live" if args.live_policy else "rec"])
        decoder.eval()
    h3_errors, h3_masks, mass_observations = [], [], []
    ids = torch.arange(N, device=dev)
    env.done_eval[:] = False
    env.failed_eval[:] = False
    env.reset(ids, motion.clip_start[clip_of].clone())
    clip_end = motion.clip_end[clip_of]
    ret = torch.zeros(N, device=dev)
    steps = torch.zeros(N, device=dev)
    hist = None
    wrist_history = ()
    tactile_hist = None
    tactile_hidden_state = None
    object_hist = None
    traj = {"root_p": [], "root_quat": [], "q": [], "f": [], "alive": []}
    dynamic_object_eval = bool(args.dynamic_object and env.objects and motion.object_p is not None)
    if record and dynamic_object_eval:
        traj["object_q"] = []
    if privileged_object and not dynamic_object_eval:
        raise ValueError("privileged Actor evaluation requires a dynamic object")
    if args.success_criterion == "mt" and not dynamic_object_eval:
        raise ValueError("strict MT evaluation requires --dynamic_object and object metadata in every motion clip")
    strict_sites = motion.evaluation_site_p is not None and bool(motion.evaluation_tip_indices) and bool(motion.evaluation_keypoint_indices)
    if args.success_criterion == "mt" and not strict_sites:
        raise ValueError(f"{robot.name} does not define evaluation fingertip and keypoint sites")
    object_failed = torch.zeros(N, dtype=torch.bool, device=dev)
    object_early_failed = torch.zeros(N, dtype=torch.bool, device=dev)
    first_object_early_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    object_max_pos = torch.zeros(N, device=dev)
    object_max_rot = torch.zeros(N, device=dev)
    object_rot_threshold_rad = torch.deg2rad(torch.tensor(OBJECT_ROT_SUCCESS_DEG, device=dev))
    metric_count = torch.zeros(N, device=dev)
    object_pos_sum = torch.zeros(N, device=dev)
    object_rot_sum = torch.zeros(N, device=dev)
    tip_sum = torch.zeros(N, device=dev)
    keypoint_sum = torch.zeros(N, device=dev)
    contact_frames = torch.zeros(N, device=dev)
    last_contact = torch.zeros(N, dtype=torch.bool, device=dev)
    contact_d2_sum = torch.zeros(N, device=dev)
    contact_d2_count = torch.zeros(N, device=dev)
    phase_sums = torch.zeros(4, device=dev, dtype=torch.float64)
    phase_counts = torch.zeros(4, device=dev, dtype=torch.long)
    phases = torch.arange(4, device=dev)[:, None]
    jitter_count = torch.zeros(N, device=dev)
    wrist_d2_sum = torch.zeros(N, device=dev)
    finger_d2_sum = torch.zeros(N, device=dev)
    initial = env.state()
    previous_p, previous_q = initial[0].clone(), initial[4].clone()
    previous_dp, previous_dq = torch.zeros_like(previous_p), torch.zeros_like(previous_q)
    if record and dynamic_object_eval:
        traj["object_pos_error"] = []
        traj["object_rot_error"] = []

    def active_object_q() -> torch.Tensor:
        q_all = torch.stack([env.sim.data.qpos[:, obj.indexing.free_joint_q_adr] for obj in env.objects], 1)
        gather = env.active_object_index.view(N, 1, 1).expand(-1, 1, 7)
        return q_all.gather(1, gather).squeeze(1)

    def anchored_reference(points: torch.Tensor, frames: torch.Tensor, S) -> torch.Tensor:
        """Anchor reference hand sites to the current root using the same convention as the reward."""
        p, R = S[0], S[1]
        rp, rR = motion.root_p[frames], motion.root_R[frames]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        return anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), points[frames] - rp.unsqueeze(-2))

    def accumulate_metrics(frames: torch.Tensor, alive: torch.Tensor, step_index: torch.Tensor,
                           S, save: bool = False) -> None:
        """Accumulate post-grace clip means and the separate 20 cm early-failure flag."""
        frames = frames.clamp(max=motion.num_frames - 1)
        valid = alive & (step_index >= args.mt_grace_steps)
        dp, dq = S[0] - previous_p, S[4] - previous_q
        jitter_valid = alive & (step_index >= 2)
        wrist_d2 = (dp - previous_dp).norm(dim=-1)
        wrist_d2_sum.add_(torch.where(jitter_valid, wrist_d2, 0.0))
        contact_d2_valid = jitter_valid & last_contact
        contact_d2_sum.add_(torch.where(contact_d2_valid, wrist_d2, 0.0))
        contact_d2_count.add_(contact_d2_valid)
        phase_mask = (phases == step_index.long() % 4) & alive & (step_index > 0)
        phase_sums.add_(torch.where(phase_mask, dp.norm(dim=-1) * 1000, 0.0).sum(-1, dtype=torch.float64))
        phase_counts.add_(phase_mask.sum(-1))
        finger_d2_sum.add_(torch.where(jitter_valid, (dq - previous_dq).abs().mean(dim=-1), 0.0))
        jitter_count.add_(jitter_valid)
        mask = alive.unsqueeze(-1)
        previous_p.copy_(torch.where(mask, S[0], previous_p))
        previous_q.copy_(torch.where(mask, S[4], previous_q))
        previous_dp.copy_(torch.where(mask, dp, previous_dp))
        previous_dq.copy_(torch.where(mask, dq, previous_dq))
        if dynamic_object_eval:
            object_q = active_object_q()
            ref_object_p = motion.object_p[frames] + env.scene.env_origins
            ref_object_q = mat_to_quat(motion.object_R[frames])
            pos_error = torch.linalg.vector_norm(object_q[:, :3] - ref_object_p, dim=-1)
            quat_dot = torch.abs((object_q[:, 3:7] * ref_object_q).sum(-1)).clamp(0.0, 1.0)
            rot_error = 2.0 * torch.acos(quat_dot)
            object_max_pos.copy_(torch.maximum(object_max_pos, torch.where(alive, pos_error, 0.0)))
            object_max_rot.copy_(torch.maximum(object_max_rot, torch.where(alive, rot_error, 0.0)))
            if not args.no_object_early_fail:
                early = valid & (pos_error > args.object_early_fail_m)
                first_object_early_step.copy_(torch.where(
                    (first_object_early_step < 0) & early, step_index.long(), first_object_early_step
                ))
                object_early_failed.logical_or_(early)
            object_pos_sum.add_(torch.where(valid, pos_error, 0.0))
            object_rot_sum.add_(torch.where(valid, rot_error, 0.0))
            if save:
                traj["object_pos_error"].append(pos_error.cpu())
                traj["object_rot_error"].append(rot_error.cpu())
        if strict_sites:
            current_sites = kin.evaluation_sites(*S)
            reference_sites = anchored_reference(motion.evaluation_site_p, frames, S)
            tip_error = torch.linalg.vector_norm(
                current_sites[:, motion.evaluation_tip_indices] - reference_sites[:, motion.evaluation_tip_indices], dim=-1
            ).mean(-1)
            keypoint_error = torch.linalg.vector_norm(
                current_sites[:, motion.evaluation_keypoint_indices] - reference_sites[:, motion.evaluation_keypoint_indices], dim=-1
            ).mean(-1)
            tip_sum.add_(torch.where(valid, tip_error, 0.0))
            keypoint_sum.add_(torch.where(valid, keypoint_error, 0.0))
        metric_count.add_(valid.float())

    def append_wrist_history(S, previous):
        if not kinematics_only:
            return ()
        if not previous:
            return tuple(x.unsqueeze(1).expand(-1, Hh, *x.shape[1:]) for x in S[:2])
        return tuple(torch.cat((h[:, 1:], x.unsqueeze(1)), dim=1) for h, x in zip(previous, S[:2]))

    def record_reconstruction(S, obs_hist, wrist_hist, context, touch, valid):
        pred = decoder(context, reconstruction_proprio(pi.obs_norm(obs_hist), *wrist_hist))
        pred = pred * decoder.target_norm.std() + decoder.target_norm.mean
        properties = None if kinematics_only else env.tactile_object_properties()
        target = reconstruction_target(S, env.object_state(), properties)
        h3_errors.append(reconstruction_errors(pred, target))
        h3_masks.append(valid & (touch.view(N, PAD_COUNT, PAD_WIDTH)[..., 0] > .5).any(-1))
        if args.mass_sensitivity:
            local_frame = env.f - motion.clip_start[clip_of]
            mass_observations.append((local_frame.clone(), pred[:, 15].exp(), target[:, 15].exp()))

    while not bool(env.done_eval.all()):
        S = env.state()
        alive = ~env.done_eval.clone()
        if pi is None:
            a = torch.zeros_like(env.a_prev)
        else:
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            context = None
            if tactile:
                touch = env.tactile_obs()
                tactile_hist = touch.unsqueeze(1).repeat(1, Hh, 1) if tactile_hist is None else torch.cat((tactile_hist[:, 1:], touch.unsqueeze(1)), 1)
                context = pi.encode_context(torch.cat((hist, tactile_hist), -1))[0]
            if tacdfm:
                touch = env.tactile_obs()
                tactile_hidden_state, context = pi.tactile_encoder.step(touch, tactile_hidden_state)
            if privileged_object:
                raw_obj = env.object_state()
                obj = (flashdex_object_error_features(S, raw_obj, env.f, motion) if privileged_error
                       else flashdex_object_features(raw_obj, limit_velocity=limit_object_velocity))
                object_hist = obj.unsqueeze(1).repeat(1, Hh, 1) if object_hist is None else torch.cat((object_hist[:, 1:], obj.unsqueeze(1)), 1)
            a = pi(hist, env.command_goal(K), context=context, object_hist=object_hist)
            if decoder is not None:
                wrist_history = append_wrist_history(S, wrist_history)
                record_reconstruction(S, hist, wrist_history, context, touch, alive)
        accumulate_metrics(env.f, alive, steps, S, save=bool(record))
        if record:
            traj["root_p"].append(S[0].cpu()), traj["root_quat"].append(mat_to_quat(S[1]).cpu())
            traj["q"].append(S[4].cpu()), traj["f"].append(env.f.cpu()), traj["alive"].append(alive.cpu())
            if dynamic_object_eval:
                traj["object_q"].append(active_object_q().cpu())
        out = env.step(a)
        if dynamic_object_eval:
            last_contact.copy_(out["contact_any"] if "contact_any" in out else out["tactile1"].bool().any(dim=-1))
            contact_frames.add_(alive & last_contact)
        ret += torch.where(alive, out["r"], 0.0)
        steps += alive.float()
        # Include the final post-step state, which has no subsequent loop iteration.
        finished = alive & env.done_eval.clone()
        if bool(finished.any()):
            final_state = env.state()
            accumulate_metrics(env.f.clone(), finished, steps, final_state)
            if decoder is not None:
                final_touch = env.tactile_obs()
                final_hist = torch.cat((hist[:, 1:], env.observe().unsqueeze(1)), 1)
                _, final_context = pi.tactile_encoder.step(final_touch, tactile_hidden_state)
                final_wrist_history = append_wrist_history(final_state, wrist_history)
                record_reconstruction(final_state, final_hist, final_wrist_history, final_context, final_touch, finished)
        env.f = torch.minimum(env.f, clip_end - 1)  # finished clips keep stepping; keep f+1 in range
    clip_len = motion.clip_len[clip_of]
    norm = ret / ((clip_len - 1).float() * MAX_STEP_REWARD)
    norm_c = norm.view(args.repeats, C).mean(0)
    fail_c = env.failed_eval.view(args.repeats, C).float().mean(0)
    count_safe = metric_count.clamp_min(1.0)
    object_pos_mean = object_pos_sum / count_safe
    object_rot_mean = object_rot_sum / count_safe
    tip_mean = tip_sum / count_safe
    keypoint_mean = keypoint_sum / count_safe
    valid_metrics = metric_count > 0
    object_ok = dynamic_object_eval & valid_metrics & ~object_early_failed \
        & (object_pos_mean <= OBJECT_POS_SUCCESS_M) & (object_rot_mean <= object_rot_threshold_rad)
    mt_ok = object_ok & ~env.failed_eval & (tip_mean <= TIP_SUCCESS_M) & (keypoint_mean <= KEYPOINT_SUCCESS_M)
    selected_ok = mt_ok if args.success_criterion == "mt" else object_ok
    object_failed = ~object_ok
    object_fail_c = object_failed.view(args.repeats, C).float().mean(0)
    task_failed = ~selected_ok
    task_fail_c = task_failed.view(args.repeats, C).float().mean(0)
    mt_c = mt_ok.view(args.repeats, C).float().mean(0)
    obj_c = object_ok.view(args.repeats, C).float().mean(0)
    early_steps_c = first_object_early_step.view(args.repeats, C)
    wrist_d2_mm = (wrist_d2_sum / jitter_count.clamp_min(1)) * 1000
    finger_d2_deg = torch.rad2deg(finger_d2_sum / jitter_count.clamp_min(1))
    hand_contact_frac = contact_frames / (clip_len - 1).clamp_min(1)
    clip_metrics = {
        motion.names[i]: {
            "object_pos_m": float(object_pos_mean.view(args.repeats, C)[:, i].mean().item()),
            "object_rot_deg": float(torch.rad2deg(object_rot_mean.view(args.repeats, C)[:, i]).mean().item()),
            "tip_m": float(tip_mean.view(args.repeats, C)[:, i].mean().item()),
            "keypoint_m": float(keypoint_mean.view(args.repeats, C)[:, i].mean().item()),
            "wrist_d2_mm": float(wrist_d2_mm.view(args.repeats, C)[:, i].mean().item()),
            "wrist_d2_contact_mm": (
                float(contact_d2_sum.view(args.repeats, C)[:, i].sum().item()) * 1000
                / float(contact_d2_count.view(args.repeats, C)[:, i].sum().item())
                if bool(contact_d2_count.view(args.repeats, C)[:, i].any()) else None
            ),
            "finger_d2_deg": float(finger_d2_deg.view(args.repeats, C)[:, i].mean().item()),
            "contact_frames": int(contact_frames.view(args.repeats, C)[:, i].min().item()),
            "hand_contact_frac": float(hand_contact_frac.view(args.repeats, C)[:, i].mean().item()),
            "mt_rate": float(mt_c[i].item()),
            "mt_obj_rate": float(obj_c[i].item()),
            "early_fail": bool(object_early_failed.view(args.repeats, C)[:, i].any().item()),
            "early_fail_step": (
                int(early_steps_c[:, i][early_steps_c[:, i] >= 0].min().item())
                if bool((early_steps_c[:, i] >= 0).any()) else None
            ),
        }
        for i in range(C)
    }
    res = {
        "policy_weights": weights,
        "reward_profile": args.reward_profile,
        "object_ref_velocity": args.object_ref_velocity,
        "success_criterion": args.success_criterion,
        "mt_grace_steps": args.mt_grace_steps,
        "norm_return": norm.mean().item(),
        "norm_return_framew": (ret.sum() / ((clip_len - 1).sum() * MAX_STEP_REWARD)).item(),
        "wrist_d2_mm": wrist_d2_mm.mean().item(),
        "finger_d2_deg": finger_d2_deg.mean().item(),
        # Backward-compatible fields: these are tracking-only and do not imply task success.
        "n_failed": int(env.failed_eval.sum().item()),
        "fail_rate": env.failed_eval.float().mean().item(),
        "failed": [motion.names[i] for i in (fail_c > 0).nonzero().flatten().tolist()],
        "per_clip": {motion.names[i]: round(norm_c[i].item(), 4) for i in range(C)},
        "per_clip_fail_rate": {motion.names[i]: round(fail_c[i].item(), 3) for i in range(C) if fail_c[i] > 0},
        "n_tracking_failed": int(env.failed_eval.sum().item()),
        "n_object_failed": int(object_failed.sum().item()) if dynamic_object_eval else 0,
        "n_task_failed": int(task_failed.sum().item()),
        "task_success_rate": float((~task_failed).float().mean().item()),
        "sr_mt": float(mt_ok.float().mean().item()),
        "sr_mt_obj": float(object_ok.float().mean().item()),
        "object_failed": [motion.names[i] for i in (object_fail_c > 0).nonzero().flatten().tolist()],
        "task_failed": [motion.names[i] for i in (task_fail_c > 0).nonzero().flatten().tolist()],
        "object_early_failed": [motion.names[i] for i in (object_early_failed.view(args.repeats, C).any(0)).nonzero().flatten().tolist()],
        "per_clip_mt_rate": {motion.names[i]: round(mt_c[i].item(), 3) for i in range(C)},
        "per_clip_mt_obj_rate": {motion.names[i]: round(obj_c[i].item(), 3) for i in range(C)},
        "per_clip_metrics": clip_metrics,
    }
    phase_totals, phase_steps = phase_sums.cpu().numpy(), phase_counts.cpu().numpy()
    contact_d2 = [row["wrist_d2_contact_mm"] for row in clip_metrics.values() if row["wrist_d2_contact_mm"] is not None]
    res.update(wrist_smoothness(phase_totals, phase_steps, contact_d2))
    if shard_stats is not None:
        shard_stats.update(nominal_steps=int((clip_len - 1).sum()), phase_sums=phase_totals,
                           phase_counts=phase_steps, contact_d2=contact_d2)
    if commands is not None:
        res["human_command_sha256"] = commands.sha256
        res["human_command_anchor"] = args.human_command_anchor
        res["eval_init_human_command"] = args.eval_init_human_command
        res["wrist_translation_limit"], res["wrist_rotation_limit"] = limits
    if env.object_command_dr is not None:
        res["evaluation_dr"] = dict(mass_scale=perturbation.mass, friction_scale=perturbation.friction,
                                    command_bias_seed=perturbation.command_seed,
                                    command_bias_by_clip=dict(zip(motion.names, env.command_bias[:C].tolist())))
    if decoder is not None:
        names = ("position_cm", "orientation_deg", "linear_velocity_mps", "angular_velocity_radps")
        if not kinematics_only:
            names += ("mass_relative_pct", "inertia_log_error")
        errors, mask = torch.stack(h3_errors), torch.stack(h3_masks)
        selected = errors[mask]
        if not bool(torch.isfinite(selected).all()):
            raise FloatingPointError("nonfinite reconstruction error on a physical contact frame")
        errors_np = selected.cpu().numpy()
        res["tacdfm_h3"] = dict(contact_frames=int(mask.sum()), clips_with_contact=int(mask.any(0).sum()),
                               contact_frames_by_clip=dict(zip(motion.names, mask.sum(0).tolist())),
                               metrics=contact_error_metrics(names, errors_np))
        if shard_stats is not None:
            shard_stats["h3_errors"] = errors_np
        if args.mass_sensitivity:
            frames, predictions, targets = (torch.stack(v) for v in zip(*mass_observations))
            res["h3_mass_samples"] = {
                name: dict(frame=frames[:, i][mask[:, i]].tolist(),
                           predicted_mass_kg=predictions[:, i][mask[:, i]].tolist(),
                           actual_mass_kg=targets[:, i][mask[:, i]].tolist())
                for i, name in enumerate(motion.names)
            }
    if dynamic_object_eval:
        res["object_pos_threshold_m"] = OBJECT_POS_SUCCESS_M
        res["object_rot_threshold_deg"] = OBJECT_ROT_SUCCESS_DEG
        res["object_early_fail_m"] = None if args.no_object_early_fail else args.object_early_fail_m
        res["tip_threshold_m"] = TIP_SUCCESS_M
        res["keypoint_threshold_m"] = KEYPOINT_SUCCESS_M
        res["max_object_pos_error_m"] = float(object_max_pos.max().item())
        res["max_object_rot_error_deg"] = float(torch.rad2deg(object_max_rot).max().item())
    if record:
        np.savez_compressed(record, names=np.array(motion.names), object_ids=np.array(motion.clip_object_ids),
                            ref_object_p=motion.object_p.cpu().numpy(), ref_object_R=motion.object_R.cpu().numpy(),
                            **{k: torch.stack(v).numpy() for k, v in traj.items()},
                            ref_root_p=motion.root_p.cpu().numpy(), ref_root_R=motion.root_R.cpu().numpy(), ref_q=motion.q.cpu().numpy(),
                            clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy())  # fmt: skip
    return res



env = make_evaluation_env(files) if len(motion_shards) == 1 and not args.prepare_only else None


def evaluate_all(ck, record=None):
    if env is not None:
        return evaluate(env, ck, record)
    results, stats, records = [], [], []
    with TemporaryDirectory(prefix="blinkmimic-shard-record-") as tmp:
        for subset in motion_shards:
            shard = make_evaluation_env(subset)
            stat = {}
            path = str(Path(tmp) / f"{len(results)}.npz") if record else None
            results.append(evaluate(shard, ck, path, shard_stats=stat))
            stats.append(stat)
            records.append(path)
            del shard
            gc.collect()
            torch.cuda.empty_cache()
        if record:
            merge_traces(records, record, starts="clip_start", lengths="clip_len", frames="f",
                         time_fields=("root_p", "root_quat", "q", "alive", "object_q",
                                      "object_pos_error", "object_rot_error"),
                         clip_fields=("object_ids",), refs=("ref_object_p", "ref_object_R",
                                                           "ref_root_p", "ref_root_R", "ref_q"),
                         repeats=args.repeats)
    return merge_evaluations(results, stats)


def run_cli():
    if args.zero_residual:
        res = evaluate_all(None, args.record)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        sys.exit(0)
    if args.ckpt:
        res = evaluate_all(loaded_checkpoint, args.record)
        print(json.dumps({k: v for k, v in res.items() if k != "per_clip"}, indent=1))
        if args.record is None and (args.dr_from or args.repeats > 1):
            tag = f"dr-{args.dr_from or 'none'}{'' if args.dr_parts == 'all' else '-' + args.dr_parts}_x{args.repeats}"
            json.dump(res, open(args.ckpt.replace(".pt", f"_eval_{tag}.json"), "w"), indent=1)
        sys.exit(0)
    out_csv = os.path.join(args.run_dir, "strict_eval.csv")
    done = set()
    if os.path.exists(out_csv):
        with open(out_csv) as stream:
            include_jitter = "wrist_d2_mm" in stream.readline().split(",")
            done = {int(line.split(",")[0]) for line in stream if line.strip()}
    else:
        include_jitter = True
        open(out_csv, "w").write(
            "iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,n_task_failed,"
            "task_success_rate,sr_mt,sr_mt_obj,failed,task_failed,object_early_failed,wrist_d2_mm,finger_d2_deg\n"
        )
    while True:
        ckpts = sorted(glob.glob(os.path.join(args.run_dir, "ckpt_*.pt")))[:: args.every]
        todo = [c for c in ckpts if int(os.path.basename(c)[5:11]) not in done]
        for c in todo:
            it = int(os.path.basename(c)[5:11])
            ck = torch.load(c, map_location=dev)
            t0 = time.time()
            res = evaluate_all(ck)
            line = (f"{it},{ck['wall_time'] / 3600:.4f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},"
                    f"{res['norm_return']:.4f},{res['norm_return_framew']:.4f},{res['n_failed']},{res['n_task_failed']},"
                    f"{res['task_success_rate']:.4f},{res['sr_mt']:.4f},{res['sr_mt_obj']:.4f},"
                    f"{'|'.join(res['failed'])},{'|'.join(res['task_failed'])},{'|'.join(res['object_early_failed'])}")
            if include_jitter:
                line += f",{res['wrist_d2_mm']:.6g},{res['finger_d2_deg']:.6g}"
            line += "\n"
            open(out_csv, "a").write(line)
            json.dump(res, open(c.replace(".pt", "_eval.json"), "w"), indent=1)
            print(f"[eval] it {it} ({ck['wall_time'] / 3600:.2f} h): norm return {res['norm_return']:.4f}, "
                  f"tracking_failed {res['n_failed']}/{len(files)}, task_success {res['task_success_rate']:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            done.add(it)
        if not args.watch:
            break
        time.sleep(60)


if not args.prepare_only:
    run_cli()
