"""SuperMimic training (SuperMimic paper, Algorithm A.1): collect -> fit world model -> BPTT policy + critic update."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

parser = argparse.ArgumentParser()
parser.add_argument("--robot", type=str, default="g1", help="robot package under blinkmimic/ (g1)")
parser.add_argument("--device", choices=["cuda:0", "cpu"], default="cuda:0",
                    help="use CPU for a short functional smoke test when no GPU is available")
parser.add_argument("--num_envs", type=int, default=4096)
parser.add_argument("--objects_per_shard", type=int, default=0,
                    help="use a single-device training pool with at most this many assets per scene (1–50)")
parser.add_argument("--shared_compile_cache", help="persistent, writable cache directory for Inductor and Warp")
parser.add_argument("--iterations", type=int, default=320_000)
parser.add_argument("--buffer_steps", type=int, default=1000)
parser.add_argument("--utd", type=float, default=0.4, help="updates per vectorized simulator step")
parser.add_argument("--horizon", type=int, default=32)
parser.add_argument("--horizon_start", type=int, default=None)
parser.add_argument("--horizon_ramp_iters", type=int, default=0)
parser.add_argument("--goal_frames", type=int, default=None, help="defaults to 5 for a kinematic wrist and 10 otherwise")
parser.add_argument("--causal_goal", action="store_true",
                    help="use only the current reference frame and backward differences in policy goals")
parser.add_argument("--hist", type=int, default=10)
parser.add_argument("--wm_window", type=int, default=8)
parser.add_argument("--wm_failure_frac", type=float, default=0.0)
parser.add_argument("--wm_failure_horizon", type=int, default=16)
parser.add_argument("--wm_batches", type=int, default=10)
parser.add_argument("--wm_batch", type=int, default=2048)
parser.add_argument("--pi_batch", type=int, default=4096)
parser.add_argument("--lr", type=float, default=2e-4)
parser.add_argument("--gamma", type=float, default=0.99)
parser.add_argument("--lam", type=float, default=0.95)
parser.add_argument("--action_noise", type=float, default=0.1)
parser.add_argument("--wrist_action_noise", type=float, default=0.06,
                    help="exploration logit standard deviation on the six wrist dimensions")
parser.add_argument("--critic_epochs", type=int, default=5)
parser.add_argument("--critic_minibatches", type=int, default=4)
parser.add_argument("--critic_hidden", default="256,128")
# ---- InstantTrack options (defaults reproduce SuperMimic) ----
parser.add_argument("--wm_hidden", type=str, default="2048,2048,2048", help="world-model MLP widths")
parser.add_argument("--enc_hidden", type=str, default="2048,1024,512,256", help="motion-encoder MLP widths")
parser.add_argument("--dec_hidden", type=str, default="2048,1024,512,256", help="shared-decoder MLP widths")
parser.add_argument("--no_sync", action="store_true", help="remove host-device synchronizations from the update loop")
parser.add_argument("--fail_reset", type=float, default=0.0,
                    help="share of resets sampled one bin before recent termination points (anti-forgetting of hard clips)")
parser.add_argument("--fused_adam", action="store_true", help="fused Adam kernels and a compiled critic update")
parser.add_argument("--pi_beta1", type=float, default=0.9, help="Adam beta1 of the policy (SHAC uses 0.7)")
parser.add_argument("--pi_clip_value", type=float, default=0.1, help="element-wise policy gradient clip after the norm clip (<= 0: off)")
parser.add_argument("--fused_rot", action="store_true", help="elementwise 3x3 products (fused by torch.compile) instead of cuBLAS bmm")
parser.add_argument("--compile_more", action="store_true",
                    help="also compile the per-sim-step MDP heads (reward, termination, obs, goal), the WM normalizer inputs, and the critic bootstrap")  # fmt: skip
parser.add_argument("--pi_ema", type=float, default=0.0,
                    help="Polyak average of the policy weights (decay per update); checkpoints store the average as 'pi'")  # fmt: skip
parser.add_argument("--warmup_steps", type=int, default=64, help="sim steps before any update")
parser.add_argument("--contact_reward", type=float, default=0.0,
                    help="weight of the contact-matching / anti-slip reward term in imagination (evaluation reward unchanged)")
parser.add_argument("--reward_profile", type=str, default="blinkmimic", choices=["blinkmimic", "wuji_v1"],
                    help="analytic reward profile. blinkmimic is the baseline; wuji_v1 is an isolated hand-object A/B")
# ---- method changes of this release (defaults = SuperMimic baseline; scripts/train.sh sets the released recipe) ----
parser.add_argument("--wm_structured", action="store_true",
                    help="semi-implicit world model: velocity increments + position corrections on top of the trapezoidal drift")
parser.add_argument("--wm_object_rotation_geometry", action="store_true",
                    help="encode dynamic object orientation continuously and compose relative rotations")
parser.add_argument("--object_sdf_cache", type=str, default=None, help="cache of training-only object grids")
parser.add_argument("--wm_mirror", type=float, default=0.0,
                    help="share of each world-model batch replaced by its left-right mirror image (physical symmetry; 0 = off)")
parser.add_argument("--pi_opt", type=str, default="adam", choices=["adam", "muon"],
                    help="policy optimizer: adam, or muon = Muon (Jordan et al. 2024) on the hidden weight matrices of the encoder and "
                         "decoder at Adam's update RMS (same lr), Adam on the first / last layers and vectors")
parser.add_argument("--wm_opt", type=str, default="adam", choices=["adam", "muon"],
                    help="world-model optimizer: adam, or muon = Muon on the hidden weight matrices of the world-model MLP (same "
                         "scheme as --pi_opt muon), Adam elsewhere")
parser.add_argument("--wm_only_iters", type=int, default=500, help="world-model-only iterations at the start")
parser.add_argument("--critic_warmup_iters", type=int, default=0,
                    help="update world model and critic for this many rounds before starting policy updates")
parser.add_argument("--boot_grad_scale", type=float, default=1.0,
                    help="scale the policy gradient through the value estimate, preserving its forward value")
parser.add_argument("--bin_fix", action="store_true",
                    help="correct per-bin reset statistics when several episodes of one step share a bin (env.py _bin_ema)")
parser.add_argument("--pi_lr_mult", type=float, default=1.0,
                    help="policy learning rate = --lr x this (world model and critic keep --lr)")
parser.add_argument("--critic_lr_mult", type=float, default=1.0,
                    help="critic learning rate = --lr x this (world model keeps --lr)")
parser.add_argument("--lr_decay_ret", type=float, default=0.0,
                    help="progress-triggered decay of --pi_lr_mult (0 = off): once the logged training return (ep_ret_norm) "
                         "reaches this, the policy LR multiplier ramps linearly to 1 over --lr_decay_len iterations")
parser.add_argument("--lr_decay_len", type=int, default=300)
parser.add_argument("--lr_decay_by", type=int, default=0,
                    help="with --lr_decay_ret: start the decay at this iteration at the latest, also if the training return "
                         "has not reached --lr_decay_ret (0 = no deadline)")
parser.add_argument("--ref_contact_fix", action="store_true",
                    help="reference foot contact of the training contact reward from a per-clip calibrated floor "
                         "(height < 5th-percentile + 1.5 cm and horizontal speed < 0.5 m/s) instead of a fixed 4.5 cm")
parser.add_argument("--action_mode", type=str, default="legacy", choices=["legacy", "dex_residual"],
                    help="legacy: absolute joint target from alpha-scaled policy output; dex_residual: q_ref + clipped/EMA radian residual")
parser.add_argument("--wrist_residual", action="store_true",
                    help="prepend 3 wrist translation and 3 wrist rotation logits to the finger residual action")
parser.add_argument("--action_residual_scale", type=float, default=0.5, help="--action_mode dex_residual: residual = scale * tanh(a_net)")
parser.add_argument("--action_residual_clip", type=float, default=0.6, help="--action_mode dex_residual: residual clamp in radians")
parser.add_argument("--wrist_translation_limit", type=float, default=None, help="wrist residual translation envelope, metres")
parser.add_argument("--wrist_rotation_limit", type=float, default=None, help="wrist residual rotation envelope, radians")
parser.add_argument("--human_command_dir", type=str, default=None, help="unanchored, strictly causal human command cache")
parser.add_argument("--action_residual_ema", type=float, default=0.5, help="--action_mode dex_residual: residual EMA coefficient (0.5 = half new)")
parser.add_argument("--pi_ref_skip", action="store_true",
                    help="reference-action skip connection, a = (q_ref(f+1) - q0) / alpha + network output")
parser.add_argument("--eprobe_share", type=float, default=0.0,
                    help="evaluation-guided allocation (0 = off): this share of the resets goes to the --eprobe_win bins before "
                         "places where the deployed policy (EMA, deterministic, no randomization or noise) fails in a sweep over "
                         "all clips run every --eprobe_every iterations in a separate evaluation-mode simulator: one world per "
                         "--eprobe_tile frames of each clip, started a random lead in [--eprobe_lead_min, --eprobe_lead_max] "
                         "frames earlier on the reference")
parser.add_argument("--eprobe_tile", type=int, default=300)
parser.add_argument("--eprobe_lead_min", type=int, default=200)
parser.add_argument("--eprobe_lead_max", type=int, default=450)
parser.add_argument("--eprobe_every", type=int, default=250)
parser.add_argument("--eprobe_start", type=int, default=1250, help="first sweep (before it, nearly every probe fails and the focus is ~uniform)")
parser.add_argument("--eprobe_win", type=int, default=10, help="bins (1 s each) before a failure that receive the focus resets")
parser.add_argument("--eprobe_decay", type=float, default=0.5, help="per-sweep decay of the failure counts")
parser.add_argument("--eprobe_graph", action="store_true",
                    help="engineering: one sweep step (observation, policy, simulator step incl. MuJoCo Warp's solver loop, "
                         "bookkeeping) is replayed as a CUDA graph, without the per-step host check for all probes done "
                         "(the sweep always runs lead + tile steps, which every probe needs at most). Same computation; the "
                         "simulator is not bitwise reproducible either way")
parser.add_argument("--eprobe_async", type=int, default=0,
                    help="with --eprobe_graph: run each sweep on a side CUDA stream alongside training, this many sweep steps "
                         "launched per iteration, with a snapshot of the EMA policy taken when the sweep starts; its failures "
                         "update the focus distribution once the last step has run (ceil(steps / this) + 1 iterations later "
                         "instead of at once). 0 = off")
# ---- systems (wall-clock only; the same updates up to floating-point rounding) ----
parser.add_argument("--no_reuse_rollout_geometry", action="store_true",
                    help="ablation: recompute the world-model and tactile geometry separately")
parser.add_argument("--collect_graph", action="store_true",
                    help="engineering, with --graph_early: one collection step up to the episode ends (observation, policy "
                         "and action noise, simulator step incl. MuJoCo Warp's solver loop, reward, buffer write, normalizer "
                         "updates) is replayed as a CUDA graph; bin statistics and resets of ended episodes stay eager. Same "
                         "computation, different random stream")
parser.add_argument("--reset_masked", action="store_true",
                    help="engineering, with --collect_graph: the episode ends too (bin statistics, resets) as fixed-size masked "
                         "updates inside the collection graph, so a collection step has no host sync; the reset worlds get "
                         "the same values as with ids, random draws are made for all worlds")
parser.add_argument("--graph_early", action="store_true",
                    help="engineering, with --cuda_graph: the replay buffer keeps its fill level on the device and the updates "
                         "are captured at once instead of after the buffer is full (~375 iterations at --utd 0.4). Sampling "
                         "draws uniform floats scaled by the fill level instead of randint: same distribution, different "
                         "random stream")
parser.add_argument("--cuda_graph", action="store_true",
                    help="systems: capture one world-model update and one policy + critic update (forward, backward, optimizer, "
                         "EMA) as CUDA graphs once the replay buffer is full, then replay them (needs --no_sync --fused_adam)")
parser.add_argument("--lr_decay_iters", type=int, default=250_000)
parser.add_argument("--ckpt_every", type=int, default=2000)
parser.add_argument("--ckpt_first", type=int, default=None, help="first periodic checkpoint, defaults to --ckpt_every")
parser.add_argument("--ckpt_light", action="store_true", help="periodic checkpoints hold only the deployed policy (what the evaluators read), are written by a background thread, and last.pt is written only at the end (checkpoint I/O off the training clock)")
parser.add_argument("--ckpt_minutes", type=float, default=3.0, help="also checkpoint every n minutes of training wall-clock")
parser.add_argument("--max_hours", type=float, default=None, help="stop after this much training wall-clock")
parser.add_argument("--stop_file", type=str, default=None,
                    help="atomically save and stop at the next iteration boundary when this file exists")
parser.add_argument("--no_value_bootstrap", action="store_true",
                    help="train on finite-window imagined rewards without learned value bootstrapping")
parser.add_argument("--log_every", type=int, default=50)
parser.add_argument("--motion_dir", type=str, default=None, help="defaults to the robot's motion directory")
parser.add_argument("--object_mjcf", type=str, default=None,
                    help="reference or dynamic object MJCF (requires object metadata in NPZ motions)")
parser.add_argument("--object_mjcf_dir", type=str, default=None,
                    help="directory containing <object_id>/.isaac_usd/blinkmimic_{dynamic,reference}.xml")
parser.add_argument("--context_manifest", type=str, default=None,
                    help="CSV with clip and context_xml; fixture paths are relative to the working directory")
parser.add_argument("--dynamic_object", action="store_true",
                    help="use a free-root collidable object and leave it to physics after reset")
parser.add_argument("--object_ref_velocity", action="store_true",
                    help="initialize dynamic-object reset velocity from finite differences of the recorded object pose")
parser.add_argument("--task_object_fail_m", type=float, default=None,
                    help="terminate a dynamic training episode when object translation error exceeds this metres")
parser.add_argument("--task_object_fail_grace_steps", type=int, default=15,
                    help="steps after reset before --task_object_fail_m can terminate an episode")
parser.add_argument("--wm_object_state", action="store_true",
                    help="give the training world model and critic a privileged dynamic-object state slot; the Actor remains object-blind")
parser.add_argument("--pi_object_state", action="store_true",
                    help="give the Actor FlashDex-style privileged object fields as a history")
parser.add_argument("--pi_object_error", action="store_true",
                    help="give the Actor FlashDex-style current object tracking error and velocity as a history")
parser.add_argument("--tactile_gru", action="store_true",
                    help="encode a short six-channel simulation tactile history and train it with a privileged object-state auxiliary target")
parser.add_argument("--blind_actor", action="store_true", help="Phase 3 causal Actor without object-reference or object-state channels")
parser.add_argument("--tacdfm", action="store_true", help="enable Phase 3 physical touch, streaming context and real-buffer reconstruction")
parser.add_argument("--tacdfm_v2", action="store_true", help="use the 10-frame tactile encoder and expanded force head")
parser.add_argument("--tacdfm_scale", action="store_true", help="use 64D balanced kinematic reconstruction and trajectory modality dropout")
parser.add_argument("--dual_dr", action="store_true", help="randomize per-world object dynamics and the causal command")
parser.add_argument("--tactile_hidden", type=int, default=128)
parser.add_argument("--tactile_z_dim", type=int)
parser.add_argument("--tactile_aux_weight", type=float, default=1.0)
parser.add_argument("--object_rel_reward", type=float, default=0.0,
                    help="dense hand-object relative-position reward weight used only during training")
parser.add_argument("--object_rel_std", type=float, default=0.05,
                    help="standard deviation in metres for the hand-object relative-position reward")
parser.add_argument("--object_pose_reward", type=float, default=0.0,
                    help="bounded dynamic-object pose reward weight (position 3 cm, orientation 30 deg)")
parser.add_argument("--object_pose_mix", type=float, default=0.0,
                    help="move this share of the BlinkMimic tracking reward budget to object pose")
parser.add_argument("--object_pose_pos_std", type=float, default=0.03)
parser.add_argument("--object_pose_rot_std", type=float, default=0.5235987755982988)
parser.add_argument("--object_pose_harmonic", action="store_true",
                    help="Use the harmonic mean of the two scores in object_pose_mix")
parser.add_argument("--wuji_reward_scale", type=float, default=5.0,
                    help="numerical scale for reward_profile=wuji_v1, relative to the released per-step reward")
parser.add_argument("--wuji_action_smooth_weight", type=float, default=-0.05,
                    help="Wuji action-smooth penalty coefficient; default matches the reported reward composition")
parser.add_argument("--wuji_reward_std_mult", type=float, default=1.0,
                    help="multiplier for Wuji Gaussian reward widths; 1.0 keeps the reported thresholds")
parser.add_argument("--reward_term_log", action="store_true",
                    help="append reward-term means to train_log.csv for bounded reward diagnostics")
parser.add_argument("--log_dir", type=str, default=os.path.join(REPO, "logs", "run"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--resume", type=str, default=None)
parser.add_argument("--amp", type=str, default="bf16", choices=["none", "bf16"], help="autocast dtype for MLP matmuls")
parser.add_argument("--nonfinite_reset", action="store_true",
                    help="treat a non-finite dynamic episode as a terminal failed reset after sanitizing its replay transition")
args = parser.parse_args()
if min(args.wm_only_iters, args.critic_warmup_iters, args.wrist_action_noise, args.action_noise) < 0:
    parser.error("warmup lengths and action noise must be nonnegative")
if not 0 <= args.boot_grad_scale <= 1:
    parser.error("--boot_grad_scale must be in [0, 1]")
if args.ckpt_every <= 0 or (args.ckpt_first is not None and args.ckpt_first <= 0):
    parser.error("checkpoint iterations must be positive")
if args.horizon <= 0 or (args.horizon_start is not None and not 0 < args.horizon_start <= args.horizon):
    parser.error("horizon and initial horizon must be positive and ordered")
if args.horizon_ramp_iters < 0 or (args.horizon_ramp_iters and (args.horizon_start is None or args.horizon_ramp_iters < 3)):
    parser.error("a horizon ramp needs an initial horizon and at least three rounds")
if not 0 <= args.wm_failure_frac <= 1 or (args.wm_failure_frac and args.wm_failure_horizon < args.wm_window - 1):
    parser.error("failure sampling requires a fraction in [0, 1] and a horizon that fits the window")
args.wm_object_frame = "rigid_next_wrist" if args.wrist_residual else "current_wrist"

if args.object_mjcf and args.object_mjcf_dir:
    raise ValueError("pass either --object_mjcf or --object_mjcf_dir, not both")
if args.dynamic_object and not (args.object_mjcf or args.object_mjcf_dir):
    raise ValueError("--dynamic_object requires --object_mjcf or --object_mjcf_dir")
if args.context_manifest and not args.dynamic_object:
    raise ValueError("--context_manifest requires --dynamic_object")
if args.task_object_fail_m is not None and (not args.dynamic_object or args.task_object_fail_m <= 0):
    raise ValueError("--task_object_fail_m requires --dynamic_object and a positive threshold")
if args.task_object_fail_grace_steps < 0:
    raise ValueError("--task_object_fail_grace_steps must be non-negative")
if args.dynamic_object and args.object_rel_reward and not args.wm_object_state:
    raise ValueError("--object_rel_reward currently compares against the recorded object reference; leave it at 0 for dynamic runs")
if args.reward_profile == "wuji_v1" and args.object_rel_reward:
    raise ValueError("--reward_profile wuji_v1 cannot be combined with --object_rel_reward")
if args.reward_profile == "wuji_v1" and args.object_pose_reward:
    raise ValueError("--reward_profile wuji_v1 cannot be combined with --object_pose_reward")
if not 0.0 <= args.object_pose_mix < 1.0:
    raise ValueError("--object_pose_mix must be in [0, 1)")
if args.object_pose_mix and (args.reward_profile != "blinkmimic" or args.object_pose_reward
                             or not args.dynamic_object or not args.wm_object_state):
    raise ValueError("--object_pose_mix requires BlinkMimic with dynamic object state and no additive pose reward")
if args.object_pose_harmonic and not args.object_pose_mix:
    raise ValueError("--object_pose_harmonic requires --object_pose_mix")
if args.reward_profile == "wuji_v1" and args.dynamic_object and not args.wm_object_state:
    raise ValueError("--reward_profile wuji_v1 with dynamic objects requires --wm_object_state")
if args.reward_profile == "wuji_v1" and args.wuji_reward_scale <= 0:
    raise ValueError("--wuji_reward_scale must be positive")
if args.reward_profile == "wuji_v1" and args.wuji_reward_std_mult <= 0:
    raise ValueError("--wuji_reward_std_mult must be positive")
if args.reward_term_log and args.collect_graph:
    raise ValueError("--reward_term_log currently requires eager collection")
if args.wm_object_state and not args.dynamic_object:
    raise ValueError("--wm_object_state requires --dynamic_object")
if args.wm_object_rotation_geometry and not args.wm_object_state:
    raise ValueError("--wm_object_rotation_geometry requires --wm_object_state")
if args.pi_object_state and not args.dynamic_object:
    raise ValueError("--pi_object_state requires --dynamic_object")
if args.pi_object_state and not args.wm_object_state:
    raise ValueError("--pi_object_state requires --wm_object_state")
if args.pi_object_state and (args.cuda_graph or args.collect_graph or args.reset_masked or args.eprobe_share or args.eprobe_graph or args.eprobe_async):
    raise ValueError("--pi_object_state currently uses eager collection, resets, and evaluation")
if args.pi_object_state and args.pi_object_error:
    raise ValueError("--pi_object_state and --pi_object_error are mutually exclusive")
if args.pi_object_error and (not args.dynamic_object or not args.wm_object_state):
    raise ValueError("--pi_object_error requires --dynamic_object --wm_object_state")
if args.pi_object_error and (args.cuda_graph or args.collect_graph or args.reset_masked or args.eprobe_share or args.eprobe_graph or args.eprobe_async):
    raise ValueError("--pi_object_error currently uses eager collection, resets, and evaluation")
PI_OBJECT = args.pi_object_state or args.pi_object_error
if args.blind_actor:
    if PI_OBJECT or args.tactile_gru or args.pi_ref_skip or not args.human_command_dir:
        parser.error("--blind_actor requires causal human commands and excludes privileged or legacy Actor inputs")
if args.dual_dr and (not (args.blind_actor and args.wm_object_state and args.dynamic_object
                          and args.wrist_residual and args.robot == "sharpa")
                     or args.collect_graph or args.reset_masked or args.eprobe_share
                     or args.eprobe_graph or args.eprobe_async):
    parser.error("--dual_dr requires the eager causal Sharpa configuration")
if not 0 <= args.objects_per_shard <= 50 or (
    args.objects_per_shard and not (args.dual_dr and args.object_mjcf_dir)
):
    parser.error("--objects_per_shard must be 1–50 for the multi-object causal DR configuration")
if args.tacdfm_v2 and not (args.tacdfm and args.dual_dr and args.hist == 10):
    parser.error("--tacdfm_v2 requires --tacdfm --dual_dr and a 10-frame history")
if args.tacdfm_scale and not (args.tacdfm_v2 and args.tactile_z_dim in (None, 64)):
    parser.error("--tacdfm_scale requires --tacdfm_v2 and a 64D tactile latent")
if args.tactile_z_dim is None:
    args.tactile_z_dim = 64 if args.tacdfm_scale else 32
if args.tacdfm:
    if not (args.blind_actor and args.wm_object_state and args.dynamic_object and args.wrist_residual and args.robot == "sharpa"):
        parser.error("--tacdfm requires the blind Sharpa Actor and a privileged rigid-object world model")
    if (args.collect_graph or args.reset_masked or args.wm_mirror or args.eprobe_share
            or args.eprobe_graph or args.eprobe_async or args.ckpt_light or args.pi_opt != "adam"):
        parser.error("--tacdfm requires eager collection, paired full checkpoints and Adam policy updates")
if args.tactile_gru:
    if not args.dynamic_object or not args.wm_object_state:
        raise ValueError("--tactile_gru requires --dynamic_object --wm_object_state")
    if args.cuda_graph or args.collect_graph or args.reset_masked or args.wm_mirror > 0:
        raise ValueError("--tactile_gru currently uses eager collection, resets, and evaluation")
    if args.eprobe_graph or args.eprobe_async:
        raise ValueError("--tactile_gru currently supports only the eager evaluation-guided sweep")

if args.shared_compile_cache:
    cache = os.path.abspath(os.path.expanduser(args.shared_compile_cache))
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(cache, "inductor")
    os.environ["WARP_CACHE_PATH"] = os.path.join(cache, "warp")

import torch
import torch.nn as nn
import torch.nn.functional as F

from blinkmimic.actions import WRIST_DIM, WRIST_ROTATION, WRIST_TRANSLATION, wrist_step_target
from blinkmimic.buffer import ReplayBuffer, assert_frame_indices
from blinkmimic.dr import XiLayout
from blinkmimic.env import (
    PHYSICS_DT, TACTILE_DIM, TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs,
)
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, RewardCfg, flashdex_object_error_features, flashdex_object_features, inv_dim, unflatten_state
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.sharding import ShardedTrackingSim, training_shard_layout
import blinkmimic.networks as networks
import blinkmimic.rotations as rotations
from blinkmimic.networks import Critic, Policy, TacReconstruction, WorldModel, check_pruned, policy_kwargs
from blinkmimic.mirror import Mirror
from blinkmimic.objective import actor_objective
from blinkmimic.object_sdf import HAND_OBJECT_DIM, ObjectSDF
from blinkmimic.mdp import flatten_state
from blinkmimic.robot import get_robot
from blinkmimic.sensing import ObsPipeline
from blinkmimic.tacdfm import (
    PAD_DIM, WRIST_HISTORY_DIM, contacted_history, modality_dropout_mask, reconstruction_proprio,
    reconstruction_target, tactile_loss,
)
from blinkmimic.training_context import (
    StageTimings, finger_pd_target, imagined_action, normalized_model_error, object_error_floor, open_training_log, rollout_horizon,
    scene_context_table,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed)
networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
dev = args.device
os.makedirs(args.log_dir, exist_ok=True)

robot = get_robot(args.robot)
J = robot.num_joints
if args.goal_frames is None:
    args.goal_frames = 5 if robot.kinematic_root else 10
if args.goal_frames <= 0:
    parser.error("--goal_frames must be positive")
args.reference_layout = "past_frames_3d_v4"
if args.wrist_residual and (not robot.kinematic_root or args.action_mode != "dex_residual"):
    raise ValueError("--wrist_residual requires a kinematic root and --action_mode dex_residual")
args.wrist_translation_limit = WRIST_TRANSLATION if args.wrist_translation_limit is None else args.wrist_translation_limit
args.wrist_rotation_limit = WRIST_ROTATION if args.wrist_rotation_limit is None else args.wrist_rotation_limit
args.pi_object_velocity_tanh = args.pi_object_state
kin = Kinematics(robot, dev)
motion = MotionLib.from_dir(args.motion_dir or robot.motion_dir, robot, kin, dev, causal_goal=args.causal_goal)
if args.human_command_dir:
    if not (args.causal_goal and args.wrist_residual and args.dynamic_object):
        parser.error("--human_command_dir requires causal goals, wrist residuals and dynamic objects")
    if args.pi_object_error or (args.pi_object_state and args.tactile_gru):
        parser.error("human-command Actor accepts object state or touch without a teacher-relative object error")
    motion.load_human_commands(args.human_command_dir)
    args.human_command_anchor = False
    args.human_command_sha256 = motion.human_commands.sha256
object_mjcfs = resolve_object_mjcfs(args.object_mjcf_dir, motion.clip_object_ids, args.dynamic_object)
context_mjcfs = resolve_context_mjcfs(args.context_manifest, motion.names)
args.training_shards = (training_shard_layout(object_mjcfs, args.objects_per_shard, args.num_envs)
                        if args.objects_per_shard else None)
object_enabled = args.object_mjcf is not None or object_mjcfs is not None
frame_scene_ctx, args.scene_context_mapping = None, None
frame_object_ids, sdf = None, None
if args.wrist_residual and args.dynamic_object:
    object_ids = ["__single__"] * len(motion.names) if args.object_mjcf else motion.clip_object_ids
    table, args.scene_context_mapping = scene_context_table(motion.names, object_ids, dev)
    args.scene_context_mapping["fixtures"] = [context_mjcfs.get(name) for name in motion.names]
    frame_scene_ctx = table[motion.clip_id]
    if args.wm_object_state:
        paths = [object_mjcfs[name] for name in args.scene_context_mapping["objects"]] if object_mjcfs else [args.object_mjcf]
        sdf = ObjectSDF(paths, args.object_sdf_cache or os.path.join(args.log_dir, "cache"), dev)
        slots = torch.tensor(args.scene_context_mapping["clip_object_slots"], device=dev)
        frame_object_ids = slots[motion.clip_id]
hand_object_dim = HAND_OBJECT_DIM if sdf is not None else 0
args.hand_object_dim = hand_object_dim
scene_ctx_dim = 0 if frame_scene_ctx is None else frame_scene_ctx.shape[-1]
with open(os.path.join(args.log_dir, "args.json"), "w") as stream:
    json.dump(vars(args), stream, indent=2)
layout = XiLayout(robot, dev, object_dr=args.dual_dr)
normalize_xi = layout.normalize
reward_cfg = RewardCfg(profile=args.reward_profile, w_object_rel=args.object_rel_reward,
                       object_rel_std=args.object_rel_std * args.wuji_reward_std_mult,
                       w_object_pose=args.object_pose_reward,
                       object_pose_mix=args.object_pose_mix,
                       object_pose_harmonic=args.object_pose_harmonic,
                       object_pose_pos_std=args.object_pose_pos_std * args.wuji_reward_std_mult,
                       object_pose_rot_std=args.object_pose_rot_std * args.wuji_reward_std_mult,
                       wuji_object_pos_std=0.03 * args.wuji_reward_std_mult,
                       wuji_object_rot_std=0.5235987755982988 * args.wuji_reward_std_mult,
                       wuji_hand_tracking_std=0.08 * args.wuji_reward_std_mult,
                       wuji_reward_scale=args.wuji_reward_scale,
                       wuji_action_smooth_weight=args.wuji_action_smooth_weight)
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing,
          cfg=reward_cfg, include_root_position_error=robot.include_root_position_error,
          task_object_fail_m=args.task_object_fail_m, wrist_residual=args.wrist_residual,
          wrist_translation_limit=args.wrist_translation_limit, wrist_rotation_limit=args.wrist_rotation_limit,
          proprio_only=args.blind_actor)
pipe = ObsPipeline(robot, mdp, layout, dev, PHYSICS_DT)
if args.blind_actor and pipe.stateful:
    parser.error("Phase 3 proprioception bypass requires the Sharpa observation path")
K, Hh = args.goal_frames, args.hist
CRITIC_K = 1 if robot.kinematic_root else K
GOAL_DIM = motion.goal_dim(K)
OBJECT_STATE_DIM = 13 if args.wm_object_state else 0
TACTILE_OBS_DIM = PAD_DIM if args.tacdfm else TACTILE_DIM if args.tactile_gru else 0
if OBJECT_STATE_DIM:
    mdp.critic_extra += OBJECT_STATE_DIM
if hand_object_dim:
    mdp.critic_extra += hand_object_dim + 8
CRITIC_IN = inv_dim(J) + mdp.critic_extra + motion.goal_dim(CRITIC_K) + scene_ctx_dim

widths = lambda s: tuple(int(x) for x in s.split(","))  # noqa: E731
networks.RunningNorm.no_sync = args.no_sync
rotations.ELEMENTWISE = args.fused_rot

wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay or args.wrist_residual, hidden=widths(args.wm_hidden),
                structured=args.wm_structured, dt=CONTROL_DT, object_state_dim=OBJECT_STATE_DIM,
                object_rotation_geometry=args.wm_object_rotation_geometry, action_dim=mdp.action_dim,
                kinematic_wrist=args.wrist_residual, scene_ctx_dim=scene_ctx_dim,
                dex_pd_target=args.wrist_residual, hand_object_dim=hand_object_dim,
                physical_tactile=args.tacdfm, tactile_v2=args.tacdfm_v2).to(dev)  # fmt: skip
with torch.random.fork_rng(devices=[], enabled=args.blind_actor):
    pi = Policy(mdp.obs_dim, GOAL_DIM, mdp.action_dim, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden),
                context_dim=args.tactile_z_dim if TACTILE_OBS_DIM else 0,
                context_input_dim=mdp.obs_dim + TACTILE_OBS_DIM if args.tactile_gru else 0,
                context_hidden=args.tactile_hidden, context_z_dim=args.tactile_z_dim,
                context_target_dim=OBJECT_STATE_DIM if OBJECT_STATE_DIM else 13,
                object_state_dim=13 if PI_OBJECT else 0, physical_tactile=args.tacdfm, tactile_v2=args.tacdfm_v2,
                **policy_kwargs(vars(args), robot)).to(dev)
if args.wrist_residual and args.critic_warmup_iters:
    # Warmup establishes a zero-residual baseline under the configured collection noise.
    nn.init.zeros_(pi.dec[-1].weight)
critic = Critic(CRITIC_IN, hidden=widths(args.critic_hidden)).to(dev)
critic_target = copy.deepcopy(critic).requires_grad_(False)
with torch.random.fork_rng(devices=[], enabled=args.tacdfm):
    rec_proprio = mdp.obs_dim + (WRIST_HISTORY_DIM if args.tacdfm_scale else 0)
    reconstruction = (TacReconstruction(rec_proprio * Hh, args.tactile_z_dim, kinematics_only=args.tacdfm_scale).to(dev)
                      if args.tacdfm else None)
policy_params = list(pi.parameters())
if reconstruction is not None:
    policy_params.extend(reconstruction.parameters())
GRAPH = args.cuda_graph
if GRAPH:
    assert args.no_sync and args.fused_adam, "--cuda_graph needs --no_sync --fused_adam"
    assert not pipe.stateful, "--cuda_graph: not with stateful sensing"
assert not args.eprobe_async or args.eprobe_share > 0, "--eprobe_async needs --eprobe_share"
assert not args.lr_decay_by or args.lr_decay_ret > 0, "--lr_decay_by needs --lr_decay_ret"
fused = {"fused": True} if args.fused_adam else {}
# --cuda_graph: the learning rate is a device tensor (filled every iteration) and Adam keeps its step on the GPU, so the
# captured optimizer steps follow the schedule
adam_kw = lambda: {"fused": True, "capturable": True, "lr": torch.tensor(args.lr, device=dev)} if GRAPH else {"lr": args.lr, **fused}  # noqa: E731
if args.wm_opt == "muon" or args.pi_opt == "muon":
    from blinkmimic.optim import MuonAdam
if args.wm_opt == "muon":
    opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=args.fused_adam, capturable=GRAPH)
else:
    opt_wm = torch.optim.Adam(wm.parameters(), **adam_kw())
if args.pi_opt == "muon":
    opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=args.lr, betas=(args.pi_beta1, 0.95), fused=args.fused_adam, capturable=GRAPH)
else:
    opt_pi = torch.optim.Adam(policy_params, betas=(args.pi_beta1, 0.95), **adam_kw())
NONFINITE = torch.zeros((), dtype=torch.long, device=dev)  # --no_sync: skipped non-finite policy updates
pi_avg = torch.optim.swa_utils.AveragedModel(pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema),
                                             use_buffers=True) if args.pi_ema > 0 else None  # fmt: skip
rec_avg = (torch.optim.swa_utils.AveragedModel(reconstruction,
           multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema))
           if reconstruction is not None and pi_avg is not None else None)
opt_v = torch.optim.Adam(critic.parameters(), **adam_kw())

start_it, wall_offset, sim_steps = 0, 0.0, 0


def load_opt_states(ck: dict):
    """Optimizer states of a checkpoint; with --cuda_graph the device learning-rate tensors are kept (filled)."""
    for opt, key in ((opt_wm, "opt_wm"), (opt_pi, "opt_pi"), (opt_v, "opt_v")):
        runtime = [{name: group[name] for name in ("lr", "capturable", "fused") if name in group}
                   for group in opt.param_groups]
        opt.load_state_dict(ck[key])
        for group, settings in zip(opt.param_groups, runtime):
            lr = settings.pop("lr")
            group.update(settings)
            if torch.is_tensor(lr) and group["lr"] is not lr:
                lr.fill_(float(group["lr"]))
                group["lr"] = lr


INIT_BINS = None  # --resume: reset-sampler statistics, copied into the simulator once it exists
RESUME_CTRL = None  # --resume: the control state of last.pt, applied once the objects exist
if args.resume:
    # needs the full training state: last.pt. "pi" is the Polyak average with --pi_ema (what evaluation uses), so the
    # live policy comes from "pi_live" and the average from "pi_avg"
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    assert "opt_pi" in ck, f"--resume {args.resume}: no optimizer state (use last.pt)"
    if any(getattr(args, key) != ck["args"].get(key, False)
           for key in ("blind_actor", "tacdfm", "tacdfm_v2", "tacdfm_scale", "dual_dr")):
        raise ValueError("--resume requires the same Phase 3 Actor architecture")
    if robot.kinematic_root and ck["args"].get("reference_layout") != args.reference_layout:
        raise ValueError("--resume requires the causal 3D wrist reference layout")
    if ck.get("args", {}).get("wm_object_rotation_geometry", False) != args.wm_object_rotation_geometry:
        raise ValueError("--resume requires the checkpoint's --wm_object_rotation_geometry setting")
    if ck.get("args", {}).get("wrist_residual", False) != args.wrist_residual:
        raise ValueError("--resume requires the checkpoint's --wrist_residual setting")
    if args.wrist_residual and ck["args"].get("wm_object_frame") != args.wm_object_frame:
        raise ValueError("--resume requires a checkpoint trained with next-wrist object increments")
    if ck["args"].get("scene_context_mapping") != args.scene_context_mapping:
        raise ValueError("--resume requires the checkpoint's training scene context mapping")
    if ck["args"].get("training_shards") != args.training_shards:
        raise ValueError("--resume requires the same training shard layout")
    if ck["args"].get("human_command_sha256") != getattr(args, "human_command_sha256", None):
        raise ValueError("--resume requires the checkpoint's exact human command cache")
    if (ck["args"].get("wrist_translation_limit", WRIST_TRANSLATION),
        ck["args"].get("wrist_rotation_limit", WRIST_ROTATION)) != (args.wrist_translation_limit, args.wrist_rotation_limit):
        raise ValueError("--resume requires the checkpoint's wrist residual envelope")
    check_pruned(ck.get("args", {}), what=args.resume)
    wm.load_state_dict(ck["wm"]), pi.load_state_dict(ck.get("pi_live", ck["pi"])), critic.load_state_dict(ck["critic"])
    critic_target.load_state_dict(ck.get("critic_target", ck["critic"]))
    if reconstruction is not None:
        reconstruction.load_state_dict(ck["rec_live"])
        if rec_avg is not None:
            rec_avg.load_state_dict(ck["rec_avg"])
    load_opt_states(ck)
    start_it, wall_offset, sim_steps = ck["iteration"], ck["wall_time"], ck["sim_steps"]
    if pi_avg is not None:
        if ck.get("pi_avg") is not None:
            pi_avg.load_state_dict(ck["pi_avg"])
        else:  # checkpoint of the code before this fix: "pi" holds the average; continue the EMA from it
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
            print(f"--resume: no pi_avg in {args.resume}; EMA continued from the saved averaged policy 'pi'", flush=True)
    RESUME_CTRL = ck.get("ctrl")
    if RESUME_CTRL is not None:
        INIT_BINS = {k: v.to(dev) for k, v in RESUME_CTRL["env_bins"].items()}
    else:
        print(f"--resume: no control state in {args.resume}; LR trigger, probe failures and reset statistics restart", flush=True)
    # a warm restart either way: the replay buffer, simulator state and random streams are not saved
    del ck


# per-component floors on the error normalization (pos, rot, lin vel, ang vel, q, qd increments)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2),
                       torch.full((J,), 3e-3), torch.full((J,), 5e-2),
                       object_error_floor() if OBJECT_STATE_DIM else torch.empty(0))).to(dev)  # fmt: skip
if args.wrist_residual:
    ERR_FLOOR = ERR_FLOOR[12:]


def _scene_context(f):
    return None if frame_scene_ctx is None else frame_scene_ctx[f]


def _hand_object(S, O, f):
    return None if sdf is None else sdf.hand_features(kin, S, O, frame_object_ids[f])


def _tactile_context(geometry, pd_target, xi_n):
    # ObjectSDF appends nominal mass, inertia diagonal and three bounding-box lengths.
    return dict(pd_target=pd_target, scene_ctx=geometry[..., -7:], xi_n=xi_n[..., -2:])


def _predict_tactile(S, O, f, pd_target=None, xi_n=None, geometry=None):
    if geometry is None:
        geometry = _hand_object(S, O, f)
    context = _tactile_context(geometry, pd_target, xi_n) if args.tacdfm_v2 else {}
    return wm.predict_tactile(S, O, geometry, **context)


def _pd_target(a, f, bias=None):
    return finger_pd_target(motion.command_joints(f, bias=bias), a) if args.wrist_residual else None


def _model_step(S, O, a, a_prev, xi_n, f, f1, bias=None, geometry=None):
    if geometry is None:
        geometry = _hand_object(S, O, f)
    if args.wrist_residual:
        reference_root, _ = wrist_step_target(motion, S, f, f1, a, a_prev, CONTROL_DT, bias=bias)
    else:
        reference_root = motion.ref_state(f1)[:4] if robot.kinematic_root else None
    prediction = wm.step(S, a, a_prev, xi_n, O, reference_root=reference_root, scene_ctx=_scene_context(f),
                         pd_target=_pd_target(a, f, bias), hand_object=geometry)
    return prediction if OBJECT_STATE_DIM else (prediction, None)


def _wm_rollout(s, a, a_prev, xi, f, object_s=None, command_bias=None):
    assert_frame_indices(f, motion.num_frames, "world-model replay")
    S = unflatten_state(s[:, 0])
    preds = []
    O = object_s[:, 0] if OBJECT_STATE_DIM else None
    object_preds, tactile_preds = [], []
    # Replay can cross a reset. The sharded simulator keeps each world's collision
    # asset fixed, so f_j and the previous f1 still select the same SDF.
    reuse_geometry = args.tacdfm and hand_object_dim and args.objects_per_shard and not args.no_reuse_rollout_geometry
    geometry = hand_object_c(S, O, f[:, 0]) if reuse_geometry else None
    for j in range(args.wm_window):
        fj = f[:, j]
        f1 = motion.next_frame(fj)
        step = model_step_c if hand_object_dim else _model_step
        bias = command_bias[:, j] if command_bias is not None else None
        xi_n = normalize_xi(xi[:, j])
        S, O = step(S, O, a[:, j], a_prev[:, j], xi_n, fj, f1, bias, geometry)
        if OBJECT_STATE_DIM:
            object_preds.append(O)
        if args.tacdfm:
            target = _pd_target(a[:, j], fj, bias) if args.tacdfm_v2 else None
            geometry = hand_object_c(S, O, f1) if reuse_geometry else None
            tactile_preds.append(predict_tactile_c(S, O, f1, target, xi_n, geometry))
        preds.append(S)
    robot_preds = tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))
    return (robot_preds, torch.stack(object_preds, 1) if OBJECT_STATE_DIM else None,
            torch.stack(tactile_preds, 1) if args.tacdfm else None)


FEET = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name == "g1" else []
mdp.feet = FEET
assert args.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"
if args.ref_contact_fix:
    motion.set_ref_contact(FEET)


def _wm_err(S_hat, O_hat, s1, O1, mask):
    std = torch.maximum(wm.inc_norm.std(), ERR_FLOOR)
    S1 = unflatten_state(s1)
    error = wm.state_error(S_hat, S1, O_hat, O1)
    e = normalized_model_error(error, std, bool(OBJECT_STATE_DIM))
    obj_mm = e.new_zeros(e.shape[0])
    if OBJECT_STATE_DIM:
        with torch.no_grad():
            pred = S_hat[0][:, -1] + rotations.mv3(S_hat[1][:, -1], O_hat[:, -1, :3])
            actual = S1[0][:, -1] + rotations.mv3(S1[1][:, -1], O1[:, -1, :3])
            obj_mm = 1000 * torch.linalg.vector_norm(pred - actual, dim=-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1], obj_mm


def _imag_action(o_hist, g, a_prev, context, object_hist):
    logits = pi(o_hist, g, context=context, object_hist=object_hist)
    return imagined_action(logits, a_prev, args.action_mode, args.wrist_residual, args.action_residual_scale,
                           args.action_residual_clip, args.action_residual_ema,
                           args.wrist_translation_limit, args.wrist_rotation_limit), logits


def _actor_goal(S, f, bias=None):
    return motion.goal(f, K, bias=bias, wrist_position=S[0] if bias is not None else None)


def _imag_step(S, O, o_hist, a_prev, f, xi, xi_n, g, context=None, object_hist=None, bias=None, geometry=None):
    a, logits = _imag_action(o_hist, g, a_prev, context, object_hist)
    f1 = motion.next_frame(f)
    S1, O1 = _model_step(S, O, a, a_prev, xi_n, f, f1, bias, geometry)
    o1 = mdp.add_noise(mdp.obs(S1, a, xi, f1))
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    if object_hist is not None:
        actor_obj = flashdex_object_error_features(S1, O1, f1, motion) if args.pi_object_error else flashdex_object_features(O1)
        object_hist = torch.cat((object_hist[:, 1:], actor_obj.unsqueeze(1)), 1)
    return S1, O1, a, o_hist, f1, _actor_goal(S1, f1, bias), object_hist, logits


def _imag_step_sensed(S, O, o_hist, a_prev, f, xi, xi_n, g, st, context=None, object_hist=None):
    """Imagination step with the robot's stateful signal chain (filters, delay) at the control rate."""
    a, logits = _imag_action(o_hist, g, a_prev, context, object_hist)
    f1 = motion.next_frame(f)
    S1, O1 = _model_step(S, O, a, a_prev, xi_n, f, f1)
    gyro, accel = pipe.imu_from_states(S, S1, CONTROL_DT) if robot.sensing.imu is not None else (None, None)
    st = pipe.filter_update(st, S1[5], gyro, accel, xi, CONTROL_DT, noise=True, ctrl_rate=True)
    o1, st = pipe.observe(st, pipe.raw_obs(st, S1, a, xi, f1), noise=True, delay=True)
    o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
    if object_hist is not None:
        actor_obj = flashdex_object_error_features(S1, O1, f1, motion) if args.pi_object_error else flashdex_object_features(O1)
        object_hist = torch.cat((object_hist[:, 1:], actor_obj.unsqueeze(1)), 1)
    return S1, O1, a, o_hist, f1, motion.goal(f1, K), st, object_hist, logits


def _reward_term(S, O, f, a, a_prev):
    return (mdp.reward(S, f, a, a_prev, w_contact=args.contact_reward, object_state=O),
            mdp.soft_termination(S, f, object_state=O))


def _gae_targets(V, rews, dones, lam):
    """GAE(lambda) returns over the imagined transitions; V is (H+1, B), bootstrapped from V[-1]."""
    R = V[-1]
    targets = []
    for t in range(rews.shape[0] - 1, -1, -1):
        R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - lam) * V[t + 1] + lam * R)
        targets.append(R)
    return torch.stack(targets[::-1]).clamp(Critic.VALUE_MIN, Critic.VALUE_MAX)


def _critic_loss(X, Y):
    return F.smooth_l1_loss(critic(X), Y, beta=1.0)


def _wm_norm_data(S0, S1, a, a_prev, xi, f, O0=None, O1=None, *, include_touch_inputs=False, bias=None):
    reference_root = S1[:4]
    if motion.human_commands is not None:
        reference_root, _ = wrist_step_target(motion, S0, f, motion.next_frame(f), a, a_prev, CONTROL_DT, bias=bias)
    geometry = _hand_object(S0, O0, f)
    xi_n = normalize_xi(xi)
    target = _pd_target(a, f, bias)
    inputs = wm.inputs(S0, a, a_prev, xi_n, O0, reference_root=reference_root, scene_ctx=_scene_context(f),
                       pd_target=target, hand_object=geometry)
    features = inputs, wm.targets(S0, S1, O0, O1), wm.increments(S0, S1, O0, O1)
    if include_touch_inputs:
        if bias is not None:
            next_geometry = _hand_object(S1, O1, motion.next_frame(f))
            context = _tactile_context(next_geometry, target, xi_n)
            return (*features, wm.tactile_inputs(S1, O1, next_geometry, **context))
        return (*features, wm.tactile_inputs(S0, O0, geometry))
    return features


def _critic_input(S, O, f, xi_n):
    features = mdp.critic_features(S, f, xi_n, O, scene_ctx=_scene_context(f), hand_object=_hand_object(S, O, f))
    return torch.cat((features, motion.goal(f, CRITIC_K, teacher=True)), dim=-1)


hand_object_c = torch.compile(_hand_object)
model_step_c = torch.compile(_model_step)
predict_tactile_c = torch.compile(_predict_tactile) if args.tacdfm else None
# Keep the eight-step rollout, while compiling its larger FK/SDF step only once.
wm_rollout = _wm_rollout if hand_object_dim else torch.compile(_wm_rollout)
wm_err = torch.compile(_wm_err)
imag_step = torch.compile(_imag_step)
imag_step_sensed = torch.compile(_imag_step_sensed)
reward_term = torch.compile(_reward_term)
critic_input_c = torch.compile(_critic_input)
wm_norm_data_c = torch.compile(_wm_norm_data)
gae_targets_c = torch.compile(_gae_targets)
critic_loss_c = torch.compile(_critic_loss)


def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters:
        return args.lr * 0.03
    return args.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))


def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


# ------------------------------------------------------------------------------------------------
mirror = Mirror(robot, layout.slices, dev) if args.wm_mirror > 0 else None
if mirror is not None and OBJECT_STATE_DIM:
    raise ValueError("--wm_mirror is not implemented for the privileged object state slot")


def _mirror_windows(w: dict, n: int) -> dict:
    """Replace the first n windows by their mirror images (states, actions, sim context)."""
    out = dict(w)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))  # noqa: E731
    for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)):
        out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
    return out


failure_starts = None


def sample_wm_windows():
    return buffer.sample_windows(args.wm_batch, args.wm_window,
                                 failure_starts=failure_starts, failure_frac=args.wm_failure_frac)


def wm_update(w=None):
    if w is None:
        w = sample_wm_windows()
    if mirror is not None:
        w = _mirror_windows(w, int(args.wm_batch * args.wm_mirror))
    S_hat, O_hat, touch_hat = wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"], w["f"], w.get("object_s"), w.get("command_bias"))
    loss, e_last, obj_mm = wm_err(S_hat, O_hat, w["s1"], w.get("object_s1"), w["mask"])
    if args.tacdfm:
        touch_loss, *touch_metrics = tactile_loss(touch_hat, w["tactile1"], w["mask"],
                                                   force_distribution=args.tacdfm_v2)
        loss = loss + args.wm_window * touch_loss
    opt_wm.zero_grad(set_to_none=True)
    loss.backward()
    wm_grad = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
    if args.tacdfm:
        torch._assert_async(torch.isfinite(wm_grad), "nonfinite world-model or tactile gradient")
    opt_wm.step()
    m = w["mask"][:, -1]
    count = m.sum()
    metrics = (loss.detach() / args.wm_window, (e_last.detach() * m).sum() / count.clamp(min=1),
               (obj_mm * m).sum(), count)
    return (*metrics, *touch_metrics) if args.tacdfm else metrics


def sample_valid_starts(B: int, horizon: int):
    if args.no_sync:
        # fixed-size selection without reading the valid count on the host: stable-sort the valid
        # candidates first (only starts within H frames of a clip end are invalid, < 1%)
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + horizon <= motion.clip_end[motion.clip_id[f]]
        idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
        return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
    starts, hists, n = [], [], 0
    while n < B:
        s, h = buffer.sample_starts(2 * B, Hh)
        f = s["f"]
        ok = f + horizon <= motion.clip_end[motion.clip_id[f]]
        idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
        starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
        n += len(idx)
    cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
    return cat(starts), cat(hists)


@torch.no_grad()
def ema_update(average, model):
    """The EMA step of ``AveragedModel.update_parameters`` (same lerp) without its host-side first-call test; the
    host-side counter n_averaged is advanced by the training loop."""
    avg = list(average.module.parameters())
    live = list(model.parameters())
    avg_buffers, live_buffers = list(average.module.buffers()), list(model.buffers())
    if average.use_buffers:
        avg.extend(avg_buffers)
        live.extend(live_buffers)
    torch._foreach_lerp_(avg, [t.detach() for t in live], 1 - args.pi_ema)
    if not average.use_buffers:
        for dest, src in zip(avg_buffers, live_buffers):
            dest.copy_(src)


class Graphed:
    """Run ``fn`` eagerly until ``ready()``; then eagerly on a side stream for ``warmup`` calls, capture it as a CUDA
    graph on the next call and replay it from then on. Each call is one update; outputs are cloned out of the graph pool."""

    def __init__(self, fn, ready, warmup: int = 3, prepare=None):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
        self.prepare, self.inputs = prepare, None

    def _run(self):
        return self.fn() if self.prepare is None else self.fn(self.inputs)

    def __call__(self):
        if self.graph is None and not self.ready():
            return self.fn()
        if self.prepare is not None:
            fresh = self.prepare()
            if self.inputs is None:
                self.inputs = fresh
            else:
                for key, tensor in self.inputs.items():
                    tensor.copy_(fresh[key])
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self._run()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # return the eager phase's cached blocks before the graph takes its own pool
            t0 = time.time()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.out = self._run()
            torch.cuda.synchronize()
            print(f"cuda_graph: captured {self.fn.__name__} in {time.time() - t0:.1f} s, "
                  f"{torch.cuda.memory_reserved() / 2**30:.1f} GB reserved", flush=True)  # fmt: skip
        self.graph.replay()
        return tuple(x.clone() for x in self.out)


def policy_update(update_actor=True, horizon=None):
    horizon = args.horizon if horizon is None else horizon
    s, h = sample_valid_starts(args.pi_batch, horizon)
    S = unflatten_state(s["s"])
    O = s["object_s"] if OBJECT_STATE_DIM else None
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = normalize_xi(xi)
    bias = s.get("command_bias")
    if pipe.stateful:  # the observations the policy actually saw, and the sensing state after the last one
        o_hist, st = h["o"], pipe.unpack(s["obs_state"])
    elif args.blind_actor:
        o_hist = h["o"]
    else:
        with torch.no_grad():
            o_hist = mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = mdp.add_noise(o_hist)
    context = None
    modality_mask = None
    aux_loss = torch.zeros((), device=dev)
    if args.tactile_gru:
        context, aux_pred = pi.encode_context(torch.cat((o_hist, h["tactile"]), -1))
        aux_target = pi.tactile_encoder.target_normalized(s["object_s"])
        aux_loss = ((aux_pred - aux_target) ** 2).mean()
    if args.tacdfm:
        touch_history, valid = h["tactile"], h["tactile_valid"]
        hidden, context = pi.tactile_encoder.warm_start(touch_history, valid)
        if update_actor:
            target = reconstruction_target(S, O, s.get("tactile_properties"))
            contacted = contacted_history(touch_history, valid)
            wrist_history = unflatten_state(h["s"])[:2] if args.tacdfm_scale else ()
            proprio = reconstruction_proprio(pi.obs_norm(o_hist), *wrist_history)
            aux_loss = reconstruction.loss(context, proprio, target, contacted)
            if args.tacdfm_scale:
                modality_mask = modality_dropout_mask(context)
        wm.zero_grad(set_to_none=True)
    if PI_OBJECT:
        hist_S = unflatten_state(h["s"])
        object_hist = flashdex_object_error_features(hist_S, h["object_s"], h["f"], motion) if args.pi_object_error else flashdex_object_features(h["object_s"])
    else:
        object_hist = None
    set_requires_grad(wm, False)
    B = args.pi_batch
    g0 = _actor_goal(S, f, bias)
    g = g0
    S0 = S
    Ss, Os, As, Aps, Fs, logits_energy = [], [], [], [], [], []
    reuse_geometry = args.tacdfm and hand_object_dim and not pipe.stateful and not args.no_reuse_rollout_geometry
    geometry = hand_object_c(S, O, f) if reuse_geometry else None
    for _ in range(horizon):
        f0 = f
        Aps.append(a_prev)
        actor_context = context.masked_fill(modality_mask, 0.) if modality_mask is not None else context
        if pipe.stateful:
            S, O, a_prev, o_hist, f, g, st, object_hist, logits = imag_step_sensed(
                S, O, o_hist, a_prev, f, xi, xi_n, g, st, actor_context, object_hist
            )
        else:
            S, O, a_prev, o_hist, f, g, object_hist, logits = imag_step(
                S, O, o_hist, a_prev, f, xi, xi_n, g, actor_context, object_hist, bias, geometry
            )
        if args.tacdfm:
            geometry = hand_object_c(S, O, f) if reuse_geometry else None
            with torch.no_grad():
                target = _pd_target(a_prev, f0, bias) if args.tacdfm_v2 else None
                touch_hat = predict_tactile_c(S, O, f, target, xi_n, geometry)
            hidden, context = pi.tactile_encoder.imagined_step(touch_hat, hidden)
        Ss.append(S), Os.append(O), As.append(a_prev), Fs.append(f)
        if args.wrist_residual and update_actor:
            logits_energy.append(logits.square().mean())
    flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
    S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
    O_all = flat(Os) if OBJECT_STATE_DIM else None
    f_all = flat(Fs)
    executed = flat(As)
    r, d = reward_term(S_all, O_all, f_all, executed, flat(Aps))
    r, d = r.view(horizon, B), d.view(horizon, B)
    v_boot = None
    if not args.no_value_bootstrap:
        v_boot = critic_target.bootstrap((critic_input_c if args.compile_more or hand_object_dim else _critic_input)(S, O, f, xi_n))
        v_boot = v_boot.detach() + args.boot_grad_scale * (v_boot - v_boot.detach())
    # --cuda_graph: survival products as a loop (cumprod's backward reads the host)
    J, c_t, c = actor_objective(r, d, v_boot, args.gamma, loop_cumprod=GRAPH)
    r_sum = (c_t * r).detach().sum(0)
    rews, dones = r.detach(), d.detach()
    loss = J.new_zeros(())
    gn = J.new_zeros(())
    if update_actor:
        loss = -J.mean() + args.tactile_aux_weight * aux_loss
        if logits_energy:
            loss = loss + 1e-3 * torch.stack(logits_energy).mean()
        gn = _update_actor(loss)
    set_requires_grad(wm, True)
    finger_sat = (executed.detach()[..., WRIST_DIM:].abs() > 0.45).float().mean() if args.wrist_residual else J.new_zeros(())
    # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
    v_loss = torch.zeros(())
    with torch.no_grad():
        S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
        O_c = torch.cat((s["object_s"].unsqueeze(0), torch.stack(Os).detach()), 0).flatten(0, 1) if OBJECT_STATE_DIM else None
        f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
        xi_c = xi_n.unsqueeze(0).expand(horizon + 1, -1, -1).flatten(0, 1)
        X = critic_input_c(S_c, O_c, f_c, xi_c).view(horizon + 1, B, -1)
    critic.norm.update(X[0])
    critic_target.norm.load_state_dict(critic.norm.state_dict())
    with torch.no_grad():
        target_fn = gae_targets_c if args.fused_adam else _gae_targets
        if args.no_value_bootstrap:
            # A zero tail and lambda=1 give the discounted finite-window return.
            tail_values = torch.zeros_like(X[..., 0])
            targets = target_fn(tail_values, rews, dones, 1.0)
        else:
            targets = target_fn(critic_target.bootstrap(X), rews, dones, args.lam)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
    n = Xf.shape[0]
    mb = n // args.critic_minibatches
    for _ in range(args.critic_epochs):
        perm = torch.randperm(n, device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            v_loss = (critic_loss_c if args.fused_adam else _critic_loss)(Xf[idx], Yf[idx])
            opt_v.zero_grad(set_to_none=True)
            v_loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
            opt_v.step()
            critic_target.update_target(critic)
    return (loss.detach(), v_loss.detach(), (r_sum / horizon / 0.1).mean(), gn.detach(),
            c.mean().detach(), aux_loss.detach(), finger_sat)


def _update_actor(loss):
    opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(policy_params, 1.0)
    if args.pi_clip_value > 0:
        nn.utils.clip_grad_value_(policy_params, args.pi_clip_value)
    if args.no_sync:
        # skip a non-finite update without a host read: zero the gradients on the GPU and gate the optimizer step (parameters
        # and all optimizer state unchanged; the plain Adam path without --fused_adam only zeroes the gradients, so its
        # momenta still move the parameters); counted in the log column nonfinite
        finite = torch.isfinite(gn)
        NONFINITE.add_((~finite).long())
        for p in policy_params:
            if p.grad is not None:
                p.grad.copy_(torch.where(finite, p.grad, 0.0))
        if isinstance(opt_pi, torch.optim.Optimizer) and not opt_pi.defaults.get("fused"):
            opt_pi.step()
        elif isinstance(opt_pi, torch.optim.Optimizer):
            opt_pi.found_inf = (~finite).float()  # the fused kernel skips the step and undoes the step count
            try:
                opt_pi.step()
            finally:
                opt_pi.found_inf = None
        else:
            opt_pi.step(ok=finite)
    elif torch.isfinite(gn):
        opt_pi.step()
    else:
        NONFINITE.add_(1)
    if not GRAPH:
        if pi_avg is not None:
            pi_avg.update_parameters(pi)
        if rec_avg is not None:
            rec_avg.update_parameters(reconstruction)
    return gn


# ------------------------------------------------------------------------------------------------
object_count = len(object_mjcfs) if object_mjcfs is not None else int(args.object_mjcf is not None)
object_count += len(set(context_mjcfs.values()))
sim_cfg = make_sim(robot, object_count=object_count)
if args.compile_more:
    # the simulator wrapper calls these once per control step in eager mode otherwise (FK + rotations: thousands of kernels)
    mdp.reward, mdp.termination, mdp.obs = torch.compile(mdp.reward), torch.compile(mdp.termination), torch.compile(mdp.obs)
    motion.goal = torch.compile(motion.goal)
if object_enabled and (args.collect_graph or args.reset_masked):
    raise ValueError("object MJCFs currently require eager collection and eager resets")
sim_options = dict(gamma=args.gamma, fail_reset=args.fail_reset, bin_fix=args.bin_fix,
                   object_mjcf=args.object_mjcf, dynamic_object=args.dynamic_object,
                   object_mjcfs=object_mjcfs, allow_nonfinite_reset=args.nonfinite_reset,
                   task_object_fail_m=args.task_object_fail_m,
                   task_object_fail_grace_steps=args.task_object_fail_grace_steps,
                   object_ref_velocity=args.object_ref_velocity, action_mode=args.action_mode,
                   residual_scale=args.action_residual_scale, residual_clip=args.action_residual_clip,
                   residual_ema=args.action_residual_ema, context_mjcfs=context_mjcfs,
                   physical_tactile=args.tacdfm, tactile_v2=args.tacdfm_v2, dual_dr=args.dual_dr, dr_seed=args.seed,
                   tactile_mass_targets=not args.tacdfm_scale)
if args.training_shards:
    env = ShardedTrackingSim(args.training_shards, robot, motion, mdp, dev, **sim_options)
else:
    env = TrackingSim(sim_cfg, args.num_envs, robot, motion, mdp, dev, **sim_options)
if args.action_mode == "dex_residual":
    print(f"action_mode=dex_residual | action_dim={mdp.action_dim} | scale={args.action_residual_scale} clip={args.action_residual_clip} rad "
          f"ema={args.action_residual_ema} | wrist envelope={args.wrist_translation_limit} m/{args.wrist_rotation_limit} rad | target = command + residual", flush=True)

if INIT_BINS is not None:  # --resume: the checkpoint's reset-sampler statistics (episodes already running keep their start)
    env.bin_G.copy_(INIT_BINS["bin_G"]), env.bin_fail.copy_(INIT_BINS["bin_fail"]), env.bin_w_avg.copy_(INIT_BINS["bin_w_avg"])
buffer = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim,
                      mdp.obs_dim if pipe.stateful or args.blind_actor else None, pipe.state_dim if pipe.stateful else None,
                      OBJECT_STATE_DIM, TACTILE_OBS_DIM, action_dim=mdp.action_dim,
                      track_failures=bool(args.wm_failure_frac), tactile_properties=args.tacdfm and not args.tacdfm_scale,
                      command_dr=args.dual_dr)  # fmt: skip
obs_hist = torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)
tactile_hist = torch.zeros(args.num_envs, Hh, TACTILE_DIM, device=dev) if args.tactile_gru else None
tactile_hidden_state = None
object_hist = torch.zeros(args.num_envs, Hh, 13, device=dev) if PI_OBJECT else None


CG = {"calls": 0}  # --collect_graph: static tensors and the graph
exploration_std = torch.full((mdp.action_dim,), args.action_noise, device=dev)
if args.wrist_residual:
    exploration_std[:WRIST_DIM] = args.wrist_action_noise


@torch.no_grad()
def _collect_core():
    """One collection step up to the episode ends, on the static tensors of CG (the --collect_graph body)."""
    o = env.observe()
    fresh = env.ep_step == 0
    oh = CG["obs_hist"]
    oh_new = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    g = motion.goal(env.f, K)
    pi.obs_norm.update(o)
    pi.goal_norm.update(g)
    a = pi(oh_new, g)
    a = torch.clamp(a + exploration_std * torch.randn_like(a), -20, 20)
    out = env.step_core(a)
    assert_frame_indices(out["f"], motion.num_frames, "replay write")
    buffer.add_device(out)
    S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
    wm_in, wm_out, wm_inc, *touch_inputs = (wm_norm_data_c if args.compile_more or hand_object_dim else _wm_norm_data)(
        S0, S1, out["a"], out["a_prev"], out["xi"], out["f"], out.get("object_s"), out.get("object_s1"),
        include_touch_inputs=args.tacdfm)
    wm.in_norm.update(wm_in)
    wm.out_norm.update(wm_out)
    wm.inc_norm.update(wm_inc)
    if args.tacdfm:
        wm.tactile_input_norm.update(touch_inputs[0])
    oh.copy_(oh_new)
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    CG["f"].copy_(env.f), CG["ep_step"].copy_(env.ep_step), CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    core = {"done": out["done"], "term": out["term"], "task_object_fail": out["task_object_fail"],
            "f": out["f"], "r_mean": out["r"].mean() / 0.1}
    if args.reset_masked:  # the episode ends in the graph too (reset_masked writes f, ep_step, a_prev in place)
        out = env.step_tail_masked(out)
        n = out["n_done"]
        nan = torch.full((), float("nan"), device=dev)
        core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan),
                    ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan),
                    term_sum=out["term"].float().sum(), task_fail_sum=out["task_object_fail"].float().sum(), done_sum=n)  # fmt: skip
    return core


@torch.no_grad()
def collect_graphed_step():
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    global obs_hist
    if CG["calls"] == 0:
        CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
        env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
    CG["calls"] += 1
    if CG["calls"] <= 3:  # warmup on the default stream (Warp's own stream orders with it implicitly)
        out = _collect_core()
    elif "graph" not in CG:
        torch.cuda.synchronize()
        t0 = time.time()
        CG["graph"] = torch.cuda.CUDAGraph()
        setitem, env.sim.use_cuda_graph = TorchArray.__setitem__, False  # as eprobe_sweep_graphed
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        CG["out"] = _collect_core()
                    finally:
                        CG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, env.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"--collect_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
        CG["graph"].replay()  # the capture itself does not run the step
        out = CG["out"]
    else:
        CG["graph"].replay()
        out = CG["out"]
    buffer.advance_host()
    obs_hist = CG["obs_hist"]
    return out


@torch.no_grad()
def collect(n_steps: int, stats: dict):
    global obs_hist, tactile_hist, tactile_hidden_state, object_hist, sim_steps
    if args.collect_graph:
        for _ in range(n_steps):
            core = collect_graphed_step()
            sim_steps += args.num_envs
            stats["r"].append(core["r_mean"].clone())
            if args.reset_masked:  # every step appends; steps without an ended episode carry NaN means (skipped in the log)
                for k_s, k_c in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"),
                                 ("task_fail", "task_fail_sum"), ("done", "done_sum")):
                    stats[k_s].append(core[k_c].clone())
                continue
            out = env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(core["term"].float().sum())
                stats["task_fail"].append(core["task_object_fail"].float().sum())
                stats["done"].append(core["done"].float().sum())
        return
    for _ in range(n_steps):
        o = env.observe()
        touch = env.tactile_obs() if TACTILE_OBS_DIM else None
        fresh = env.ep_step == 0
        obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
        if args.tactile_gru:
            tactile_hist = torch.where(fresh[:, None, None], touch.unsqueeze(1).expand_as(tactile_hist),
                                       torch.cat((tactile_hist[:, 1:], touch.unsqueeze(1)), 1))
        if PI_OBJECT:
            current_S = env.state()
            raw_obj = env.object_state()
            obj = flashdex_object_error_features(current_S, raw_obj, env.f, motion) if args.pi_object_error else flashdex_object_features(raw_obj)
            object_hist = torch.where(fresh[:, None, None], obj.unsqueeze(1).expand_as(object_hist),
                                      torch.cat((object_hist[:, 1:], obj.unsqueeze(1)), 1))
            pi.object_norm.update(obj)
        g = env.command_goal(K) if args.dual_dr else motion.goal(env.f, K)
        pi.obs_norm.update(o)
        pi.goal_norm.update(g)
        context = pi.encode_context(torch.cat((obs_hist, tactile_hist), -1))[0] if args.tactile_gru else None
        if args.tacdfm:
            tactile_hidden_state, context = pi.tactile_encoder.step(touch, tactile_hidden_state, fresh)
        a = pi(obs_hist, g, context=context, object_hist=object_hist)
        a = torch.clamp(a + exploration_std * torch.randn_like(a), -20, 20)
        out = env.step(a)
        if args.blind_actor:
            out["o"] = o
        frames = out["f"]
        assert_frame_indices(frames, motion.num_frames, "replay write")
        if args.reward_term_log:
            for name in REWARD_TERM_NAMES:
                if name in out["terms"]:
                    stats[name].append(torch.nanmean(out["terms"][name]))
        if args.wm_failure_frac:
            clip_end = motion.clip_end[motion.clip_id[frames]]
            out["failure"] = out["done"] & out["term"] & (frames + 1 < clip_end)
        buffer.add(out)
        S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
        wm_in, wm_out, wm_inc, *touch_inputs = (wm_norm_data_c if args.compile_more or hand_object_dim else _wm_norm_data)(
            S0, S1, out["a"], out["a_prev"], out["xi"], out["f"], out.get("object_s"), out.get("object_s1"),
            include_touch_inputs=args.tacdfm, bias=out.get("command_bias"))
        wm.in_norm.update(wm_in)
        wm.out_norm.update(wm_out)
        wm.inc_norm.update(wm_inc)
        if args.tacdfm:
            wm.tactile_input_norm.update(touch_inputs[0])
        sim_steps += args.num_envs
        stats["r"].append(out["r"].mean() / 0.1)
        if "ep_len" in out:
            stats["ep_len"].append(out["ep_len"].mean())
            stats["ep_ret"].append(out["ep_ret_norm"].mean())
            stats["term"].append(out["term"].float().sum())
            stats["task_fail"].append(out["task_object_fail"].float().sum())
            stats["done"].append(out["done"].float().sum())

assert not args.reset_masked or args.collect_graph, "--reset_masked needs --collect_graph"
if args.collect_graph:
    assert args.graph_early and not env.push_enabled and not pipe.stateful, \
        "--collect_graph: needs --graph_early; no pushes, sensing state"
    if args.reset_masked:
        env.use_static_focus()
if GRAPH or args.collect_graph:
    buffer.use_device_ptr(device_size=args.graph_early)
if GRAPH:
    # captured sampling has static bounds (buffer.size): capture once the buffer is full (--graph_early: device-side
    # bounds, capture at once)
    full = (lambda: True) if args.graph_early else (lambda: buffer.size == buffer.T)
    # The dynamic failure bank remains eager. Only fixed-size sampled windows enter the graph.
    wm_update_g = Graphed(wm_update, full, prepare=sample_wm_windows if args.wm_failure_frac else None)
    policy_update_g = Graphed(policy_update, full)
else:
    wm_update_g, policy_update_g = wm_update, policy_update


EPROBE = args.eprobe_share > 0  # --eprobe_share; off: code path and random stream unchanged
if EPROBE:
    EP_TILE = torch.cat([torch.arange(int(motion.clip_start[c]), int(motion.clip_end[c]) - 1, args.eprobe_tile)
                         for c in range(len(motion.names))]).to(dev)  # fmt: skip
    P_EP = len(EP_TILE)
    assert pi_avg is not None, "--eprobe_share sweeps the EMA policy: needs --pi_ema"
    assert not args.eprobe_async or args.eprobe_graph, "--eprobe_async needs --eprobe_graph"
    EP_PI = copy.deepcopy(pi_avg.module) if args.eprobe_async else pi_avg.module  # sweep policy (async: a snapshot)
    EP_SIDE, EP_ASYNC, ITER_NOW = (torch.cuda.Stream() if args.eprobe_async else None), {}, [0]
    penv = TrackingSim(make_sim(robot, object_count=object_count), P_EP, robot, motion, mdp, dev, eval_mode=True, randomize=False, reset_noise=False,
                       object_mjcf=args.object_mjcf, dynamic_object=args.dynamic_object, object_mjcfs=object_mjcfs,
                       task_object_fail_m=args.task_object_fail_m,
                       task_object_fail_grace_steps=args.task_object_fail_grace_steps,
                       object_ref_velocity=args.object_ref_velocity, context_mjcfs=context_mjcfs,
                       action_mode=args.action_mode, residual_scale=args.action_residual_scale,
                       residual_clip=args.action_residual_clip, residual_ema=args.action_residual_ema)
    EP_FAIL = torch.zeros(motion.num_bins, device=dev)  # decayed counts of first failures per bin
    # bin b -> the next bin of the same clip (or itself at the clip end): walking it --eprobe_win times spreads a failure
    # weight back over the window before it
    _nxt = torch.arange(motion.num_bins, device=dev) + 1
    EP_NEXT = torch.where((_nxt < motion.num_bins) & (motion.bin_clip[_nxt.clamp(max=motion.num_bins - 1)] == motion.bin_clip), _nxt, _nxt - 1)
    print(f"--eprobe: {len(EP_TILE)} probe worlds (tiles of {args.eprobe_tile} frames)", flush=True)


@torch.no_grad()
def eprobe_sweep_eager(n_steps, stop, fcap):
    hist = None
    tactile_hist = None
    fail_f = torch.full((P_EP,), -1, dtype=torch.long, device=dev)
    for _ in range(n_steps):
        o = penv.observe()
        hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
        if args.tactile_gru:
            touch = penv.tactile_obs()
            tactile_hist = touch.unsqueeze(1).repeat(1, Hh, 1) if tactile_hist is None else torch.cat((tactile_hist[:, 1:], touch.unsqueeze(1)), 1)
            context = pi_avg.module.encode_context(torch.cat((hist, tactile_hist), -1))[0]
        else:
            context = None
        a = pi_avg.module(hist, motion.goal(penv.f, K), context=context)
        alive = ~penv.done_eval.clone()
        f_now = penv.f.clone()
        out = penv.step(a)
        fail_f = torch.where(alive & (out["term"] | ~torch.isfinite(a).all(-1)), f_now, fail_f)  # a non-finite world counts as failed
        penv.done_eval |= penv.f >= stop
        penv.f = torch.minimum(penv.f, fcap)
        if bool(penv.done_eval.all()):
            break
    return fail_f


EPG = {}  # --eprobe_graph: static tensors and the graph


def _eprobe_step():
    o = penv.observe()
    h = torch.cat((EPG["hist"][:, 1:], o.unsqueeze(1)), 1)
    a = EP_PI(h, motion.goal(penv.f, K))
    alive = ~penv.done_eval.clone()
    f_now = penv.f.clone()
    out = penv.step(a)
    ff = torch.where(alive & (out["term"] | ~torch.isfinite(a).all(-1)), f_now, EPG["fail_f"])  # non-finite world: failed
    penv.done_eval |= penv.f >= EPG["stop"]
    f1 = torch.minimum(penv.f, EPG["fcap"])
    # the simulator wrapper rebinds these per step: copy them back into the static tensors the graph reads
    EPG["hist"].copy_(h), EPG["fail_f"].copy_(ff), EPG["f"].copy_(f1)
    EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
    penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]


@torch.no_grad()
def eprobe_sweep_graphed(n_steps, stop, fcap):
    for _ in range(eprobe_graph_setup(n_steps, stop, fcap)):
        EPG["graph"].replay()
    return EPG["fail_f"].clone()


@torch.no_grad()
def eprobe_graph_setup(n_steps, stop, fcap):
    """eprobe_sweep_eager as replays of one captured step. The first history (H copies of o_0) is set eagerly; the
    first step shifts in o_0 again (the state has not moved), so the histories match the eager loop."""
    import warp as wp
    from mjlab.sim.sim_data import TorchArray

    if not EPG:
        EPG.update(hist=torch.zeros(P_EP, Hh, mdp.obs_dim, device=dev), fail_f=torch.zeros(P_EP, dtype=torch.long, device=dev),
                   stop=torch.zeros(P_EP, dtype=torch.long, device=dev), fcap=torch.zeros(P_EP, dtype=torch.long, device=dev),
                   f=penv.f.clone(), ep_step=penv.ep_step.clone(),
                   a_prev=penv.a_prev.clone())  # fmt: skip
    EPG["stop"].copy_(stop), EPG["fcap"].copy_(fcap), EPG["fail_f"].fill_(-1)
    EPG["f"].copy_(penv.f), EPG["ep_step"].copy_(penv.ep_step), EPG["a_prev"].copy_(penv.a_prev)
    penv.f, penv.ep_step, penv.a_prev = EPG["f"], EPG["ep_step"], EPG["a_prev"]
    EPG["hist"].copy_(penv.observe().unsqueeze(1).expand(-1, Hh, -1))
    penv._obs = None
    if "graph" not in EPG:
        for _ in range(3):  # warmup on the default stream (Warp's own stream orders with it implicitly)
            _eprobe_step()
        n_steps -= 3  # the warmup steps are sweep steps; the capture below records its step without running it
        torch.cuda.synchronize()
        t0 = time.time()
        EPG["graph"] = torch.cuda.CUDAGraph()
        # mjlab writes simulator arrays on Warp's stream and launches Warp's own step graph, neither of which may enter a
        # torch capture: write on the capture stream, launch the step's kernels (Warp's capture_while solver loop becomes a
        # conditional node of this graph)
        setitem, penv.sim.use_cuda_graph = TorchArray.__setitem__, False
        TorchArray.__setitem__ = lambda self, idx, value: self._tensor.__setitem__(idx, value)
        try:
            # own capture stream: cuBLAS workspaces are keyed by stream, and graphs captured on torch's shared default capture
            # stream would share one workspace with the training graphs that this graph runs concurrently with (--eprobe_async)
            with torch.cuda.graph(EPG["graph"], stream=torch.cuda.Stream(), capture_error_mode="thread_local"):
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        _eprobe_step()
                    finally:
                        EPG["wp_graph"] = wp.capture_end(stream=ws)  # keep: it holds the captured kernels' modules
        finally:
            TorchArray.__setitem__, penv.sim.use_cuda_graph = setitem, True
        torch.cuda.synchronize()
        print(f"--eprobe_graph: captured one sweep step in {time.time() - t0:.1f} s", flush=True)
    return n_steps  # steps left to replay


@torch.no_grad()
def eprobe_burst(it):
    """--eprobe_share: one sweep of deployed-policy rollouts (evaluation conditions, EMA policy) over all clips; first
    failures update EP_FAIL; the focus reset distribution of the training simulator becomes the failure weights spread over
    the --eprobe_win bins before each failure."""
    m, P = motion, P_EP
    t0 = time.time()
    cid = m.clip_id[EP_TILE]
    lead = int(torch.randint(args.eprobe_lead_min, args.eprobe_lead_max + 1, (1,)))
    f0 = torch.maximum(EP_TILE - lead, m.clip_start[cid])
    # a probe is done at its tile end or at the clip's last frame (the full evaluation also checks the last transition);
    # finished probes keep stepping with the frame capped so that f + 1 stays in the clip
    stop = torch.minimum(EP_TILE + args.eprobe_tile, m.clip_end[cid])
    fcap = torch.minimum(stop, m.clip_end[cid] - 1)
    ids = torch.arange(P, device=dev)
    penv.done_eval[:] = False
    penv.failed_eval[:] = False
    penv.reset(ids, f0)
    if args.eprobe_async:
        avg = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
        torch._foreach_copy_(list(EP_PI.parameters()) + list(EP_PI.buffers()), avg)
        EP_ASYNC.update(it=it, lead=lead, t0=t0, left=eprobe_graph_setup(lead + args.eprobe_tile, stop, fcap), first=True)
        return
    if args.eprobe_graph:
        fail_f = eprobe_sweep_graphed(lead + args.eprobe_tile, stop, fcap)
    else:
        fail_f = eprobe_sweep_eager(lead + args.eprobe_tile, stop, fcap)
    eprobe_finish(it, lead, t0, fail_f)


@torch.no_grad()
def eprobe_async_tick(launch):
    """--eprobe_async, per iteration: launch=False: if the running sweep's last steps were launched in an earlier iteration,
    wait for them and apply its failures; launch=True: launch the next steps of the running sweep on the side stream."""
    if not EP_ASYNC:
        return
    if not launch:
        if EP_ASYNC["left"] == 0:
            torch.cuda.current_stream().wait_event(EP_ASYNC["done"])
            eprobe_finish(EP_ASYNC["it"], EP_ASYNC["lead"], EP_ASYNC["t0"], EPG["fail_f"].clone())
            EP_ASYNC.clear()
        return
    if EP_ASYNC["left"] == 0:
        return
    if EP_ASYNC.pop("first", False):
        EP_SIDE.wait_stream(torch.cuda.current_stream())  # the reset, static inputs and policy snapshot
    k = min(args.eprobe_async, EP_ASYNC["left"])
    with torch.cuda.stream(EP_SIDE):
        for _ in range(k):
            EPG["graph"].replay()
    EP_ASYNC["left"] -= k
    if EP_ASYNC["left"] == 0:
        EP_ASYNC["done"] = torch.cuda.Event()
        EP_ASYNC["done"].record(EP_SIDE)


def eprobe_finish(it, lead, t0, fail_f):
    m, P = motion, P_EP
    EP_FAIL.mul_(args.eprobe_decay)
    fb = m.frame_bin[fail_f[fail_f >= 0]]
    EP_FAIL.index_add_(0, fb, torch.ones_like(fb, dtype=EP_FAIL.dtype))
    if EP_FAIL.sum() > 0:
        w, q = EP_FAIL.clone(), EP_FAIL.clone()
        for _ in range(args.eprobe_win):  # q[b] = sum of w over b .. b + win (same clip): the window before each failure
            w = w[EP_NEXT] * (EP_NEXT != torch.arange(m.num_bins, device=dev)).float()
            q += w
        env.set_focus(q / q.sum(), args.eprobe_share)
    nf = int((fail_f >= 0).sum())
    fl = sorted({(m.names[int(m.clip_id[f])].replace("_subject", "_s"), int(f - m.clip_start[m.clip_id[f]])) for f in fail_f[fail_f >= 0].tolist()})
    lag = f" | applied at it {ITER_NOW[0]}" if args.eprobe_async else ""
    print(f"--eprobe it {it}: lead {lead} | {nf}/{P} failures {fl[:8]} | {time.time() - t0:.1f} s{lag}", flush=True)


REWARD_TERM_NAMES = (("track", "object_pose", "object_rel", "action_rate", "joint_limit") if args.object_pose_mix else
                     ("wuji_object_pose", "wuji_hand_object", "wuji_hand_tracking", "wuji_action_smooth"))
if args.reward_profile == "wuji_v1" and args.wrist_residual:
    REWARD_TERM_NAMES += ("wuji_wrist_rate", "wuji_finger_rate", "wuji_residual_magnitude")
stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "task_fail": [], "done": []}
if args.reward_term_log:
    stats.update({name: [] for name in REWARD_TERM_NAMES})
collect(args.warmup_steps, stats)  # the replay buffer is not checkpointed, so a resumed run refills it too
if buffer.size:
    with torch.no_grad():
        start, _ = buffer.sample_starts(args.pi_batch, 1)
        f = start["f"]
        X0 = _critic_input(unflatten_state(start["s"]), start.get("object_s"), f,
                           normalize_xi(start["xi"]))
        critic.norm.update(X0)
        critic_target.norm.load_state_dict(critic.norm.state_dict())
    norms = {"obs": pi.obs_norm, "goal": pi.goal_norm, "object": pi.object_norm, "critic": critic.norm}
    print("Warmup normalizer counts | " + " ".join(
        f"{name}={int(norm.count)}" for name, norm in norms.items() if norm is not None), flush=True)
log_path = os.path.join(args.log_dir, "train_log.csv")
header = ("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,task_object_fail_frac,it_per_s,lr"
          ",pi_lr,pi_mult,nonfinite" + (",tactile_aux_loss" if args.tactile_gru else "")
          + (",L_rec,wm_tac_f1,wm_tac_force_N,wm_tac_precision,wm_tac_recall" if args.tacdfm else "")
          + (",wm_tac_force_median_N,wm_tac_force_mae_N,wm_tac_asinh_mae" if args.tacdfm_v2 else "")
          + (",finger_sat" if args.wrist_residual else "")
          + ("," + ",".join(REWARD_TERM_NAMES) if args.reward_term_log else "")
          + ",horizon,imag_gap" + (",wm_obj_mm" if OBJECT_STATE_DIM else "")
          + "," + ",".join(StageTimings.fields))  # fmt: skip
log_f = open_training_log(log_path, start_it, header)
with open(log_path) as log_reader:
    log_header = log_reader.readline().strip().split(",")
LOG_EXTRA = "pi_lr" in log_header  # lr = base LR; pi_lr = policy LR (x pi_mult)
# --ckpt_light: one background writer; a failed write is re-raised in the training loop (or at the end), at most 2 queued
CKPT_POOL, CKPT_PENDING = (ThreadPoolExecutor(max_workers=1) if args.ckpt_light else None), []


def ckpt_wait(drain=False):
    while CKPT_PENDING and (drain or CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2):
        CKPT_PENDING.pop(0).result()


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


t_start = time.time() - wall_offset
next_ckpt_s = wall_offset + args.ckpt_minutes * 60
t_log = time.time()
stage_timings = StageTimings(dev)
step_acc = 0.0
agg = {"wm": [], "wm8": [], "obj_mm_sum": [], "obj_mm_count": [],
       "pi": [], "v": [], "ir": [], "gn": [], "surv": [], "aux": [], "sat": [], "touch_stats": []}
policy_start = args.wm_only_iters + args.critic_warmup_iters
ckpt_first = args.ckpt_first if args.ckpt_first is not None else args.ckpt_every
DECAY_AT = [None]  # --lr_decay_ret: iteration of the trigger
if RESUME_CTRL is not None:
    DECAY_AT[0] = RESUME_CTRL["decay_at"]
    if EPROBE and RESUME_CTRL.get("ep_fail") is not None:
        EP_FAIL.copy_(RESUME_CTRL["ep_fail"].to(dev))
    if RESUME_CTRL.get("focus_q") is not None:
        env.set_focus(RESUME_CTRL["focus_q"].to(dev), RESUME_CTRL["focus_share"])
    print(f"--resume: LR trigger at {DECAY_AT[0]}, focus {'set' if RESUME_CTRL.get('focus_q') is not None else 'none'}", flush=True)


for it in range(start_it, args.iterations):
    iteration = it + 1
    horizon = rollout_horizon(iteration, args.wm_only_iters, args.horizon_start, args.horizon, args.horizon_ramp_iters)
    next_horizon = rollout_horizon(iteration + 1, args.wm_only_iters, args.horizon_start, args.horizon, args.horizon_ramp_iters)
    lr = lr_at(it)
    pi_mult = args.pi_lr_mult  # --lr_decay_ret: ramps to 1 after the trigger
    if DECAY_AT[0] is not None:
        pi_mult = args.pi_lr_mult + (1.0 - args.pi_lr_mult) * min(1.0, (it - DECAY_AT[0]) / max(args.lr_decay_len, 1))
    for o in (opt_wm, opt_pi, opt_v):
        for gparam in o.param_groups:
            mult = pi_mult if o is opt_pi else (args.critic_lr_mult if o is opt_v else 1.0)
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(lr * mult)
            else:
                gparam["lr"] = lr * mult
    step_acc += 1.0 / args.utd
    n = int(step_acc)
    step_acc -= n
    if args.eprobe_async:
        ITER_NOW[0] = it
        eprobe_async_tick(launch=False)
        assert not (EP_ASYNC and it >= args.eprobe_start and it % args.eprobe_every == 0), "--eprobe_async too small"
    if EPROBE and it >= args.eprobe_start and it % args.eprobe_every == 0:
        eprobe_burst(it)
    if args.eprobe_async:
        eprobe_async_tick(launch=True)
    collect_start = stage_timings.mark()
    collect(n, stats)
    wm_start = stage_timings.mark()
    if args.wm_failure_frac:
        failure_starts = buffer.failure_window_starts(args.wm_window, args.wm_failure_horizon)
    for _ in range(args.wm_batches):
        l, e8, obj_mm_sum, obj_mm_count, *touch = wm_update_g()
        if args.tacdfm:
            agg["touch_stats"].append(touch[0])
        if OBJECT_STATE_DIM:
            agg["obj_mm_sum"].append(obj_mm_sum)
            agg["obj_mm_count"].append(obj_mm_count)
    agg["wm"].append(l), agg["wm8"].append(e8)
    pi_start = stage_timings.mark()
    if it == args.wm_only_iters and args.critic_warmup_iters:
        print(f"critic-only warmup starts at iteration {it + 1}", flush=True)
    if it == policy_start:
        print(f"policy updates start at iteration {it + 1}", flush=True)
        open(os.path.join(args.log_dir, "policy_start.txt"), "w").write(f"{it + 1}\n")
    if it >= args.wm_only_iters:
        update_actor = it >= policy_start
        result = (policy_update_g() if GRAPH and update_actor and horizon == args.horizon
                  else policy_update(update_actor, horizon))
        pl, vl, ir, gn, surv, aux, sat = result
        if update_actor and GRAPH:
            for average, model in ((pi_avg, pi), (rec_avg, reconstruction)):
                if average is not None:
                    if int(average.n_averaged) > 0:
                        ema_update(average, model)
                        average.n_averaged += 1
                    else:
                        average.update_parameters(model)
        agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
        if not args.tacdfm or update_actor:
            agg["aux"].append(aux)
        agg["sat"].append(sat)
    stage_timings.add(collect_start, wm_start, pi_start, stage_timings.mark())
    if (iteration % args.log_every == 0 or next_horizon != horizon or
            iteration in (args.wm_only_iters, policy_start, args.iterations)):
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731  (--reset_masked: NaN = no end)
        ips = len(agg["wm"]) / (time.time() - t_log)
        t_log = time.time()
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        task_fail_frac = float(sum(float(v) for v in stats["task_fail"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]),
               mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]),
               term_frac, task_fail_frac, ips, lr]  # fmt: skip
        extra = [lr * pi_mult, float(pi_mult), int(NONFINITE)] if LOG_EXTRA else []
        if args.tactile_gru:
            extra.append(mean(agg["aux"]))
        if args.tacdfm:
            tp, fp, fn, force_sum, support, *asinh_sum = torch.stack(agg["touch_stats"]).sum(0)
            tac_f1 = float(2 * tp / (2 * tp + fp + fn).clamp_min(1))
            tac_force = float(force_sum / support.clamp_min(1))
            tac_precision = float(tp / (tp + fp).clamp_min(1))
            tac_recall = float(tp / (tp + fn).clamp_min(1))
            extra.extend((mean(agg["aux"]) if agg["aux"] else "", tac_f1, tac_force, tac_precision, tac_recall))
            if args.tacdfm_v2:
                # Exact component median in the last real WM minibatch in this log interval.
                median = float(torch.nanquantile(touch[1], .5).nan_to_num(nan=0.))
                asinh_mae = float(asinh_sum[0] / support.clamp_min(1))
                extra.extend((median, tac_force, asinh_mae))
        if "finger_sat" in log_header:
            extra.append(mean(agg["sat"]))
        if args.reward_term_log:
            extra.extend(mean(stats[name]) for name in REWARD_TERM_NAMES)
        imag_gap = row[7] - row[10] if agg["ir"] else ""
        if "horizon" in log_header:
            extra.extend((horizon, imag_gap))
        obj_mm_text = ""
        if "wm_obj_mm" in log_header:
            sums = torch.stack(agg["obj_mm_sum"]).sum()
            count = torch.stack(agg["obj_mm_count"]).sum()
            obj_mm = float(sums / count.clamp_min(1))
            extra.append(obj_mm)
            obj_mm_text = f" wm_obj_mm {obj_mm:.3f}"
        times_ms = stage_timings.mean_ms()
        if "collect_ms" in log_header:
            extra.extend(times_ms)
        timing_text = " ".join(f"{name} {value:.1f}" for name, value in zip(StageTimings.fields, times_ms))
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row + extra) + "\n")
        deadline = args.lr_decay_by > 0 and it + 1 >= args.lr_decay_by
        if args.lr_decay_ret > 0 and DECAY_AT[0] is None and (row[12] >= args.lr_decay_ret or deadline):
            DECAY_AT[0] = it + 1
            why = f"training return {row[12]:.3f} >= {args.lr_decay_ret}" if row[12] >= args.lr_decay_ret else f"deadline --lr_decay_by {args.lr_decay_by}"
            print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{args.pi_lr_mult} -> x1 over {args.lr_decay_len} its", flush=True)
        log_f.flush()
        aux_text = f" aux {mean(agg['aux']):.4f}" if args.tactile_gru else ""
        if args.tacdfm:
            aux_text = f" L_rec {mean(agg['aux']):.4f} wm_tac_f1 {tac_f1:.3f} wm_tac_force_N {tac_force:.3f}"
        if args.tacdfm_v2:
            aux_text += f" median_N {median:.3f} asinh_mae {asinh_mae:.3f}"
        gap_text = f"{imag_gap:+.3f}" if agg["ir"] else "n/a"
        print(f"it {it + 1} | H={horizon} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f}{obj_mm_text} | pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} surv {row[9]:.3f}{aux_text} "
              f"| sim_r {row[10]:.3f} imag_gap {gap_text} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} term {term_frac:.2f} task_fail {task_fail_frac:.2f} | {ips:.2f} it/s | {timing_text}", flush=True)  # fmt: skip
        stats = {k: [] for k in stats}
        agg = {k: [] for k in agg}
    wall = time.time() - t_start
    out_of_time = args.max_hours is not None and wall >= args.max_hours * 3600
    stop_requested = args.stop_file is not None and os.path.isfile(args.stop_file)
    timed = args.ckpt_minutes > 0 and wall >= next_ckpt_s
    if timed:
        next_ckpt_s += args.ckpt_minutes * 60
    final_ck = it + 1 == args.iterations or out_of_time or stop_requested
    scheduled = it + 1 >= ckpt_first and (it + 1 - ckpt_first) % args.ckpt_every == 0
    if args.ckpt_light and not final_ck and (scheduled or timed):
        sd = pi_avg.module.state_dict() if pi_avg is not None else pi.state_dict()
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1,
                 "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
                 "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        ckpt_wait()
        CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
    elif scheduled or timed or final_ck:
        ck = {"wm": wm.state_dict(), "pi": pi_avg.module.state_dict() if pi_avg is not None else pi.state_dict(), "pi_live": pi.state_dict(), "critic": critic.state_dict(),
              "critic_target": critic_target.state_dict(), "opt_wm": opt_wm.state_dict(),
              "opt_pi": opt_pi.state_dict(), "opt_v": opt_v.state_dict(), "iteration": it + 1,
              "wall_time": time.time() - t_start, "sim_steps": sim_steps, "args": vars(args),
              "pi_avg": pi_avg.state_dict() if pi_avg is not None else None,
              "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}  # fmt: skip
        ck["ctrl"] = {"decay_at": DECAY_AT[0], "ep_fail": EP_FAIL.cpu() if EPROBE else None,
                      "focus_q": env.focus_q.cpu() if env.focus_q is not None else None,
                      "focus_share": float(env.focus_share_t) if env.focus_static else env.focus_share,
                      "env_bins": {"bin_G": env.bin_G.cpu(), "bin_fail": env.bin_fail.cpu(), "bin_w_avg": env.bin_w_avg.cpu()}}  # fmt: skip
        if reconstruction is not None:
            ck.update(rec_live=reconstruction.state_dict(),
                      rec=(rec_avg.module if rec_avg is not None else reconstruction).state_dict(),
                      rec_avg=rec_avg.state_dict() if rec_avg is not None else None)
        last = os.path.join(args.log_dir, "last.pt")
        torch.save(ck, last + ".tmp")
        os.replace(last + ".tmp", last)
        small = {k: ck[k] for k in ("pi", "pi_live", "wm", "iteration", "wall_time", "sim_steps", "args", "saved_at")}
        if reconstruction is not None:
            small.update(rec=ck["rec"], rec_live=ck["rec_live"])
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        torch.save(small, path + ".tmp")
        os.replace(path + ".tmp", path)
    if stop_requested:
        print(f"stop requested by {args.stop_file} at it {it + 1}", flush=True)
        break
    if out_of_time:
        print(f"time budget of {args.max_hours} h reached at it {it + 1}", flush=True)
        break
if CKPT_POOL is not None:  # every background checkpoint written (a failed write raises here: non-zero exit)
    ckpt_wait(drain=True)
    CKPT_POOL.shutdown()
