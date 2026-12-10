"""Single-device BlinkMimic SHAC on the native TacDFM GRASP environment."""

import argparse
import csv
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F

from blink_graph import Graphed
from dex_supermimic.rl.dex_supermimic.grasp_task import angle_between, unpack
from blinkmimic import networks
from blinkmimic.networks import Critic, RunningNorm
from blinkmimic.objective import actor_objective
from blinkmimic.rotations import mat_to_6d, mm3, mv3
from .geometry import LEGACY_PRIVILEGED_DIM, PRIVILEGED_DIM, WujiGeometry, load_atlas, object_pair_state, privileged_features
from .model import (
    ACTOR_HIDDEN, ContactDecoder, WujiActor, WujiWorldModel, command, gather_hand_reference, hand_observation,
    pressure_counts, pressure_loss, reference_indices, smooth_reward,
)
from .physics import Collector, EvaluationPolicy, OpenLoopPolicy, official_evaluation
from .replay import WujiReplay

WINDOW = 8
GAMMA = .99
LAMBDA = .95
BOOT_GRAD_SCALE = .2
PI_CLIP_VALUE = .1
TASK_NAMES = ("rearrange", "cap_the_pen", "stir")
TASK_FIELDS = ("rearrange", "pen_cap", "stir")


def _wm_rollout(model, geometry, sample, reuse=True, initial=None):
    state = sample["s"][:, 0]
    clip = sample["clip"][:, 0]
    context = geometry.context[clip]
    predictions, touch = [], []
    # A sampled window stays in the world's assigned scene even after a reset.
    features = (geometry(state, clip) if initial is None else initial) if reuse else None
    for j in range(WINDOW):
        if not reuse:
            features = geometry(state, clip)
        target = sample["target"][:, j]
        action, previous = (sample[key][:, j] for key in ("action", "previous"))
        state = model.step(state, features, target, action, previous, context)
        if reuse or model.pressure is not None:
            features = geometry(state, clip)
        if model.pressure is not None:
            touch.append(model.touch_logits(state, features, target, action, previous, context))
        predictions.append(state)
    return torch.stack(predictions, 1), torch.stack(touch, 1) if touch else None


@torch.no_grad()
def target_stats(task, geometry):
    device = task.sim.device
    counts, first, second = (torch.zeros((2, 19), device=device) for _ in range(3))
    for i, length in enumerate(task.sim.lengths.tolist()):
        state = task.reference[i, :length]
        ids = torch.full((length,), i, device=device, dtype=torch.long)
        y = geometry.reconstruction(geometry(state, ids, sdf=False), ids)
        mask = geometry.mask[i, :, None]
        counts += length * mask
        first += y.sum(0) * mask
        second += y.square().sum(0) * mask
    mean = first / counts.clamp_min(1)
    floor = mean.new_tensor([1e-3] * 3 + [1e-2] * 6 + [1e-2] * 6 + [1e-4] + [1e-7] * 3)
    scale = (second / counts.clamp_min(1) - mean.square()).clamp_min(0).sqrt().maximum(floor)
    return mean, scale


def _gae(values, reward, done):
    last = values[-1]
    targets = []
    for t in reversed(range(len(reward))):
        last = reward[t] + GAMMA * (1. - done[t]) * ((1. - LAMBDA) * values[t + 1] + LAMBDA * last)
        targets.append(last)
    raw = torch.stack(targets[::-1])
    clipped = (raw < Critic.VALUE_MIN) | (raw > Critic.VALUE_MAX)
    return raw.clamp(Critic.VALUE_MIN, Critic.VALUE_MAX), raw.amax(), clipped.float().mean()


def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp_min(1)


def critic_input(task, state, geometry, clip, frame, previous, context, ref_mode, offsets):
    hand, pos, rot, velocity = unpack(state)
    reference = task.reference[clip, frame]
    target_hand, target_pos, target_rot, target_velocity = unpack(reference)
    mask = task.sim.object_mask[clip, :, None]
    wrist_rotation = task.ref_wrist_rotation[clip, frame]
    wrist_frame = wrist_rotation.transpose(-2, -1)
    object_frame = target_rot.transpose(-2, -1)
    hand_error = (hand - target_hand).unflatten(-1, (2, 26))[..., 6:]
    wrist_position = mv3(wrist_frame, geometry.wrist - task.ref_wrist[clip, frame])
    wrist_angle = mat_to_6d(mm3(wrist_frame, geometry.rotation - wrist_rotation))
    object_position = mv3(object_frame, pos - target_pos)
    object_angle = mat_to_6d(mm3(object_frame, rot - target_rot))
    object_velocity = (velocity - target_velocity)[..., 52:].unflatten(-1, (2, 6))
    object_error = torch.cat((object_position, object_angle, object_velocity), -1).masked_fill(~mask, 0.)
    ref_pair = object_pair_state(target_pos, target_rot, target_velocity[..., 52:].unflatten(-1, (2, 6)),
                                 mask.squeeze(-1))
    pair_error = geometry.object_pair - ref_pair
    indices = reference_indices(task.sim.lengths, clip, frame, ref_mode, offsets)
    goals = task.reference[clip[..., None], indices]
    goal_hand, goal_pos, goal_rot, goal_velocity = unpack(goals)
    goal_object = torch.cat((goal_pos, mat_to_6d(goal_rot),
                             goal_velocity[..., 52:].unflatten(-1, (2, 6))), -1)
    goal_object = goal_object.masked_fill(~mask[..., None, :, :], 0.)
    goals = torch.cat((goal_hand, goal_velocity[..., :52], goal_object.flatten(-2)), -1)
    tracking = (hand_error, wrist_position, wrist_angle, object_error, pair_error, goals)
    return torch.cat((geometry.features, previous, context, *(term.flatten(-2) for term in tracking)), -1)


@torch.no_grad()
def update_average(average, live, decay):
    for target, source in zip(average.parameters(), live.parameters(), strict=True):
        if decay:
            target.lerp_(source, 1. - decay)
        else:
            target.copy_(source)
    for target, source in zip(average.buffers(), live.buffers(), strict=True):
        target.copy_(source)


def cosine_lr(initial, final, iteration, length):
    progress = min(iteration, length) / length
    return final + (initial - final) * .5 * (1. + math.cos(math.pi * progress))


class Learner:
    def __init__(self, actor, collector, args):
        self.actor, self.task = actor, collector.task
        self.pi_avg = deepcopy(actor).eval().requires_grad_(False)
        if self.pi_avg.pressure is not None:
            self.pi_avg.pressure.gru.flatten_parameters()
        self.geometry = collector.geometry
        self.args = args
        device = self.task.sim.device
        clip = collector.clip[:1]
        frame = collector.frame[:1]
        state = self.task.reference[clip, frame]
        features = self.geometry(state, clip)
        self.critic_offsets = torch.tensor([0, 4, 9], device=device)
        task_index = {name: i for i, name in enumerate(TASK_NAMES)}
        self.clip_task = torch.tensor([task_index.get(c.get("source_expert"), -1) for c in self.task.sim.clips],
                                      device=device)
        self.task_indices = torch.arange(len(TASK_NAMES), device=device)
        self.wm = WujiWorldModel(features.features.shape[-1], actor.mode == "tac").to(device)
        critic_width = self._critic_input(state, features, clip, frame, collector.previous[:1]).shape[-1]
        self.critic = Critic(critic_width, hidden=(512, 256, 128)).to(device)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.decoder = ContactDecoder(*target_stats(self.task, self.geometry)).to(device) if actor.mode == "tac" else None
        self.actor_params = list(actor.parameters()) + (list(self.decoder.parameters()) if self.decoder is not None else [])
        self.optimizers = []

        def adam(parameters, multiplier):
            value = args.lr * multiplier
            options = {"lr": value}
            if args.cuda_graph:
                options.update(lr=torch.tensor(value, device=device), fused=True, capturable=True)
            optimizer = torch.optim.Adam(parameters, **options)
            self.optimizers.append((optimizer, multiplier))
            return optimizer

        self.wm_opt = adam(self.wm.dynamics.parameters(), 1.)
        self.wm_pressure_opt = None
        if self.wm.pressure is not None:
            self.wm_pressure_opt = adam(self.wm.pressure.parameters(), args.wm_pressure_lr_scale)
        self.actor_opt = adam(self.actor_params, args.pi_lr_mult)
        self.critic_opt = adam(self.critic.parameters(), args.critic_lr_mult)
        self.wm_update = Update(self.fit_world_model, args.cuda_graph)
        self.pi_update = Update(self.policy_update, args.cuda_graph)

    def set_lr(self, value):
        for optimizer, multiplier in self.optimizers:
            group = optimizer.param_groups[0]
            if self.args.cuda_graph:
                group["lr"].fill_(value * multiplier)
            else:
                group["lr"] = value * multiplier

    def fit_world_model(self, sample):
        initial = sample["s"][:, 0]
        clip = sample["clip"][:, 0]
        with torch.no_grad():
            initial_features = self.geometry(initial, clip)
            self.wm.norm.update(self.wm.inputs(
                initial, initial_features, sample["target"][:, 0],
                sample["action"][:, 0], sample["previous"][:, 0], self.geometry.context[clip]))
        prediction, pressure = _wm_rollout(self.wm, self.geometry, sample, initial=initial_features)
        truth, valid = sample["end"], sample["valid"]
        mask = self.geometry.mask[sample["clip"]]
        state_loss = self.wm.state_loss(prediction, truth, mask)
        loss = masked_mean(state_loss, valid)
        self.wm_opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.wm.dynamics.parameters(), 1.)
        torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad), "nonfinite Wuji world-model loss or gradient")
        self.wm_opt.step()
        pressure_error = loss.new_zeros(())
        if pressure is not None:
            pressure_error = pressure_loss(pressure, sample["next_touch"], valid)
            self.wm_pressure_opt.zero_grad(set_to_none=True)
            pressure_error.backward()
            pressure_grad = nn.utils.clip_grad_norm_(self.wm.pressure.parameters(), 1.)
            torch._assert_async(torch.isfinite(pressure_error) & torch.isfinite(pressure_grad),
                                "nonfinite Wuji pressure update")
            self.wm_pressure_opt.step()
        with torch.no_grad():
            _, p, R, _ = unpack(prediction)
            _, q, Q, _ = unpack(truth)
            pos = (p - q).norm(dim=-1) * 1000.
            rot = torch.rad2deg(angle_between(R, Q))
            metrics = [
                (pos[:, t] * mask[:, t] * valid[:, t, None]).sum()
                for t in (0, WINDOW - 1)
            ] + [
                (rot[:, t] * mask[:, t] * valid[:, t, None]).sum()
                for t in (0, WINDOW - 1)
            ] + [(mask[:, t] & valid[:, t, None]).sum() for t in (0, WINDOW - 1)]
            valid8 = mask[:, -1] & valid[:, -1, None]
            task8 = self.clip_task[sample["clip"][:, -1], None] == self.task_indices
            selected = valid8[..., None] & task8[:, None]
            by_task = torch.stack(((pos[:, -1, :, None] * selected).sum((0, 1)),
                                   (rot[:, -1, :, None] * selected).sum((0, 1)), selected.sum((0, 1))))
            out = [loss.detach(), pressure_error.detach(), torch.stack(metrics), by_task]
            for t in (0, WINDOW - 1):
                if pressure is not None:
                    out.append(pressure_counts(pressure[:, t], sample["next_touch"][:, t], valid[:, t]))
            return tuple(out)

    def _critic_input(self, state, geometry, clip, frame, previous):
        return critic_input(self.task, state, geometry, clip, frame, previous, self.geometry.context[clip],
                            self.args.ref_mode, self.critic_offsets)

    def _imagine(self, starts, reconstruct):
        state, clip, frame = (starts[k] for k in ("s", "clip", "frame"))
        prev, prevprev, residual = (starts[k] for k in ("previous", "older", "residual"))
        obs = starts["history"]
        context = self.geometry.context[clip]
        features = self.geometry(state, clip)
        recon = state.new_zeros(())
        memory = z = modality_mask = None
        if self.actor.mode == "tac":
            memory, z = self.actor.pressure.initialize(starts["touch"], starts["valid"], starts.get("seed"))
            if reconstruct:
                target = self.geometry.reconstruction(features, clip).detach()
                recon = self.decoder.loss(z, self.actor.obs_norm(obs), target, starts["touch"], starts["valid"],
                                          self.geometry.mask[clip])
            modality_mask = torch.rand_like(z[:, :1]) < .15
        rewards, dones, values = [], [], []
        for _ in range(self.args.horizon):
            conditions = {}
            if self.actor.mode == "phy":
                conditions["privileged"] = privileged_features(features, context)
            elif self.actor.mode == "tac":
                conditions["touch_latent"] = z.masked_fill(modality_mask, 0.)
            goal = gather_hand_reference(self.task.reference, self.task.sim.lengths, clip, frame, self.args.ref_mode)
            action = self.actor(obs, goal, **conditions)
            target, residual = command(self.task, action, clip, frame, residual, self.args.ref_mode)
            with torch.no_grad():
                values.append(self._critic_input(state, features, clip, frame, prev))
            state = self.wm.step(state, features, target, action, prev, context)
            frame = self.task.next_frame(clip, frame)
            features = self.geometry(state, clip)
            reward, done, _ = smooth_reward(self.task, state, clip, frame, action, prev, prevprev, features)
            done = torch.where(frame >= self.task.sim.lengths[clip] - 1, 1., done)
            rewards.append(reward)
            dones.append(done)
            obs = torch.cat((obs[:, 1:], hand_observation(state, target, self.task.scale)[:, None]), 1)
            if self.actor.mode == "tac":
                imagined = self.wm.imagined_touch(state, features, target, action, prev, context)
                memory, z = self.actor.pressure.step(imagined, memory)
            prevprev, prev = prev, action
        values.append(self._critic_input(state, features, clip, frame, prev))
        return torch.stack(rewards), torch.stack(dones), values, recon

    def update_policy(self, starts, update_actor):
        # Critic warmup has no actor backward pass or actor Adam state to capture.
        result = self.pi_update(starts) if update_actor else self.policy_update(starts, update_actor=False)
        update_average(self.pi_avg, self.actor, self.args.pi_ema if update_actor else 0.)
        return result

    def policy_update(self, starts, *, update_actor=True):
        self.wm.requires_grad_(False)
        with torch.set_grad_enabled(update_actor):
            reward, done, values, recon = self._imagine(starts, reconstruct=update_actor)
            bootstrap = self.target_critic.bootstrap(values[-1])
            scaled_bootstrap = bootstrap.detach() + BOOT_GRAD_SCALE * (bootstrap - bootstrap.detach())
            objective, _, _ = actor_objective(reward, done, scaled_bootstrap, GAMMA, loop_cumprod=self.args.cuda_graph)
            loss = objective.new_zeros(())
            if update_actor:
                loss = -objective.mean() + self.args.tactile_aux_weight * recon
                self.actor_opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = nn.utils.clip_grad_norm_(self.actor_params, 1.)
                nn.utils.clip_grad_value_(self.actor_params, PI_CLIP_VALUE)
                torch._assert_async(torch.isfinite(loss) & torch.isfinite(grad) & torch.isfinite(recon),
                                    "nonfinite Wuji actor, reconstruction or gradient")
                self.actor_opt.step()
        self.wm.requires_grad_(True)
        with torch.no_grad():
            x = torch.stack([value.detach() for value in values])
            self.critic.norm.update(x[:-1])
            self.target_critic.norm.load_state_dict(self.critic.norm.state_dict())
            estimate = self.target_critic.bootstrap(x)
            y, max_target, clip_frac = _gae(estimate, reward.detach(), done.detach())
        critic_losses = []
        for _ in range(self.args.critic_epochs):
            self.critic_opt.zero_grad(set_to_none=True)
            critic_loss = F.smooth_l1_loss(self.critic(x[:-1]), y)
            critic_loss.backward()
            critic_grad = nn.utils.clip_grad_norm_(self.critic.parameters(), 1.)
            torch._assert_async(torch.isfinite(critic_loss) & torch.isfinite(critic_grad), "nonfinite Wuji critic update")
            self.critic_opt.step()
            critic_losses.append(critic_loss.detach())
        self.target_critic.update_target(self.critic)
        return (loss.detach(), recon.detach(), torch.stack(critic_losses).mean(), objective.detach().mean(),
                max_target, clip_frac, reward.detach().mean())


class Update:
    """Copy eager replay samples into stable update buffers with optional graph capture."""
    def __init__(self, fn, graph):
        self.fn = fn
        self.sample = None
        self.graph = Graphed(lambda: self.fn(self.sample), lambda: self.sample is not None) if graph else None

    def __call__(self, sample):
        if self.graph is None:
            return self.fn(sample)
        if self.sample is None:
            self.sample = {key: value.clone() for key, value in sample.items()}
        else:
            for key, value in sample.items():
                self.sample[key].copy_(value)
        return self.graph()


def _device_time(call):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output = call()
    torch.cuda.synchronize()
    return output, 1000 * (time.perf_counter() - t0)


@torch.no_grad()
def collect_transitions(collector, replay, count, update_actor_norm):
    totals, failures = [], []
    task = collector.task
    for _ in range(count):
        transition = collector.step(update_actor_norm=update_actor_norm)
        bad_state = transition.pop("native_nonfinite")
        clip, frame = transition["clip"], transition["frame"]
        result = transition["end"]
        valid = transition["native_valid"]
        successor = task.next_frame(clip, frame)
        reward, _, _ = smooth_reward(task, result, clip, successor, transition["action"], transition["previous"],
                                     transition["older"], collector.geometry(result, clip, sdf=False))
        torch._assert_async(torch.isfinite(reward).all(), "nonfinite Wuji real reward")
        totals.append(torch.stack(((~valid & ~bad_state).sum(), bad_state.sum(),
                                   reward.masked_fill(~valid, 0.).sum(), valid.sum())))
        failures.append((bad_state, clip, frame))
        replay.add(transition)
    return torch.stack(totals).sum(0), failures


def diagnostic_row(world, policy, timing, iteration, sim_steps, lr, actor_active,
                   native_overflow, native_nonfinite, real_reward):
    loss, pressure_error, errors, by_task, *tactile = (x.detach().cpu().tolist() for x in world)
    actor_loss, rec_loss, value_loss, imagined_reward, max_target, clip_frac, imag_step = (
        (float(x) for x in policy) if policy is not None else (0.,) * 7
    )
    c1, c8 = max(errors[4], 1), max(errors[5], 1)
    collect_ms, wm_ms, pi_ms = timing
    row = dict(iteration=iteration, sim_steps=sim_steps, actor_loss=actor_loss, wm_loss=loss, pressure_loss=pressure_error,
               recon_loss=rec_loss, critic_loss=value_loss, imagined_return=imagined_reward,
               policy_active=int(actor_active), critic_active=int(policy is not None),
               critic_max_target=max_target, critic_clip_frac=clip_frac, lr=lr,
               real_step_reward=real_reward, imag_step_reward=imag_step,
               imag_gap=(imag_step - real_reward) if policy is not None else 0.,
               imag_available=int(policy is not None),
               wm_pos1_mm=errors[0]/c1, wm_pos8_mm=errors[1]/c8, wm_rot1_deg=errors[2]/c1,
               wm_rot8_deg=errors[3]/c8, wm_slots1=errors[4], wm_slots8=errors[5],
               collect_ms=collect_ms, wm_ms=wm_ms, pi_ms=pi_ms, native_overflow=native_overflow,
               native_nonfinite=native_nonfinite, nonfinite=0)
    for index, task in enumerate(TASK_FIELDS):
        n = by_task[2][index]
        row.update({f"wm_pos8_{task}": by_task[0][index] / max(n, 1),
                    f"wm_rot8_{task}": by_task[1][index] / max(n, 1), f"wm_slots8_{task}": n})
    for step, counts in zip((1, 8), tactile):
        tp, fp, fn, ae, nz, zeros = counts
        row.update({f"tac_f1_{step}": 2 * tp / max(2 * tp + fp + fn, 1),
                    f"tac_nonzero_mae_{step}": ae / max(nz, 1),
                    f"tac_zero_false_positive_{step}": fp / max(zeros, 1),
                    f"tac_nonzero_count_{step}": nz})
    return row


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, default=str, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def save_checkpoint(path, learner, replay, collector, metadata, iteration):
    snapshot = dict(metadata=metadata, iteration=iteration, actor=learner.actor.state_dict(),
                    pi_avg=learner.pi_avg.state_dict(), wm=learner.wm.state_dict(), critic=learner.critic.state_dict(),
                    critic_target=learner.target_critic.state_dict(), opt_wm=learner.wm_opt.state_dict(),
                    opt_actor=learner.actor_opt.state_dict(), opt_critic=learner.critic_opt.state_dict())
    if learner.decoder is not None:
        snapshot["decoder"] = learner.decoder.state_dict()
        snapshot["opt_wm_pressure"] = learner.wm_pressure_opt.state_dict()
    if "seed" in replay.data:
        ages = torch.arange(replay.size, device=collector.sim.device)
        index = replay.rows(ages)
        snapshot["streaming_seeds"] = {key: replay.data[key][index].cpu() for key in ("seed", "clip", "frame")}
        snapshot["streaming_seeds"]["online_hidden"] = collector.history.seed.cpu()
    pending = path.with_suffix(".pt.tmp")
    torch.save(snapshot, pending)
    pending.replace(path)


def evaluate_policy(policy, args, output):
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    timing = official_evaluation(policy, args.manifest, output, args.eval_physics_lanes)
    report = json.loads((output / "evaluation.json").read_text())
    count = report["joint_criteria"]["overall"]
    return dict(**timing, eval_s=time.perf_counter() - started, passed=count["passed"], total=count["total"])


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--atlas", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--actor_mode", choices=("phy", "tac", "none"), default="phy")
    p.add_argument("--actor_hidden", nargs="+", type=int, default=list(ACTOR_HIDDEN))
    p.add_argument("--ref_mode", choices=("future10", "causal"), default="future10")
    p.add_argument("--gru_mode", choices=("window10", "streaming"), default="window10")
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--worlds_per_clip", type=int, default=2)
    p.add_argument("--physics_lanes", type=int, default=8)
    p.add_argument("--warmup_steps", type=int, default=24)
    p.add_argument("--buffer", type=int, default=128)
    p.add_argument("--wm_batch", type=int, default=64)
    p.add_argument("--wm_batches", type=int, default=2)
    p.add_argument("--pi_batch", type=int, default=32)
    p.add_argument("--horizon", type=int, choices=(12, 16, 24), default=16)
    p.add_argument("--collect_steps", type=int, choices=(1, 2, 3, 4), default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr_end", type=float, default=5e-5)
    p.add_argument("--lr_decay_iters", type=int, default=5000)
    p.add_argument("--wm_only_iters", type=int, default=300)
    p.add_argument("--critic_warmup_iters", type=int, default=50)
    p.add_argument("--critic_epochs", type=int, default=5)
    p.add_argument("--pi_lr_mult", type=float, default=.5)
    p.add_argument("--critic_lr_mult", type=float, default=.5)
    p.add_argument("--pi_ema", type=float, default=.995)
    p.add_argument("--action_noise", type=float, default=.05)
    p.add_argument("--wrist_action_noise", type=float, default=.03)
    p.add_argument("--amp", choices=("none", "bf16"), default="bf16")
    p.add_argument("--eval_interval", type=int, default=500, help="0 disables in-training MT")
    p.add_argument("--eval_physics_lanes", type=int, default=8, help="1 replays native scenes on one stream")
    p.add_argument("--record_pressure", action="store_true", help="save native taxels during tactile checkpoint evaluation")
    p.add_argument("--tactile_aux_weight", type=float, default=.5)
    p.add_argument("--wm_pressure_lr_scale", type=float, default=4.)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cuda_graph", action="store_true", help="capture WM and policy updates independently of physics")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--evaluate", type=Path, help="independently reload the averaged checkpoint policy and run MT")
    modes.add_argument("--eval_openloop", action="store_true", help="native zero-residual reference replay")
    args = p.parse_args(argv)
    if args.record_pressure and (args.evaluate is None or args.actor_mode != "tac"):
        p.error("--record_pressure requires --evaluate with --actor_mode tac")
    if args.buffer < args.warmup_steps or args.warmup_steps < WINDOW:
        p.error("Replay must hold at least one full world-model window and warmup")
    if min(args.iterations, args.critic_epochs, args.lr_decay_iters, args.eval_physics_lanes,
           args.worlds_per_clip, args.physics_lanes, args.wm_batch, args.wm_batches, args.pi_batch,
           *args.actor_hidden) < 1:
        p.error("Widths, update counts and physics lanes must be positive")
    if min(args.wm_only_iters, args.critic_warmup_iters, args.eval_interval, args.action_noise, args.wrist_action_noise, args.lr_end) < 0:
        p.error("Warmup, evaluation interval, noise and final learning rate must be nonnegative")
    rates = (args.lr, args.wm_pressure_lr_scale, args.pi_lr_mult, args.critic_lr_mult)
    if not 0 <= args.pi_ema < 1 or not all(math.isfinite(rate) and rate > 0 for rate in rates) or args.lr_end > args.lr:
        p.error("EMA and learning-rate range are invalid")
    return args


def main():
    args = arguments()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    RunningNorm.no_sync = True
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    metadata = dict(actor_mode=args.actor_mode, ref_mode=args.ref_mode, gru_mode=args.gru_mode,
                    actor_hidden=args.actor_hidden, actor_privileged_dim=PRIVILEGED_DIM if args.actor_mode == "phy" else 0,
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest())
    phase_start = time.perf_counter()
    if args.eval_openloop:
        result = evaluate_policy(OpenLoopPolicy(), args, args.output)
        write_json(args.output / "reload.json", dict(**result, checkpoint_iteration=0, policy="zero_residual"))
        print("native open-loop MT", result, flush=True)
        return
    if args.evaluate:
        ck = torch.load(args.evaluate, map_location="cpu", weights_only=True)
        legacy = "actor_hidden" not in ck["metadata"]
        expected = metadata.copy()
        privileged_dim = expected["actor_privileged_dim"]
        if "actor_privileged_dim" not in ck["metadata"]:
            expected.pop("actor_privileged_dim")
            privileged_dim = LEGACY_PRIVILEGED_DIM
        if legacy:
            expected.pop("actor_hidden")
        if ck["metadata"] != expected:
            raise ValueError("Wuji evaluation mode or manifest differs from checkpoint")
        width = [512, 256] if legacy else args.actor_hidden
        actor = WujiActor(args.actor_mode, args.gru_mode, width, privileged_dim=privileged_dim).to("cuda:0")
        weights = ck["actor"] if legacy else ck["pi_avg"]
        if legacy and actor.privileged_norm is not None:
            # Old privileged policies passed all 40 values through unchanged.
            actor.privileged_norm = nn.Identity()
        actor.load_state_dict(weights, strict=True)
        iteration = ck["iteration"]
        del ck
        actor.eval()
        policy = EvaluationPolicy(actor, args.ref_mode, lambda task: WujiGeometry(task, None, None),
                                  record_pressure=args.record_pressure)
        result = evaluate_policy(policy, args, args.output)
        result.update(checkpoint_iteration=iteration, policy="live_legacy" if legacy else "pi_avg")
        write_json(args.output / "reload.json", result)
        print("native MT", result, flush=True)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "args.json", vars(args))
    atlas, slots = load_atlas(args.manifest, args.atlas, "cuda:0")
    actor = WujiActor(args.actor_mode, args.gru_mode, args.actor_hidden).to("cuda:0")
    collector = Collector(args.manifest, args.worlds_per_clip, actor, lambda task: WujiGeometry(task, atlas, slots),
                          args.ref_mode, args.physics_lanes, args.seed, args.action_noise, args.wrist_action_noise)
    learner = Learner(actor, collector, args)
    replay = WujiReplay(args.buffer)
    for _ in range(args.warmup_steps):
        replay.add(collector.step())
    print("Wuji warmup complete", collector.sim.num_envs, "worlds", flush=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    metrics, evaluations = [], []
    best = -1
    train_s, eval_s = 0., 0.
    actor_start = args.wm_only_iters + args.critic_warmup_iters
    with (args.output / "train_log.csv").open("x", newline="", buffering=1) as log:
        for i in range(1, args.iterations + 1):
            loop_started = time.perf_counter()
            lr = cosine_lr(args.lr, args.lr_end, i - 1, args.lr_decay_iters)
            learner.set_lr(lr)
            critic_active = i > args.wm_only_iters
            actor_active = i > actor_start
            critic_only = critic_active and not actor_active
            native, collect_ms = _device_time(lambda: collect_transitions(
                collector, replay, args.collect_steps, update_actor_norm=not critic_only))
            counts, failures = native
            overflow, bad_count, real_sum, valid_count = counts.tolist()
            overflow, bad_count = int(overflow), int(bad_count)
            if bad_count:
                affected = []
                for offset, (bad_state, clip_ids, frames) in enumerate(failures):
                    indices = bad_state.nonzero().flatten()
                    for world, clip, frame in zip(indices.tolist(), clip_ids[indices].tolist(),
                                                  frames[indices].tolist(), strict=True):
                        affected.append(dict(collect_step=offset, world=world,
                                             task=collector.sim.clips[clip]["task"], frame=frame))
                print(json.dumps(dict(iteration=i, native_nonfinite_worlds=affected)), flush=True)

            def wm_updates():
                totals = None
                for _ in range(args.wm_batches):
                    values = learner.wm_update(replay.windows(args.wm_batch, WINDOW))
                    totals = values if totals is None else tuple(a + b for a, b in zip(totals, values, strict=True))
                return (totals[0] / args.wm_batches, totals[1] / args.wm_batches, *totals[2:])

            world, wm_ms = _device_time(wm_updates)

            def update_policy():
                starts = replay.starts(args.pi_batch, collector.sim.lengths, args.horizon)
                return learner.update_policy(starts, actor_active)

            policy, pi_ms = _device_time(update_policy) if critic_active else (None, 0.)
            if policy is None:
                update_average(learner.pi_avg, actor, 0.)
            steps = collector.sim.num_envs * (args.warmup_steps + args.collect_steps * i)
            row = diagnostic_row(world, policy, (collect_ms, wm_ms, pi_ms), i, steps, lr, actor_active,
                                 overflow, bad_count, real_sum / max(valid_count, 1.))
            if not metrics:
                writer = csv.DictWriter(log, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            metrics.append(row)
            if i in (1, args.iterations) or i % 5 == 0:
                print(json.dumps(row), flush=True)
            train_s += time.perf_counter() - loop_started
            if args.eval_interval and (i % args.eval_interval == 0 or i == args.iterations):
                evaluation = EvaluationPolicy(learner.pi_avg, args.ref_mode, lambda task: WujiGeometry(task, None, None))
                result = evaluate_policy(evaluation, args, args.output / "eval" / f"{i:06d}")
                eval_s += result["eval_s"]
                evaluations.append(dict(iteration=i, **result))
                write_json(args.output / "eval_history.json", evaluations)
                write_json(args.output / "evaluation.json",
                           json.loads((args.output / "eval" / f"{i:06d}" / "evaluation.json").read_text()))
                save_checkpoint(args.output / "last.pt", learner, replay, collector, metadata, i)
                if result["passed"] > best:
                    best = result["passed"]
                    save_checkpoint(args.output / "best.pt", learner, replay, collector, metadata, i)
                print("periodic native MT", evaluations[-1], flush=True)
    if not evaluations or evaluations[-1]["iteration"] != args.iterations:
        save_checkpoint(args.output / "last.pt", learner, replay, collector, metadata, args.iterations)
    speed = dict(iterations=args.iterations, sim_steps=metrics[-1]["sim_steps"], startup_s=started - phase_start,
                 pure_train_s=train_s, eval_s=eval_s, it_per_s=args.iterations / train_s,
                 wall_s=time.perf_counter() - phase_start, worlds=collector.sim.num_envs,
                 peak_torch_gib=torch.cuda.max_memory_reserved() / 2**30, physics_lanes=len(collector.physics.graphs))
    speed.update({key: sum(line[key] for line in metrics)/len(metrics)
                  for key in ("collect_ms", "wm_ms", "pi_ms")})
    write_json(args.output / "speed.json", speed)
    summary = {"cost/it_per_s": speed["it_per_s"], "cost/peak_torch_gib": speed["peak_torch_gib"],
               "cost/pure_train_s": train_s, "cost/eval_s": eval_s,
               "train/critic_clip_frac_max": max(row["critic_clip_frac"] for row in metrics)}
    if evaluations:
        final = evaluations[-1]
        summary.update({"eval/train_mt": final["passed"] / final["total"], "eval/train_n": final["total"],
                        "eval/best_mt": best / final["total"]})
    write_json(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
