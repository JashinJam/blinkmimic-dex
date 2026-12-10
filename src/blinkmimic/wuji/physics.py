"""Use the fixed TacDFM simulation, task-object pressure, and MT evaluator."""

from functools import partial
import time

import torch

from dex_supermimic.rl.dex_supermimic.grasp_scene import GraspBatch
from dex_supermimic.rl.dex_supermimic.grasp_task import GraspTracking, encode_state
from grasp_graph import PhysicsReplay
from pressure import FingerPressure
from task_support import capture_safe_indices, capture_safe_sim, evaluator

from .geometry import LEGACY_PRIVILEGED_DIM, privileged_features
from .model import HISTORY, PRESSURE, command, gather_hand_reference, hand_observation


class PressureBatch(GraspBatch):
    def __init__(self, manifest, worlds, device, *, tactile=False, **_):
        super().__init__(manifest, worlds, device, sensor_factory=FingerPressure if tactile else None)
        self.with_pressure = tactile
        capture_safe_sim(self)

    @property
    def touch(self):
        if self.with_pressure:
            return torch.cat([group.pressure.normalized() for group in self.groups])
        return None


class PolicyHistory:
    def __init__(self, actor, obs):
        self.actor = actor
        self.obs = obs[:, None].repeat(1, HISTORY, 1)
        self.pressure = obs.new_zeros((len(obs), HISTORY, PRESSURE))
        self.valid = torch.zeros_like(self.pressure[..., 0], dtype=torch.bool)
        self.seed = obs.new_zeros((len(obs), 256))
        self.seed_before_frame = self.seed
        self.memory = (obs.new_zeros((len(obs), HISTORY, 32)), self.valid)
        self.z = None

    def push(self, obs, touch, reset=None):
        if reset is not None:
            self.obs = torch.where(reset[:, None, None], obs[:, None], self.obs)
            self.valid = self.valid & ~reset[:, None]
        self.obs = torch.cat((self.obs[:, 1:], obs[:, None]), 1)
        if touch is None:
            return
        self.pressure = torch.cat((self.pressure[:, 1:], touch[:, None]), 1)
        self.valid = torch.cat((self.valid[:, 1:], torch.ones_like(self.valid[:, :1])), 1)
        encoder = self.actor.pressure
        if encoder.mode == "streaming":
            if reset is not None:
                self.seed = torch.where(reset[:, None], 0., self.seed)
            self.seed_before_frame = self.seed
            self.seed, self.z = encoder.step(touch, self.seed)
        else:
            self.memory, self.z = encoder.step(touch, self.memory, reset)


def actor_inputs(actor, task, geometry, state, clip, frame, history, z, mode, *, update_privileged=False):
    goal = gather_hand_reference(task.reference, task.sim.lengths, clip, frame, mode)
    privileged = None
    if actor.mode == "phy":
        priv = geometry(state, clip, sdf=False)
        privileged = privileged_features(priv, geometry.context[clip], legacy=actor.privileged_dim == LEGACY_PRIVILEGED_DIM)
        if update_privileged:
            actor.privileged_norm.update(privileged)
    action = actor(history, goal, touch_latent=z, privileged=privileged)
    return action, goal


def explore_action(action, noise, wrist_noise, generator=None):
    if generator is None or max(noise, wrist_noise) == 0.:
        return action
    delta = torch.randn(action.shape, device=action.device, generator=generator).unflatten(-1, (2, 26))
    delta = torch.cat((wrist_noise * delta[..., :6], noise * delta[..., 6:]), -1)
    return (action + delta.flatten(-2)).clamp(-1., 1.)


def safe_successor(state, result, qpos, native_valid, pressure):
    """Isolate failed solver output before constructing any agent observation or target."""
    finite = torch.isfinite(result).all(-1) & torch.isfinite(qpos).all(-1)
    valid = native_valid & finite
    clean = torch.where(valid[:, None], result, state)
    touch = torch.where(valid[:, None], pressure, 0.) if pressure is not None else None
    return clean, valid, ~finite, touch


class Collector:
    def __init__(self, manifest, worlds, actor, geometry_factory, ref_mode, lanes, seed, action_noise, wrist_noise):
        self.sim = PressureBatch(manifest, worlds, "cuda:0", tactile=actor.mode == "tac")
        self.task = GraspTracking(self.sim)
        capture_safe_indices(self.task)
        self.geometry = geometry_factory(self.task)
        self.actor = actor
        self.mode = ref_mode
        self.physics = PhysicsReplay(self.sim, lanes, warmup=3)
        self.clip = self.sim.clip
        self.generator = torch.Generator(device=self.sim.device).manual_seed(seed)
        self.noise_generator = torch.Generator(device=self.sim.device).manual_seed(seed + 1)
        self.action_noise, self.wrist_noise = action_noise, wrist_noise
        self.frame = self.reset_frames()
        self.residual = torch.zeros_like(self.sim.target_low)
        self.previous = torch.zeros_like(self.residual)
        self.older = torch.zeros_like(self.residual)
        all_worlds = torch.ones_like(self.clip, dtype=torch.bool)
        self.sim.reset(self.sim.ref_qpos[self.clip, self.frame], self.sim.ref_qvel[self.clip, self.frame], all_worlds)
        self.target = self.sim.ref_qpos[self.clip, self.frame, :52].clone()
        self.static_command = torch.empty_like(self.target)
        state = encode_state(self.sim.qpos, self.sim.qvel)
        self.history = PolicyHistory(actor, hand_observation(state, self.target, self.task.scale))

    def reset_frames(self):
        choices = (self.sim.lengths[self.clip] - 8).clamp_min(1)
        random_frame = (torch.rand(choices.shape, generator=self.generator, device=choices.device) * choices).long()
        anchor = torch.rand(choices.shape, generator=self.generator, device=choices.device) < .20
        return torch.where(anchor, 0, random_frame)

    @torch.no_grad()
    def step(self, *, update_actor_norm=True):
        sim, task, clip, frame = self.sim, self.task, self.clip, self.frame
        state = encode_state(sim.qpos, sim.qvel)
        obs = hand_observation(state, self.target, task.scale)
        touch = sim.touch
        torch._assert_async(torch.isfinite(state).all() & torch.isfinite(obs).all(), "nonfinite Wuji collection observation")
        if touch is not None:
            torch._assert_async(torch.isfinite(touch).all(), "nonfinite Wuji collection pressure observation")
        self.history.push(obs, touch, getattr(self, "reset", None))
        action, goal = actor_inputs(self.actor, task, self.geometry, state, clip, frame,
                                    self.history.obs, self.history.z, self.mode, update_privileged=update_actor_norm)
        action = explore_action(action, self.action_noise, self.wrist_noise, self.noise_generator)
        target, residual = command(task, action, clip, frame, self.residual, self.mode)
        torch._assert_async(torch.isfinite(target).all(), "nonfinite Wuji command")
        self.static_command.copy_(target)
        self.physics(self.static_command)
        actual_qpos = sim.qpos
        result = encode_state(actual_qpos, sim.qvel)
        result, native_valid, native_nonfinite, contact = safe_successor(state, result, actual_qpos, sim.valid, sim.touch)
        torch._assert_async(native_valid.any(), "all Wuji worlds failed their native step")
        successor = task.next_frame(clip, frame)
        ref_pos = task.reference[clip, successor, 52:58].unflatten(-1, (2, 3))
        pos = result[:, 52:58].unflatten(-1, (2, 3))
        drift = (pos - ref_pos).norm(dim=-1).masked_fill(~sim.object_mask[clip], 0.).amax(-1)
        failed = (drift > .20) | ~native_valid
        cut = (successor >= sim.lengths[clip] - 1) | failed
        transition = dict(s=state, end=result, clip=clip, frame=frame, action=action, target=target,
                          previous=self.previous, older=self.older, residual=self.residual,
                          failure=failed, cut=cut, history=self.history.obs, native_valid=native_valid,
                          native_nonfinite=native_nonfinite)
        if contact is not None:
            torch._assert_async(torch.isfinite(contact).all(), "nonfinite native pressure")
            transition.update(touch=self.history.pressure, next_touch=contact, valid=self.history.valid)
            if self.actor.pressure.mode == "streaming":
                transition["seed"] = self.history.seed_before_frame
        self.frame = torch.where(cut, self.reset_frames(), successor)
        self.residual = torch.where(cut[:, None], 0., residual)
        self.older = torch.where(cut[:, None], 0., self.previous)
        self.previous = torch.where(cut[:, None], 0., action)
        qpos, qvel = sim.ref_qpos[clip, self.frame], sim.ref_qvel[clip, self.frame]
        sim.reset(qpos, qvel, cut)
        self.target = torch.where(cut[:, None], qpos[:, :52], target)
        self.reset = cut
        if update_actor_norm:
            self.actor.obs_norm.update(obs)
            self.actor.goal_norm.update(goal)
        return transition


class EvaluationPolicy:
    def __init__(self, actor, ref_mode, geometry_factory, *, record_pressure=False):
        self.actor = actor
        self.tactile = actor.mode == "tac"
        self.mode = ref_mode
        self.geometry_factory = geometry_factory
        self.pressure_log = [] if record_pressure else None

    def bind(self, sim, task):
        self.sim, self.task = sim, task
        self.geometry = self.geometry_factory(task) if self.actor.mode == "phy" else None
        self.target = sim.ref_qpos[sim.clip, 0, :52]
        initial = hand_observation(encode_state(sim.qpos, sim.qvel), self.target, task.scale)
        self.history = PolicyHistory(self.actor, initial)
        self.frame = torch.zeros_like(sim.clip)

    def __call__(self, _):
        state = encode_state(self.sim.qpos, self.sim.qvel)
        touch = self.sim.touch
        if self.pressure_log is not None:
            self.pressure_log.append(touch)
        self.history.push(hand_observation(state, self.target, self.task.scale), touch)
        output, _ = actor_inputs(self.actor, self.task, self.geometry, state, self.sim.clip, self.frame,
                                 self.history.obs, self.history.z, self.mode)
        self.frame = self.task.next_frame(self.sim.clip, self.frame)
        return output

    def executed(self, command):
        self.target = command


class OpenLoopPolicy:
    mode = "future10"
    tactile = False

    def bind(self, sim, task):
        self.zero = torch.zeros_like(sim.qpos[:, :52])

    def __call__(self, _):
        return self.zero


class EvaluationBatch(PressureBatch):
    def __init__(self, manifest, worlds, device, *, lanes, timing, **kwargs):
        started = time.perf_counter()
        super().__init__(manifest, worlds, device, **kwargs)
        if lanes > 1:
            static_target = torch.empty_like(self.qpos[:, :52], memory_format=torch.contiguous_format)
            replay = PhysicsReplay(self, lanes, warmup=0)

            def step(target):
                static_target.copy_(target)
                replay(static_target)

            self.step = step
        timing["simulation_init_s"] = time.perf_counter() - started


@torch.no_grad()
def official_evaluation(policy, manifest, out, lanes=8):
    # TacDFM's adapter leaves the native MT conditions and aggregation intact.
    # Its evaluation callback runs the base reward without keyframe pulses.
    timing = {}
    evaluate = evaluator(False, partial(EvaluationBatch, lanes=lanes, timing=timing))
    if policy.mode == "causal":
        class CausalTracking(GraspTracking):
            def target(self, action, frame, previous):
                return command(self, action, self.sim.clip, frame, previous, "causal")
        evaluate.__globals__["GraspTracking"] = CausalTracking
    evaluate(policy, manifest, "cuda:0", out, render=False, tactile=policy.tactile)
    if getattr(policy, "pressure_log", None) is not None:
        # Include the observation at the final post-step pose.
        torch.save(torch.stack([*policy.pressure_log, policy.sim.touch]).cpu(), out / "pressure.pt")
    return timing
