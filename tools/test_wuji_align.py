"""Gate A for the native Wuji GRASP SHAC, using the frozen 3tasks assets."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from dex_supermimic.rl.dex_supermimic.grasp_scene import _load_clip
from dex_supermimic.rl.dex_supermimic.grasp_task import GraspTracking
from task_support import capture_safe_indices
from blinkmimic.wuji.geometry import PRIVILEGED_DIM, WujiGeometry, interaction_sdf, load_atlas, masked_geometry
from blinkmimic.wuji.model import (
    PRESSURE, REWARD_SCALE, ContactDecoder, PressureEncoder, WujiActor, WujiWorldModel, bounded_pressure, command,
    dual_scale_score, gather_hand_reference, hand_observation, pressure_loss, smooth_reward,
)
from blinkmimic import networks
from blinkmimic.networks import Critic, RunningNorm
from blinkmimic.wuji.physics import Collector, EvaluationBatch, OpenLoopPolicy, actor_inputs, explore_action, safe_successor
from blinkmimic.wuji.replay import WujiReplay
from blinkmimic.wuji.train import (
    Learner, Update, _gae, _wm_rollout, arguments, collect_transitions, cosine_lr, critic_input, diagnostic_row,
    update_average,
)


class WujiFixture:
    device = "cpu"

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2)
        file = args.manifest
        entries = json.loads(file.read_text())["clips"]
        single = next(i for i, row in enumerate(entries) if row["object_left"] is None)
        dual = next(i for i, row in enumerate(entries) if row["object_left"] and row["object_right"])
        indices = single, dual
        selected = [entries[i] for i in indices]
        models, pos, vel = [], [], []
        for row in selected:
            model, _, q, v, _ = _load_clip(file.parent / row["path"], False)
            models.append(model)
            pos.append(q[:40])
            vel.append(v[:40])
        mask = [[bool(row[f"object_{side}"]) for side in ("right", "left")] for row in selected]
        device = cls.device
        sim = SimpleNamespace(models=models, clips=selected, device=device,
                              ref_qpos=torch.tensor(np.stack(pos), device=device),
                              ref_qvel=torch.tensor(np.stack(vel), device=device), object_mask=torch.tensor(mask, device=device),
                              lengths=torch.tensor([40, 40], device=device),
                              clip_target_low=torch.full((2, 52), -1e4, device=device),
                              clip_target_high=torch.full((2, 52), 1e4, device=device))
        cls.task = GraspTracking(sim)
        if device == "cuda:0":
            capture_safe_indices(cls.task)
        atlas, slots = load_atlas(file, args.atlas, device)
        cls.geometry = WujiGeometry(cls.task, atlas, slots[list(indices)])
        cls.clip = torch.arange(2, device=device)

    def learner(self, *, graph=False):
        device = self.device
        clip = self.clip
        frame = torch.full_like(clip, 2)
        zero_action = torch.zeros(2, 52, device=device)
        state = self.task.reference[clip, frame]
        proprio = hand_observation(state, state[..., :52], self.task.scale)
        actor = WujiActor("tac", "window10", [32]).to(device)
        collector = SimpleNamespace(task=self.task, geometry=self.geometry, clip=clip, frame=frame, previous=zero_action)
        cfg = SimpleNamespace(cuda_graph=graph, lr=.0002, wm_pressure_lr_scale=4., pi_lr_mult=.5, critic_lr_mult=.5,
                              critic_epochs=5, pi_ema=.995, ref_mode="future10", tactile_aux_weight=.5, horizon=16)
        starts = dict(s=state, clip=clip, frame=frame, previous=zero_action, older=zero_action,
                      residual=zero_action, history=proprio[:, None].expand(-1, 10, -1),
                      touch=torch.ones(2, 10, PRESSURE, device=device) * .1,
                      valid=torch.ones(2, 10, dtype=torch.bool, device=device))
        return Learner(actor, collector, cfg), starts


class WujiGate(WujiFixture, unittest.TestCase):
    def test_height_pair_and_cross_sdf_gradients(self):
        geo, clip = self.geometry, self.clip
        state = self.task.reference[clip, 2].clone()
        base = geo(state, clip, sdf=False)
        lifted = state.clone()
        lifted[:, [2, 28, 54, 57]] += .07
        changed = geo(lifted, clip, sdf=False)
        torch.testing.assert_close(changed.heights - base.heights,
                                   torch.tensor([[.07, .07, .07, 0.], [.07, .07, .07, .07]]))
        self.assertEqual(base.object_pair[0].count_nonzero().item(), 0)
        torch.testing.assert_close(changed.object_pair, base.object_pair)
        separated = state.clone()
        separated[1, 55] += .04
        separated[1, 134] += .2
        moved = geo(separated, clip, sdf=False)
        self.assertGreater((moved.object_pair[1, :, :3] - base.object_pair[1, :, :3]).abs().sum().item(), .05)
        self.assertGreater((moved.object_pair[1, :, 9:12] - base.object_pair[1, :, 9:12]).abs().sum().item(), .2)
        self.assertEqual(geo.atlas.surface.shape[-2:], (16, 3))

        points = torch.cat((base.tips, base.keys), -2).requires_grad_()
        pos = state[:, 52:58].unflatten(-1, (2, 3)).requires_grad_()
        rot = state[:, 58:76].unflatten(-1, (2, 3, 3))
        own, cross, pair = interaction_sdf(geo.atlas, geo.slots[clip], points, pos, rot, geo.mask[clip]).split(
            (160, 160, 128), -1)
        original = masked_geometry(geo.atlas, geo.slots[clip], points, pos, rot, geo.mask[clip])
        torch.testing.assert_close(own, original)
        self.assertEqual(cross[0].count_nonzero().item() + pair[0].count_nonzero().item(), 0)
        dp, = torch.autograd.grad(cross.square().sum(), points, retain_graph=True)
        dm, = torch.autograd.grad(pair.square().sum(), pos)
        for gradient in (dp, dm):
            self.assertEqual(gradient[0].count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertTrue((gradient[1].abs().flatten(1).sum(-1) > 0).all())
        self.assertEqual(WujiActor("phy", "window10", [32]).privileged_norm.mean.numel(), PRIVILEGED_DIM)

    def test_position_tail_has_gradient_at_ten_cm(self):
        error = torch.tensor([-.10, 0., .10], requires_grad=True)
        score = dual_scale_score(error.square(), .03)
        broad, = torch.autograd.grad(score.sum(), error)
        narrow, = torch.autograd.grad(torch.exp(-error.square() / .03**2).sum(), error)
        self.assertEqual(broad[1].item(), 0.)
        self.assertAlmostEqual(score[1].item(), 1.)
        self.assertGreater(-broad[2].item(), 100 * -narrow[2].item())
        torch.testing.assert_close(broad[0], -broad[2])

    def test_two_collections_and_sixteen_step_reward_diagnostic(self):
        cfg = arguments(["--manifest", str(args.manifest), "--atlas", str(args.atlas), "--output", "/tmp/unused",
                         "--horizon", "16", "--collect_steps", "2"])
        learner, starts = self.learner()
        learner.args.horizon = cfg.horizon
        clip, frame, state = (starts[k] for k in ("clip", "frame", "s"))
        task = self.task
        action = torch.zeros_like(starts["previous"])
        valid = torch.ones(2, dtype=torch.bool)
        successor = task.reference[clip, task.next_frame(clip, frame)]
        rows = [dict(clip=clip, frame=frame, end=successor, action=action, previous=action, older=action,
                     native_valid=valid, native_nonfinite=~valid) for _ in range(cfg.collect_steps)]
        collector = SimpleNamespace(task=task, geometry=self.geometry, step=lambda **kwargs: rows.pop())
        replay = WujiReplay(4)
        totals, _ = collect_transitions(collector, replay, cfg.collect_steps, True)
        self.assertEqual(replay.size, 2)
        torch.testing.assert_close(totals[:2], torch.zeros(2))
        self.assertEqual(totals[3].item(), 4)
        with torch.no_grad():
            reward, _, _, _ = learner._imagine(starts, reconstruct=False)
        self.assertEqual(reward.shape, (16, 2))
        real = float(totals[2] / totals[3])
        wm = (torch.zeros(()), torch.zeros(()), torch.zeros(6), torch.zeros(3, 3))
        policy = (*[torch.zeros(())] * 6, reward.mean())
        log = diagnostic_row(wm, policy, (0., 0., 0.), 1, 4, .0002, True, 0, 0, real)
        self.assertTrue(np.isfinite(log["imag_gap"]))
        self.assertAlmostEqual(log["imag_gap"], float(reward.mean()) - real)

    def test_zero_frame_anchor_and_uniform_remainder(self):
        clip = torch.arange(100_000) % 3
        fake = SimpleNamespace(sim=SimpleNamespace(lengths=torch.tensor([108, 208, 8])),
                               clip=clip, generator=torch.Generator().manual_seed(51))
        frames = Collector.reset_frames(fake)
        for i, upper in enumerate((100, 200)):
            sample = frames[clip == i]
            self.assertTrue(bool(((sample >= 0) & (sample < upper)).all()))
            zero_share = float((sample == 0).float().mean())
            self.assertAlmostEqual(zero_share, .20 + .80 / upper, delta=.008)
            positive = sample[sample > 0]
            self.assertAlmostEqual(float(positive.float().mean()), upper / 2, delta=1.2)
        self.assertEqual(frames[clip == 2].count_nonzero().item(), 0)

    def test_reconstruction_masks_sides_and_keeps_single_object_or(self):
        decoder = ContactDecoder(torch.zeros(2, 19), torch.ones(2, 19))
        with torch.no_grad():
            for param in decoder.parameters():
                param.zero_()
        # Dual right, dual left, single right with left-hand contact, single left with right-hand contact,
        # dual with contact only at an invalid frame, and dual with two valid sides across the window.
        mask = torch.tensor([[1, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]], dtype=torch.bool)
        touch = torch.zeros(6, 10, PRESSURE)
        touch[0, -1, 119] = touch[1, -1, 120] = 1.
        touch[2, -1, 120] = touch[3, -1, 119] = 1.
        touch[4, 0, 1] = touch[5, -2, 1] = touch[5, -1, 120] = 1.
        valid = torch.ones(6, 10, dtype=torch.bool)
        valid[4, 0] = False
        target = torch.ones(6, 2, 19, requires_grad=True)
        loss = decoder.loss(torch.zeros(6, 256), torch.zeros(6, 10, 156), target, touch, valid, mask)
        gradient, = torch.autograd.grad(loss, target)
        want = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [1, 1]], dtype=torch.bool)
        torch.testing.assert_close(gradient.abs().sum(-1).gt(0), want)
        torch.testing.assert_close(loss, torch.tensor(1.))

    def test_critic_warmup_freezes_actor_and_decoder_and_mirrors_average(self):
        learner, starts = self.learner()
        actor_before = {name: param.clone() for name, param in learner.actor.state_dict().items()}
        decoder_before = {name: param.clone() for name, param in learner.decoder.state_dict().items()}
        wm_before = [param.detach().clone() for param in learner.wm.parameters()]
        critic_before = [param.detach().clone() for param in learner.critic.parameters()]
        with torch.no_grad():
            learner.pi_avg.action[-1].bias.add_(1.)
        loss, rec, value, *_ = learner.update_policy(starts, update_actor=False)
        self.assertEqual(loss.item(), 0.)
        self.assertEqual(rec.item(), 0.)
        self.assertGreater(value.item(), 0.)
        self.assertFalse(learner.actor_opt.state)
        self.assertTrue(any(not torch.equal(p, before) for p, before in zip(learner.critic.parameters(), critic_before)))
        self.assertEqual({int(state["step"]) for state in learner.critic_opt.state.values()}, {5})
        self.assertTrue(all(torch.equal(p, before) for p, before in zip(learner.wm.parameters(), wm_before)))
        for key, previous in actor_before.items():
            torch.testing.assert_close(learner.actor.state_dict()[key], previous, atol=0., rtol=0.)
            torch.testing.assert_close(learner.pi_avg.state_dict()[key], previous, atol=0., rtol=0.)
        for key, previous in decoder_before.items():
            torch.testing.assert_close(learner.decoder.state_dict()[key], previous, atol=0., rtol=0.)

    def test_replay_excludes_native_overflow_and_does_not_cross_reset(self):
        replay = WujiReplay(8)
        for step in range(8):
            frame = torch.tensor([step, step])
            signal = frame[:, None].float()
            invalid = torch.tensor([step == 2, False])
            replay.add(dict(s=signal, end=signal + 1, clip=torch.arange(2), frame=frame,
                            action=signal, target=signal, previous=signal, cut=invalid, failure=invalid,
                            next_touch=signal, native_valid=~invalid))
        batch = replay.windows(64, 8, failure_frac=0.)
        crashed = batch["clip"][:, 0] == 0
        self.assertTrue(bool(crashed.any() and (~crashed).any()))
        self.assertTrue(bool(batch["valid"][crashed, :2].all()))
        self.assertFalse(bool(batch["valid"][crashed, 2:].any()))
        self.assertTrue(bool(batch["valid"][~crashed].all()))

    def test_nonfinite_native_output_is_isolated_before_observation(self):
        state = torch.zeros(3, 140)
        actual = torch.ones(3, 140)
        actual[1, -1] = float("nan")
        qpos = torch.ones(3, 66)
        raw_pressure = torch.ones(3, PRESSURE)
        raw_pressure[1, 0] = float("inf")
        clean, mask, bad, touch = safe_successor(state, actual, qpos, torch.tensor([True, False, False]), raw_pressure)
        torch.testing.assert_close(mask, torch.tensor([True, False, False]))
        torch.testing.assert_close(bad, torch.tensor([False, True, False]))
        torch.testing.assert_close(clean[0], actual[0])
        torch.testing.assert_close(clean[1:], state[1:])
        torch.testing.assert_close(touch[0], raw_pressure[0])
        self.assertEqual(touch[1:].count_nonzero().item(), 0)

    def test_smooth_double_object_and_missing_slot_gradients(self):
        task, clip = self.task, self.clip
        frames = torch.full_like(clip, 5)
        truth = task.reference[clip, frames]
        sign = []
        for value in (0., -1e-5, 1e-5):
            state = truth.detach().clone()
            state[:, 52] += value
            state.requires_grad_()
            action = torch.full((2, 52), value, requires_grad=True)
            prev = torch.zeros_like(action)
            g = self.geometry(state, clip)
            reward, done, _ = smooth_reward(task, state, clip, frames, action, prev, prev, g)
            ds, da = torch.autograd.grad((reward - done).sum(), (state, action))
            self.assertTrue(torch.isfinite(ds).all() and torch.isfinite(da).all())
            sign.append(float(ds[1, 52]))
            if value == 0:
                torch.testing.assert_close(reward, torch.full_like(reward, REWARD_SCALE), atol=1e-7, rtol=0)
                self.assertLessEqual(reward.max().item(), float(torch.tensor(REWARD_SCALE)))
                torch.testing.assert_close(da, torch.zeros_like(da), atol=1e-7, rtol=0)
                self.assertEqual(ds[0, 55:58].abs().max().item(), 0.)
        self.assertLess(abs(sign[0]), 1e-4)
        self.assertGreater(sign[1], 0)
        self.assertLess(sign[2], 0)
        self.assertLess(abs(sign[1] - sign[2]), .05)

    def test_scaled_gae_fits_critic_domain(self):
        value = torch.full((25, 2), Critic.VALUE_MAX)
        reward = torch.full_like(value[:-1], REWARD_SCALE)
        y, limit, clipped = _gae(value, reward, torch.zeros_like(reward))
        self.assertLess(limit.item(), Critic.VALUE_MAX)
        self.assertEqual(clipped.item(), 0.)
        torch.testing.assert_close(y.max(), limit)

    def test_critic_tracks_reference_and_masks_missing_slots(self):
        task, geo, clip = self.task, self.geometry, self.clip
        frame = torch.full_like(clip, 9)
        state = task.reference[clip, frame].clone().requires_grad_()
        previous = torch.zeros(2, 52)
        offsets = torch.tensor([0, 4, 9])

        def observation(value, tracking_task):
            return critic_input(tracking_task, value, geo(value, clip), clip, frame, previous, geo.context[clip],
                                "causal", offsets)

        original = observation(state, task)
        altered = task.reference.clone()
        altered[1, 9, :3] += .02
        altered[1, 9, 7] += .10
        altered[1, 9, 52] += .10
        altered[0, :, 55:58] += 10.
        altered[0, :, 67:76] += 10.
        altered[0, :, 134:] += 10.
        proxy = SimpleNamespace(reference=altered, sim=task.sim, ref_wrist=task.ref_wrist,
                                ref_wrist_rotation=task.ref_wrist_rotation)
        changed = observation(state, proxy)
        torch.testing.assert_close(original[0], changed[0], atol=0, rtol=0)
        critic = Critic(original.shape[-1], hidden=(24,))
        baseline, target = critic(original)[1], critic(changed)[1]
        self.assertGreater(abs(float((baseline - target).detach())), 1e-5)
        contrast, = torch.autograd.grad(baseline - target, state)
        self.assertGreater(float(contrast[1].abs().sum()), 1e-5)
        self.assertTrue(torch.isfinite(contrast).all())

    def test_pressure_optimization_is_disjoint_and_balanced(self):
        geo, clip = self.geometry, self.clip
        state = self.task.reference[clip, 2]
        features = geo(state, clip)
        model = WujiWorldModel(features.features.shape[-1], tactile=True)
        dynamics = torch.optim.Adam(model.dynamics.parameters(), lr=1e-3)
        pressure = torch.optim.Adam(model.pressure.parameters(), lr=1e-3)
        action = torch.zeros(2, 52)
        target_command = state[..., :52]
        token = model.step(state, features, target_command, action, action, geo.context[clip])
        logits = model.touch_logits(token, geo(token, clip), target_command, action, action, geo.context[clip])
        prediction = bounded_pressure(logits)
        self.assertEqual(tuple(prediction.shape), (2, PRESSURE))
        truth = torch.zeros_like(prediction)
        truth[..., 0] = .75
        valid = torch.ones(2, dtype=torch.bool)
        loss = pressure_loss(logits, truth, valid)
        before = model.pressure[-1].bias.detach().clone()
        loss.backward()
        self.assertTrue(all(p.grad is None for p in model.dynamics.parameters()))
        torch.nn.utils.clip_grad_norm_(model.pressure.parameters(), 1.)
        pressure.step()
        self.assertGreater(float(model.pressure[-1].bias[0].detach() - before[0]), 0.)
        self.assertGreater(float(model.pressure[-1].bias[PRESSURE].detach() - before[PRESSURE]), 0.)
        self.assertFalse(dynamics.state)
        dynamics.zero_grad()
        pressure.zero_grad()
        (token - state).square().sum().backward()
        self.assertTrue(all(p.grad is None for p in model.pressure.parameters()))
        self.assertTrue(any(p.grad is not None for p in model.dynamics.parameters()))
        torch.testing.assert_close(loss, pressure_loss(logits.repeat(4, 1), truth.repeat(4, 1), valid.repeat(4)))

    def test_privileged_norm_policy_average_and_exploration(self):
        task, clip = self.task, self.clip
        frame = torch.full_like(clip, 5)
        state = task.reference[clip, frame]
        history = hand_observation(state, state[..., :52], task.scale)[:, None].expand(-1, 10, -1)
        live = WujiActor("phy", "window10", [32])
        avg = WujiActor("phy", "window10", [32]).requires_grad_(False)
        avg.load_state_dict(live.state_dict())
        before = avg.action[-1].bias.detach().clone()
        actor_inputs(live, task, self.geometry, state, clip, frame, history, None, "causal", update_privileged=True)
        self.assertEqual(live.privileged_norm.count.item(), 2.)
        self.assertEqual(avg.privileged_norm.count.item(), 0.)
        with torch.no_grad():
            live.action[-1].bias.add_(2.)
        update_average(avg, live, .99)
        torch.testing.assert_close(avg.action[-1].bias, before + .02)
        torch.testing.assert_close(avg.privileged_norm.mean, live.privileged_norm.mean)
        evaluation, _ = actor_inputs(avg, task, self.geometry, state, clip, frame, history, None, "causal")
        self.assertEqual(avg.privileged_norm.count.item(), 2.)
        torch.testing.assert_close(explore_action(evaluation, .05, .03), evaluation, atol=0, rtol=0)
        base = torch.zeros(2, 52)
        noise = explore_action(base, .05, 0., torch.Generator().manual_seed(19)).view(2, 2, 26)
        self.assertEqual(noise[..., :6].abs().max().item(), 0.)
        self.assertGreater(noise[..., 6:].abs().max().item(), 0.)
        self.assertAlmostEqual(cosine_lr(.0002, .00005, 0, 100), .0002)
        self.assertAlmostEqual(cosine_lr(.0002, .00005, 100, 100), .00005)

    def test_object_sdf_mask_and_wm_cache_forward_backward(self):
        task, clip = self.task, self.clip
        geo = self.geometry
        state = task.reference[clip, 2]
        features = geo(state, clip)
        cloud = torch.cat((features.tips, features.keys), -2).requires_grad_()
        xy, R = state[:, 52:58].unflatten(-1, (2, 3)), state[:, 58:76].unflatten(-1, (2, 3, 3))
        data = masked_geometry(geo.atlas, geo.slots[clip], cloud, xy, R, geo.mask[clip]).unflatten(-1, (2, -1))
        self.assertEqual(torch.count_nonzero(data[0, 1]).item(), 0)
        grad, = torch.autograd.grad(data.square().sum(), cloud)
        self.assertEqual(torch.count_nonzero(grad[0, 1]).item(), 0)
        self.assertTrue(torch.isfinite(grad).all() and bool(grad[1, 1].abs().sum()))
        wm = WujiWorldModel(features.features.shape[-1], True)
        frame = torch.arange(2, 10)[None].expand(2, -1)
        sample = dict(s=task.reference[clip[:, None], frame], clip=clip[:, None].expand(-1, 8), frame=frame,
                      target=task.reference[clip[:, None], frame + 1, :52],
                      action=torch.zeros(2, 8, 52), previous=torch.zeros(2, 8, 52))
        records = []
        for reuse in (False, True):
            pred, touch = _wm_rollout(wm, geo, sample, reuse=reuse)
            backward = torch.autograd.grad((pred.square().mean() + touch.square().mean()), tuple(wm.parameters()))
            records.append((pred, touch, *backward))
        for before, after in zip(*records):
            torch.testing.assert_close(before, after, atol=1e-6, rtol=0)
        print("dual SDF cached vs eager absolute maximum", max(float((a-b).detach().abs().max()) for a,b in zip(*records)))

    def test_causal_and_deployed_actor_no_privileged_leak(self):
        task, clip = self.task, self.clip
        frame = torch.full_like(clip, 9)
        reference = task.reference
        changed = reference.clone()
        changed[:, 10:, :52] += .2
        state = reference[clip, frame]
        q_target = state[:, :52].clone()
        obs = hand_observation(state, q_target, task.scale)
        corrupt = changed.clone()
        corrupt[..., 52:76] = 1e5
        corrupt[..., 128:140] = -1e5
        corrupt_obs = hand_observation(corrupt[clip, frame], q_target, task.scale)
        torch.testing.assert_close(obs, corrupt_obs, atol=0, rtol=0)
        static = obs[:, None].expand(-1, 10, -1)
        for kind in ("none", "tac"):
            actor = WujiActor(kind, "window10")
            latent = torch.zeros(2, 256) if kind == "tac" else None
            first, goal = actor_inputs(actor, task, None, state, clip, frame, static, latent, "causal")
            proxy = SimpleNamespace(reference=corrupt, sim=task.sim, next_frame=task.next_frame, scale=task.scale)
            altered, _ = actor_inputs(actor, proxy, None, corrupt[clip, frame], clip, frame, static, latent, "causal")
            torch.testing.assert_close(first, altered, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                actor(static, goal, touch_latent=latent, privileged=torch.ones(2, 40))
            q, _ = command(task, first, clip, frame, torch.zeros_like(first), "causal")
            q2, _ = command(proxy, altered, clip, frame, torch.zeros_like(first), "causal")
            torch.testing.assert_close(q, q2, atol=0, rtol=0)
        future = [gather_hand_reference(x, task.sim.lengths, clip, frame, "future10") for x in (reference, changed)]
        self.assertGreater(float((future[0]-future[1]).abs().max()), 0.)

    def test_finite_window_no_drift_and_replay_online_equivalence(self):
        actor = PressureEncoder("window10").eval()
        tail = torch.rand(2, 10, 240)
        long = torch.cat((tail, torch.rand(2, 116, 240), tail), 1)
        valid = torch.zeros(2, 10, dtype=torch.bool)
        memory = (torch.zeros(2, 10, 32), valid)
        checks = []
        with torch.no_grad():
            for step, frame in enumerate(long.unbind(1), 1):
                memory, z = actor.step(frame, memory)
                if step in (10, 136):
                    checks.append(z)
            _, replay = actor.initialize(tail, torch.ones_like(valid))
        for output in checks:
            torch.testing.assert_close(output, replay, atol=1e-6, rtol=0)

    def test_streaming_buffer_seed_replays_the_current_frame(self):
        encoder = PressureEncoder("streaming").eval()
        frames = torch.rand(2, 10, 240)
        memory = torch.zeros(2, 256)
        with torch.no_grad():
            for frame in frames[:, :-1].unbind(1):
                memory, _ = encoder.step(frame, memory)
            _, online = encoder.step(frames[:, -1], memory)
            _, replay = encoder.initialize(frames, torch.ones(2, 10, dtype=torch.bool), seed=memory)
        torch.testing.assert_close(online, replay, atol=1e-6, rtol=0)

    def test_imagined_tactile_detaches_and_decoder_uses_real_contact(self):
        clip = self.clip
        state = self.task.reference[clip, 6]
        geo = self.geometry(state, clip)
        wm = WujiWorldModel(geo.features.shape[-1], True)
        model = WujiActor("tac", "window10")
        args = (state, geo, state[:, :52], torch.zeros(2, 52), torch.zeros(2, 52), self.geometry.context[clip])
        x = wm.imagined_touch(*args)
        self.assertFalse(x.requires_grad)
        self.assertLess(float(bounded_pressure(torch.full((2 * PRESSURE,), 100.)).max()), 1.)
        valid = torch.ones(2, 10, dtype=torch.bool)
        history = torch.randn(2, 10, 156)
        touch = torch.zeros(2, 10, 240)
        touch[0, 7, 30] = .4
        memory, z = model.pressure.initialize(touch, valid)
        d = ContactDecoder(torch.zeros(2, 19), torch.ones(2, 19))
        self.assertEqual(d.proprio[-2].normalized_shape, (256,))
        self.assertEqual(d.decoder[0].in_features, 512)
        target = self.geometry.reconstruction(geo, clip)
        aux = d.loss(z, history, target, touch, valid, self.geometry.mask[clip])
        grad, = torch.autograd.grad(aux, z, retain_graph=True)
        self.assertGreater(float(grad[0].abs().sum()), 0.)
        self.assertEqual(grad[1].abs().sum().item(), 0.)
        self.assertEqual(float(d.loss(z, history, target, torch.zeros_like(touch), valid, self.geometry.mask[clip]).detach()), 0.)
        _, imagination = model.pressure.step(x, memory)
        (imagination.square().mean() + aux).backward()
        self.assertTrue(all(p.grad is None for p in wm.pressure.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in model.pressure.parameters()))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()) for p in d.parameters()))


class LearnerGraphGate(WujiFixture, unittest.TestCase):
    device = "cuda:0"

    def test_captured_adam_replays_with_independent_cosine_learning_rates(self):
        learner, _ = self.learner(graph=True)
        optimizers = (learner.wm_opt, learner.wm_pressure_opt, learner.actor_opt, learner.critic_opt)
        groups = [opt.param_groups[0] for opt in optimizers]
        rates = [group["lr"] for group in groups]
        self.assertTrue(all(rate.ndim == 0 and rate.is_cuda for rate in rates))
        self.assertEqual(len({rate.data_ptr() for rate in rates}), 4)
        params = [group["params"][-1] for group in groups]
        for param in params:
            with torch.no_grad():
                param.zero_()
            param.grad = torch.ones_like(param)

        def step(_):
            for optimizer in optimizers:
                optimizer.step()
            return tuple(param.detach().clone() for param in params)

        update = Update(step, True)
        for _ in range(4):
            initial = update({})
        self.assertIsNotNone(update.graph.graph)

        end_lr = cosine_lr(.0002, .00005, 5000, 5000)
        learner.set_lr(end_lr)
        after = update({})
        for group, rate, original, changed, multiplier in zip(groups, rates, initial, after, (1., 4., .5, .5)):
            self.assertIs(group["lr"], rate)
            torch.testing.assert_close(original - changed, torch.full_like(original, end_lr * multiplier),
                                       rtol=.002, atol=1e-7)

    def test_critic_warmup_transitions_to_real_bf16_policy_graph(self):
        old_amp, old_sync = networks.AMP_DTYPE, RunningNorm.no_sync
        self.addCleanup(setattr, networks, "AMP_DTYPE", old_amp)
        self.addCleanup(setattr, RunningNorm, "no_sync", old_sync)
        networks.AMP_DTYPE = torch.bfloat16
        RunningNorm.no_sync = True
        learner, starts = self.learner(graph=True)
        learner.update_policy(starts, update_actor=False)
        self.assertEqual(learner.pi_update.graph.calls, 0)
        self.assertFalse(learner.actor_opt.state)
        for _ in range(4):
            result = learner.update_policy(starts, update_actor=True)
        torch.cuda.synchronize()
        self.assertIsNotNone(learner.pi_update.graph.graph)
        self.assertTrue(all(torch.isfinite(value) for value in result))
        self.assertEqual({int(state["step"]) for state in learner.actor_opt.state.values()}, {4})
        self.assertEqual({int(state["step"]) for state in learner.critic_opt.state.values()}, {25})


class PressureGate(unittest.TestCase):
    def test_official_parallel_step_matches_serial(self):
        root = args.manifest.parent
        clips = json.loads(args.manifest.read_text())["clips"][:3]
        for clip in clips:
            clip["path"] = str(root / clip["path"])
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "subset.json"
            manifest.write_text(json.dumps({"clips": clips}))
            serial = EvaluationBatch(manifest, 1, "cuda:0", lanes=1, timing={}, tactile=True)
            parallel = EvaluationBatch(manifest, 1, "cuda:0", lanes=3, timing={}, tactile=True)
            openloop = OpenLoopPolicy()
            openloop.bind(parallel, None)
            self.assertEqual(torch.count_nonzero(openloop(None)).item(), 0)
            for i in range(1, 10):
                targets = parallel.ref_qpos[parallel.clip, i, :52]
                serial.step(targets)
                parallel.step(targets)
                # Native contact reduction can reorder floating-point additions across CUDA streams.
                for name, atol in (("qpos", 1e-4), ("qvel", 2e-3), ("touch", 5e-3), ("valid", 0.)):
                    torch.testing.assert_close(getattr(parallel, name), getattr(serial, name), atol=atol, rtol=0.)

    def test_native_240_taxels_exclude_environment_contacts(self):
        import warp as wp
        from pressure import read_pressure

        wp.init()
        device = "cuda:0"
        def array(x, kind):
            return wp.array(np.asarray(x), dtype=kind, device=device)

        output = wp.zeros((1, 240), dtype=float, device=device)
        count = array([0], wp.int32)
        args = [
            count, array([[0, 1], [0, 2], [0, 3]], wp.vec2i),
            array([0, 0, 0], wp.int32), array([[.01, 0., .01]] * 3, wp.vec3),
            array([np.eye(3)] * 3, wp.mat33), array([[0], [1], [2]], wp.int32),
            array([[2., 50., 100.]], float), array([1, 1, 1], wp.int32), False,
            array([0, 1, 2, 3], wp.int32), array([0, -1, -1, -1], wp.int32),
            array([[0., 0., 10., 10.]], wp.vec4), 1, -1,
            array([[[0., 0., 0.]] * 4], wp.vec3), array([[np.eye(3)] * 4], wp.mat33), 1.,
        ]
        wp.launch(read_pressure, 3, inputs=args, outputs=[output], device=device)
        self.assertEqual(float(wp.to_torch(output).sum()), 0.)
        wp.to_torch(count).fill_(3)
        wp.launch(read_pressure, 3, inputs=args, outputs=[output], device=device)
        loads = wp.to_torch(output)
        normalized = loads / (1. + loads)
        self.assertEqual(tuple(loads.shape), (1, 240))
        self.assertEqual(float(loads.sum()), 2.)
        self.assertEqual(int(normalized.count_nonzero()), 1)
        self.assertTrue(bool(((normalized >= 0) & (normalized < 1)).all()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(add_help=False)
    cli.add_argument("--manifest", required=True, type=Path)
    cli.add_argument("--atlas", required=True, type=Path)
    args, selection = cli.parse_known_args()
    unittest.main(argv=[__file__, *selection])
