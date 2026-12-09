"""Gate A for the native Wuji GRASP SHAC, using the frozen 3tasks assets."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from dex_supermimic.rl.dex_supermimic.grasp_scene import _load_clip
from dex_supermimic.rl.dex_supermimic.grasp_task import GraspTracking
from blinkmimic.wuji.geometry import WujiGeometry, load_atlas, masked_geometry
from blinkmimic.wuji.model import (
    ContactDecoder, PressureEncoder, WujiActor, WujiWorldModel, bounded_pressure, command, gather_hand_reference,
    hand_observation, smooth_reward,
)
from blinkmimic.wuji.physics import actor_inputs
from blinkmimic.wuji.train import _wm_rollout


class WujiGate(unittest.TestCase):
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
        sim = SimpleNamespace(models=models, device="cpu", ref_qpos=torch.tensor(np.stack(pos)),
                              ref_qvel=torch.tensor(np.stack(vel)), object_mask=torch.tensor(mask),
                              lengths=torch.tensor([40, 40]),
                              clip_target_low=torch.full((2, 52), -1e4), clip_target_high=torch.full((2, 52), 1e4))
        cls.task = GraspTracking(sim)
        atlas, slots = load_atlas(file, args.atlas, "cpu")
        cls.geometry = WujiGeometry(cls.task, atlas, slots[list(indices)])
        cls.clip = torch.arange(2)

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
                torch.testing.assert_close(reward, torch.ones_like(reward), atol=2e-6, rtol=0)
                torch.testing.assert_close(da, torch.zeros_like(da), atol=1e-7, rtol=0)
                self.assertEqual(ds[0, 55:58].abs().max().item(), 0.)
        self.assertLess(abs(sign[0]), 1e-4)
        self.assertGreater(sign[1], 0)
        self.assertLess(sign[2], 0)
        self.assertLess(abs(sign[1] - sign[2]), .05)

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
        self.assertLess(float(bounded_pressure(torch.tensor(100.))), 1.)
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


class PressureGate(unittest.TestCase):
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
