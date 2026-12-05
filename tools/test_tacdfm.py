"""Phase 3 Actor, reconstruction and streaming-gradient release gates."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

from blinkmimic.buffer import ReplayBuffer
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import MotionLib
from blinkmimic.networks import Policy, TacReconstruction, WorldModel
from blinkmimic.robot import get_robot
from blinkmimic.tacdfm import PAD_DIM, contacted_history, reconstruction_target, tactile_loss


class TacDFMTests(unittest.TestCase):
    def test_no_object_teacher_future_or_auxiliary_decoder_in_actor(self):
        robot = get_robot("sharpa")
        kin = Kinematics(robot, "cpu")
        motion = MotionLib.from_dir(str(opts.run/"holdout/motions_eval"), robot, kin, "cpu", causal_goal=True)
        motion.load_human_commands(opts.run/"holdout/commands_eval")
        f = motion.clip_start[:2] + 3
        mdp = MDP(kin, motion, torch.zeros(22), 23, wrist_residual=True, proprio_only=True)
        state = motion.ref_state(f)
        a_prev, xi = torch.zeros(2, 28), torch.zeros(2, 23)
        obs = mdp.obs(state, a_prev, xi, f).unsqueeze(1).expand(-1, 4, -1)
        self.assertEqual(obs.shape[-1], 78)
        goal = motion.goal(f, 5)
        command = motion.human_commands
        future = torch.arange(motion.num_frames) > (motion.clip_start[motion.clip_id] + 3)
        altered = {}
        for field in ("p", "R", "q", "v_local", "w_local", "qd"):
            tensor = getattr(command, field).clone()
            tensor[future] += .5
            altered[field] = tensor
        for physical in (False, True):
            policy = Policy(78, motion.goal_dim(5), 28, hist=4, enc_hidden=(32,), dec_hidden=(32,),
                            context_dim=8 if physical else 0, context_z_dim=8, physical_tactile=physical)
            self.assertEqual(policy.object_state_dim, 0)
            self.assertIsNone(policy.object_norm)
            self.assertFalse(any("rec" in k for k in policy.state_dict()))
            context = policy.tactile_encoder.step(torch.zeros(2, PAD_DIM))[1] if physical else None
            expected = policy(obs, goal, context=context)
            self.assertTrue(torch.equal(expected, policy(obs, goal, context=context, object_hist=torch.randn(2, 4, 13)*50)))
            motion.human_commands = replace(command, **altered)
            motion.root_p, motion.root_R, motion.q = motion.root_p+.5, motion.root_R+.5, motion.q+.5
            self.assertTrue(torch.equal(obs[:, -1], mdp.obs(state, a_prev, xi, f)))
            self.assertTrue(torch.equal(expected, policy(obs, motion.goal(f, 5), context=context)))
            motion.human_commands = command
        motion.human_commands = replace(command, p=command.p+1, R=command.R+1, q=command.q+1)
        self.assertTrue(torch.equal(obs[:, -1], mdp.obs(state, a_prev, xi, f)))
        print("Actor object/teacher/future disturbance and goal-free proprioception max diff: 0.0")

    def test_streaming_grucell_with_reset_and_buffer_padding(self):
        pi = Policy(8, 6, 3, hist=4, enc_hidden=(32,), dec_hidden=(32,), context_dim=5,
                    context_hidden=13, context_z_dim=5, physical_tactile=True)
        enc = pi.tactile_encoder
        x = torch.randn(3, 4, PAD_DIM)
        h_ref, z_ref = enc.warm_start(x, torch.ones(3, 4, dtype=torch.bool))
        h = None
        for sample in x.unbind(1):
            h, z = enc.step(sample, h)
        torch.testing.assert_close(z, z_ref, atol=1e-6, rtol=0)
        batch = nn.GRU(enc.gru.input_size, enc.gru.hidden_size, batch_first=True)
        batch.load_state_dict({f"{key}_l0": value for key,value in enc.gru.state_dict().items()})
        _, batch_h = batch(enc.spatial(x))
        torch.testing.assert_close(h_ref, batch_h[0], atol=1e-5, rtol=0)
        buffer = ReplayBuffer(8, 1, "cpu", 1, 1, tactile_dim=PAD_DIM, tactile_properties=True)
        row = {key: values[0].clone() for key, values in buffer.data.items()}
        for i in range(5):
            row["ep_step"].fill_(i if i < 3 else i-3)
            row["tactile"].fill_(i)
            buffer.add(row)
        _, hist = buffer.starts_at(torch.tensor([4]), torch.tensor([0]), 4)
        self.assertEqual(hist["tactile_valid"].tolist(), [[False, False, True, True]])
        h_pad, _ = enc.warm_start(hist["tactile"], hist["tactile_valid"])
        h_reset, _ = enc.step(hist["tactile"][:, -2], h[:1], torch.tensor([True]))
        h_real, _ = enc.step(hist["tactile"][:, -1], h_reset)
        torch.testing.assert_close(h_pad, h_real, atol=1e-6, rtol=0)

    def test_real_contact_reconstruction_and_imagined_gradient_cut(self):
        torch.manual_seed(3)
        policy = Policy(8, 6, 6, hist=4, enc_hidden=(32,), dec_hidden=(32,), context_dim=5,
                        context_hidden=12, context_z_dim=5, physical_tactile=True)
        decoder = TacReconstruction(32, 5)
        wm = WorldModel(3, 1, hidden=(16,), object_state_dim=13, hand_object_dim=6, action_dim=6,
                        physical_tactile=True).requires_grad_(False)
        tactile = torch.zeros(3, 4, PAD_DIM)
        tactile[0, -1, :7] = torch.tensor([1., .5, .1, .03, .5, -.4, .2])
        valid = torch.ones(3, 4, dtype=torch.bool)
        hidden, context = policy.tactile_encoder.warm_start(tactile, valid)
        contacted = contacted_history(tactile, valid)
        self.assertEqual(contacted.tolist(), [True, False, False])
        obs, goal = torch.randn(3, 4, 8), torch.randn(3, 6)
        state = (torch.zeros(3, 3), torch.eye(3).expand(3, -1, -1), torch.randn(3, 3), torch.randn(3, 3),
                 torch.randn(3, 3), torch.randn(3, 3))
        obj = torch.randn(3, 13) * .2
        properties = torch.rand(3, 4).log()
        target = reconstruction_target(state, obj, properties)
        self.assertEqual(target.shape, (3, 19))
        self.assertTrue(torch.equal(target[:, 9:12], obj[:, 6:9] + state[2]))
        loss_empty = decoder.loss(context, obs.flatten(-2), target, torch.zeros_like(contacted))
        self.assertEqual(float(loss_empty), 0.)
        self.assertEqual(float(decoder.target_norm.count), 0.)
        rec_loss = decoder.loss(context, obs.flatten(-2), target, contacted)
        self.assertEqual(float(decoder.target_norm.count), 1.)
        nn.init.normal_(wm.net[-1].weight, std=.04)
        predicted = []
        for _ in range(24):
            logits = policy(obs, goal, context=context)
            state, obj = wm.step(state, logits*.05, logits.detach(), torch.zeros(3, 1), obj,
                                 hand_object=torch.zeros(3, 6))
            touch = wm.predict_tactile(state, obj, torch.zeros(3, 6))
            touch.retain_grad()
            predicted.append(touch)
            hidden, context = policy.tactile_encoder.imagined_step(touch, hidden)
        physical = obj[..., :3].square().mean() + state[4].square().mean()
        objective = physical + policy(obs, goal, context=context).mean() + rec_loss
        objective.backward()
        for layer in (policy.tactile_encoder.pad_mlp, policy.tactile_encoder.gru, policy.tactile_encoder.to_z,
                      decoder, policy.enc, policy.dec):
            self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                                for p in layer.parameters()))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in layer.parameters()))
        self.assertTrue(all(p.grad is None for p in wm.parameters()))
        self.assertTrue(all(t.grad is None for t in predicted))
        self.assertIsNone(WorldModel(3, 1, hidden=(16,)).tactile_head)

    def test_world_model_touch_losses_ignore_invalid_steps_and_empty_signals(self):
        prediction = torch.zeros(3, 2, PAD_DIM, requires_grad=True)
        target = torch.zeros_like(prediction)
        target[0, 1, :3] = torch.tensor([1., .5, .25])
        target[2, 1, :3] = torch.tensor([1., 999., 999.])
        valid = torch.tensor([[True, True], [True, True], [True, False]])
        loss, stats = tactile_loss(prediction, target, valid)
        loss.backward()
        self.assertEqual(float(stats[-1]), 1.)
        self.assertTrue(torch.equal(prediction.grad[2, 1], torch.zeros(PAD_DIM)))
        self.assertTrue(torch.equal(prediction.grad[1, 1, 1:7], torch.zeros(6)))
        self.assertTrue(bool(torch.isfinite(prediction.grad).all()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run", type=Path, required=True)
    opts, test_args = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *test_args])
