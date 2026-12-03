"""Fast checks for the training-only data and rollout schedule used by M1-v3."""

import math
from types import SimpleNamespace
import unittest

import torch

from blinkmimic.buffer import ReplayBuffer
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.networks import Critic, Policy, WorldModel
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_6d, mm3, mv3, so3_exp
from blinkmimic.training_context import rollout_horizon, scene_context_table


class TrainingContextTest(unittest.TestCase):
    def test_context_and_wrist_geometry_are_training_only(self):
        frame = torch.tensor([0, 1, 2])
        table, mapping = scene_context_table(["cup-a", "cup-b", "plug"], ["cup", "cup", "plug"], "cpu")
        self.assertEqual(mapping["clip_object_slots"], [0, 0, 1])
        ctx = table[frame]
        torch.testing.assert_close(ctx[..., :2], torch.tensor([[1., 0.], [1., 0.], [0., 1.]]))
        torch.testing.assert_close(ctx[..., 2:], torch.eye(3))

        robot = get_robot("sharpa")
        kin = Kinematics(robot, "cpu")
        q = torch.zeros(3, 22)
        p = torch.tensor([[.2, .1, .4], [.3, .1, .4], [.4, .1, .4]])
        R = so3_exp(torch.tensor([[0., 0., math.pi / 2]]).expand(3, -1))
        v = torch.zeros_like(p)
        S = (p, R, v, v, q, q)
        bp = kin.forward(*S)[0]
        motion = SimpleNamespace(root_p=p, root_R=R, q=q, body_p=bp, command_root=lambda f: (p[f], R[f]))
        xi = torch.zeros(3, 23)
        mdp = MDP(kin, motion, q[0], xi.shape[-1], wrist_residual=True, include_root_position_error=True)
        action = torch.zeros(3, 28)
        obj = torch.zeros(3, 13)
        goal = torch.randn(3, 6)
        obs = mdp.obs(S, action, xi, frame)
        policy = Policy(87, 6, 28, hist=1, enc_hidden=(16,), dec_hidden=(16,), object_state_dim=13)
        before = policy(obs[:, None], goal, object_hist=obj[:, None]).detach()

        dp = torch.tensor([[.005, -.003, .002]]).expand(3, -1)
        dr = torch.tensor([[.01, .02, -.03]]).expand(3, -1)
        next_wrist = (p + mv3(R, dp), mm3(R, so3_exp(dr)), v, v)
        wm = WorldModel(22, 23, use_prev_action=True, hidden=(16,), object_state_dim=13,
                        object_rotation_geometry=True, action_dim=28, kinematic_wrist=True, scene_ctx_dim=5)
        x = wm.inputs(S, action, action, xi, obj, reference_root=next_wrist, scene_ctx=ctx)
        self.assertEqual(x.shape[-1], wm.in_dim)
        expected = torch.cat((p[:, :2], torch.tensor([[1., 0.]]).expand(3, -1), dp, dr, ctx), dim=-1)
        torch.testing.assert_close(x[:, -15:], expected, atol=1e-6, rtol=0)
        _, predicted = wm.step(S, action, action, xi, obj, reference_root=next_wrist, scene_ctx=ctx)
        self.assertEqual(predicted.shape, obj.shape)

        base = mdp.critic_features(S, frame, xi, obj)
        critic_inputs = mdp.critic_features(S, frame, xi, obj, scene_ctx=ctx)
        world_wrist = torch.cat((p, mat_to_6d(R)), dim=-1)
        context_start = base.shape[-1] - world_wrist.shape[-1]
        critic_ctx = critic_inputs[:, context_start:-world_wrist.shape[-1]]
        self.assertTrue(torch.count_nonzero(critic_ctx, dim=-1).gt(0).all())
        torch.testing.assert_close(critic_inputs, torch.cat((base[:, :context_start], ctx, world_wrist), dim=-1))
        critic = Critic(critic_inputs.shape[-1], hidden=(512, 256, 128))
        self.assertEqual([m.out_features for m in critic.net if isinstance(m, torch.nn.Linear)], [512, 256, 128, 1])
        self.assertEqual(obs.shape[-1], 87)
        torch.testing.assert_close(mdp.obs(S, action, xi, frame), obs, atol=0, rtol=0)
        torch.testing.assert_close(policy(obs[:, None], goal, object_hist=obj[:, None]), before, atol=0, rtol=0)
        print("training context: 2 object + 3 clip bits; WM: 4 world pose + 6 wrist delta; Actor: unchanged 87 observations")

    def test_failure_sampling_falls_back_and_respects_boundaries_after_wrap(self):
        buffer = ReplayBuffer(64, 128, "cpu", num_j=1, xi_dim=1, track_failures=True)
        tr = {name: torch.zeros_like(values[0]) for name, values in buffer.data.items()}
        tr["s"][:, 0] = torch.arange(buffer.N)
        for i in range(80):
            tr["f"].fill_(i)
            tr["cut"].zero_()
            tr["failure"].zero_()
            if i in (52, 70):
                tr["cut"][:4] = True
            if i == 67:
                tr["cut"][4] = True  # normal clip end
            tr["failure"][:4] = i == 70
            tr["done"].copy_(tr["cut"])
            buffer.add(tr)
            if i == 51:
                empty = buffer.failure_window_starts(8, 16)
                self.assertEqual(empty.numel(), 0)
                w = buffer.sample_windows(128, 8, failure_starts=empty, failure_frac=.25)
                self.assertEqual(w["f"].shape, (128, 8))
        starts = buffer.failure_window_starts(8, 16)
        self.assertEqual(starts.shape, (40, 2))
        torch.manual_seed(0)
        w = buffer.sample_windows(128, 8, failure_starts=starts, failure_frac=.25)
        close = (w["s"][:, 0, 0] < 4) & (w["f"][:, 0] >= 54) & (w["f"][:, 0] <= 63)
        self.assertTrue(close[:32].all())
        self.assertTrue((w["mask"][:32] == 1).all())
        share = close.float().mean().item()
        self.assertTrue(.25 <= share <= .28, share)
        print(f"failure windows: {share:.1%}; no-failure fallback, ring wrap and full window checked")

    def test_horizon_changes_at_requested_rounds(self):
        observed = [rollout_horizon(it, 160, 12, 24, 400) for it in (160, 289, 290, 424, 425, 559, 560, 1000)]
        self.assertEqual(observed, [12, 12, 16, 16, 20, 20, 24, 24])
        self.assertEqual(rollout_horizon(0, 160, None, 24, 0), 24)
        print("horizon switches: 160=12, 290=16, 425=20, 560=24")


if __name__ == "__main__":
    unittest.main()
