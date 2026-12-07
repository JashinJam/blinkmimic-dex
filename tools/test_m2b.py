"""Checks for the M2b reward, reset sampling and timing contract."""

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from blinkmimic.env import TrackingSim
from blinkmimic.mdp import RewardCfg, flashdex_object_features, wuji_object_rot_score, wuji_wrist_finger_costs
from blinkmimic.training_context import StageTimings


class M2bTest(unittest.TestCase):
    def test_wrist_costs_and_o2_velocity(self):
        previous = torch.zeros(2, 28)
        action = previous.clone()
        action[0, :3], action[0, 3:6], action[0, 6:] = .002, .0174532925, .05
        wrist, fingers, magnitude = wuji_wrist_finger_costs(action, previous)
        torch.testing.assert_close(wrist, torch.tensor([1., 0.]))
        torch.testing.assert_close(fingers, torch.tensor([1., 0.]))
        torch.testing.assert_close(magnitude, torch.tensor([.020002, 0.]), atol=1e-6, rtol=0)
        raw_object = torch.zeros(2, 13)
        raw_object[:, 6:12] = torch.tensor([-.5, 2., 10., -5., 10., 50.])
        saved = raw_object.clone()
        actor = flashdex_object_features(raw_object)
        torch.testing.assert_close(actor[:, 7:10], saved[:, 6:9].tanh())
        torch.testing.assert_close(actor[:, 10:13], (saved[:, 9:12] / 5).tanh())
        torch.testing.assert_close(raw_object, saved, atol=0, rtol=0)
        torch.testing.assert_close(flashdex_object_features(raw_object, limit_velocity=False)[:, 7:], saved[:, 6:12])

    def test_object_rotation_kernel(self):
        c = RewardCfg()
        angles = torch.tensor([math.pi / 2, 2 * math.pi / 3], requires_grad=True)
        score = wuji_object_rot_score(angles.square(), c.wuji_object_rot_std)
        grad, = torch.autograd.grad(score.sum(), angles)
        self.assertTrue((grad < -.1).all())
        self.assertEqual((c.wuji_object_pose_weight, c.wuji_hand_object_weight,
                          c.wuji_hand_tracking_weight, c.wuji_action_smooth_weight), (.5, .3, .2, -.05))
        print("90/120 degree rotation gradients:", grad.tolist())

    def test_reset_distribution(self):
        sim = TrackingSim.__new__(TrackingSim)
        sim.motion = SimpleNamespace(num_bins=3, bin_start=torch.tensor([0, 50, 100]),
                                     clip_end=torch.tensor([149]), bin_clip=torch.zeros(3, dtype=torch.long))
        sim.bin_G = torch.tensor([0., .5, 1.])
        sim.G_max = 1
        sim.bin_w_avg = torch.full((3,), 1 / 3)
        sim.fail_reset = 0.
        sim.focus_static = False
        sim.focus_q = None
        sim._world_asset = None
        sim.device = "cpu"
        with patch("torch.multinomial", return_value=torch.arange(3)) as multinomial:
            sim.sample_frames(3)
        probs = multinomial.call_args.args[0]
        soft = torch.softmax(-5 * sim.bin_G, 0)
        torch.testing.assert_close(probs, .7 / 3 + .25 * soft + .05 * (.999 / 3 + .001 * soft))
        self.assertTrue((probs >= .7 / 3).all())

    def test_stage_time_window(self):
        timings = StageTimings("cpu")
        with patch("blinkmimic.training_context.time.perf_counter", side_effect=[0, .01, .03, .06, 1, 1.02, 1.06, 1.12]):
            for _ in range(2):
                timings.add(*(timings.mark() for _ in range(4)))
        torch.testing.assert_close(torch.tensor(timings.mean_ms()), torch.tensor([15., 30., 45.]))
        self.assertEqual(timings.fields, ("collect_ms", "wm_ms", "pi_ms"))
        self.assertEqual(timings.pending, [])


if __name__ == "__main__":
    unittest.main()
