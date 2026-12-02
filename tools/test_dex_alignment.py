"""Fast checks for Sharpa's training inputs, reference conventions and simulator setup."""

import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from blinkmimic.actions import WRIST_ROTATION_STEP, WRIST_TRANSLATION_STEP
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import GOAL_Q_OFFSET, MotionLib
from blinkmimic.networks import Policy, WorldModel
from blinkmimic.object_sdf import ObjectSDF, object_world_state
from blinkmimic.robot import get_robot
from blinkmimic.rotations import mat_to_6d, mm3, mv3, so3_exp, so3_log
from blinkmimic.training_context import finger_pd_target, imagined_action, normalized_model_error, object_error_floor


class DexAlignmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = get_robot("sharpa")
        cls.kin = Kinematics(cls.robot, "cpu")
        cls.motion = MotionLib.from_dir(args.motion_dir, cls.robot, cls.kin, "cpu", causal_goal=True)
        cls.layout = XiLayout(cls.robot, "cpu")
        cls.mdp = MDP(cls.kin, cls.motion, torch.zeros(22), cls.layout.dim, cls.robot.sensing,
                      include_root_position_error=True, wrist_residual=True)
        cls.objects = resolve_object_mjcfs(args.object_mjcf_dir, cls.motion.clip_object_ids, True)
        cls.fixtures = resolve_context_mjcfs(args.context_manifest, cls.motion.names)

    def test_sdf_cuda_compiled_surface_inside_and_far(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.xml"
            path.write_text('''<mujoco><worldbody><body><freejoint/>
                <geom type="box" size=".05 .04 .03" mass="1.0"/>
                </body></worldbody></mujoco>''')
            sdf = ObjectSDF([path, next(iter(self.objects.values()))], args.cache_dir, "cuda:0")
        points = torch.tensor([
            [[0.05, 0, 0], [0, 0, 0], [.4, 0, 0], [.5, 0, 0]],
            [[.01, .02, .03], [0, 0, 0], [.4, .1, .1], [.5, .1, .1]],
        ], device="cuda", requires_grad=True)
        ids = torch.tensor([0, 1], device="cuda")
        d, n = torch.compile(sdf.query, fullgraph=True)(ids, points)
        grad, = torch.autograd.grad(d.sum() + .01 * n.sum(), points)
        self.assertEqual(sdf.packed_grid.shape, (1, 4, 100, 48, 48))
        self.assertTrue(all(torch.isfinite(t).all() for t in (d, n, grad)))
        self.assertLess(abs(d[0, 0].item()), .003)
        self.assertLess(d[0, 1].item(), 0)
        self.assertGreater(d[0, 2].item(), 0)
        self.assertAlmostEqual((d[0, 3] - d[0, 2]).item(), .1, places=6)
        self.assertAlmostEqual(grad[0, 3, 0].item(), 1.0, places=5)
        self.assertGreater(sdf.props[1, 0].item(), 0)
        self.assertLess(sdf.packed_grid[:, 0, 51:99].min().item(), 0)
        print(f"SDF CUDA compiled: surface={d[0,0].item():.6g} m, inside={d[0,1].item():.6g} m, far gradient=1")

    def test_pd_target_and_shared_training_features(self):
        motion = self.motion
        f = motion.clip_start[:1] + 10
        S = motion.ref_state(f)
        p, R, v, w, q, _ = S
        Rt = R.transpose(-1, -2)
        O = torch.cat((mv3(Rt, motion.object_p[f] - p), so3_log(mm3(Rt, motion.object_R[f])),
                       mv3(Rt, motion.object_v[f] - v), mv3(Rt, motion.object_w[f] - w), torch.ones(1, 1)), -1)
        a = torch.full((1, 28), .015, requires_grad=True)
        target = finger_pd_target(motion.command_joints(f), a)
        target_grad, = torch.autograd.grad(target.sum(), a)
        torch.testing.assert_close(target_grad, torch.cat((torch.zeros(1, 6), torch.ones(1, 22)), -1))
        sdf = ObjectSDF(list(self.objects.values()), args.cache_dir, "cpu")
        hand = sdf.hand_features(self.kin, S, O, torch.zeros(1, dtype=torch.long))
        self.assertEqual(hand.shape, (1, 90))
        torch.testing.assert_close(hand[:, -10:-7], motion.object_p[f])
        model = WorldModel(22, self.layout.dim, hidden=(16,), use_prev_action=True, object_state_dim=13,
                           object_rotation_geometry=True, action_dim=28, kinematic_wrist=True,
                           dex_pd_target=True, hand_object_dim=90)
        xi = torch.zeros(1, self.layout.dim)
        next_wrist = motion.ref_state(f + 1)[:4]
        inputs = model.inputs(S, a, torch.zeros_like(a), xi, O, reference_root=next_wrist,
                              pd_target=target, hand_object=hand)
        torch.testing.assert_close(inputs[:, -134:], torch.cat((target, target - q, hand), -1))
        floor = object_error_floor()
        self.assertTrue((floor[:3] == .001).all())
        err = floor.clone()
        err[-1] = 200
        self.assertEqual(normalized_model_error(err, floor, True).item(), 1)
        base = self.mdp.critic_features(S, f, xi, O)
        critic = self.mdp.critic_features(S, f, xi, O, hand_object=hand)
        torch.testing.assert_close(critic[:, :-98], base)
        torch.testing.assert_close(critic[:, -98:-8], hand)
        torch.testing.assert_close(critic[:, -8:], torch.zeros(1, 8), atol=1e-5, rtol=0)
        self.assertEqual(motion.goal(f, 1).shape[-1], 59)
        print("PD target and error: 22+22; shared geometry: 90; critic tracking error: 8; critic goal: 59")

    def test_causal_history_and_three_dimensional_wrist(self):
        m = self.motion
        f = m.clip_start[:1] + 10
        goal = m.goal(f, 5)
        frame = int(f[0])
        feats = goal.reshape(1, 5, 59)
        torch.testing.assert_close(feats[0, :, GOAL_Q_OFFSET:GOAL_Q_OFFSET+22], m.q[frame-4:frame+1])
        S = m.ref_state(f)
        obs = self.mdp.obs(S, torch.zeros(1, 28), torch.zeros(1, self.layout.dim), f)
        policy = Policy(87, 295, 28, hist=1, enc_hidden=(16,), dec_hidden=(16,))
        before = policy(obs[:, None], goal)
        names = ("root_p", "root_R", "q", "goal_root_v_local", "goal_root_w_local", "goal_qd", "object_p")
        saved = {name: getattr(m, name)[frame+1:].clone() for name in names}
        try:
            for name in names:
                getattr(m, name)[frame+1:] += 100
            torch.testing.assert_close(m.goal(f, 5), goal, atol=0, rtol=0)
            torch.testing.assert_close(policy(obs[:, None], m.goal(f, 5)), before, atol=0, rtol=0)
        finally:
            for name, data in saved.items():
                getattr(m, name)[frame+1:] = data
        angles = torch.tensor([a + delta for a in (-math.pi/2, math.pi/2, math.pi) for delta in (-1e-4, 1e-4)])
        rotvec = torch.zeros(6, 3)
        rotvec[:, 1] = angles
        R = so3_exp(rotvec)
        offset = torch.tensor([[.021, .013, .047]]).expand(6, -1)
        expected = mv3(R.transpose(-1, -2), offset)
        actual = mv3(self.mdp.wrist_basis_t(R), offset)
        torch.testing.assert_close(actual, expected)
        self.assertLess((actual[::2] - actual[1::2]).abs().max().item(), 1e-4)
        self.assertLess((mat_to_6d(R[::2]) - mat_to_6d(R[1::2])).abs().max().item(), 3e-4)
        print("Actor: 87 proprioceptive values and 5×59 past-goal values; future changes leave logits bitwise unchanged")

    def test_sharpa_dr_and_reference_object_velocity(self):
        m = self.motion
        cfg = make_sim(self.robot, object_count=len(self.objects)+len(set(self.fixtures.values())))
        env = TrackingSim(cfg, 4, self.robot, m, self.mdp, "cpu", object_mjcfs=self.objects,
                          context_mjcfs=self.fixtures, dynamic_object=True, object_ref_velocity=True,
                          action_mode="dex_residual", residual_ema=1., bin_fix=True)
        frame = m.object_v.norm(dim=-1).argmax().expand(4)
        env.reset(torch.arange(4), frame)
        actual = env.state()
        offsets = (actual[0] - m.root_p[frame]).abs().max().item()
        self.assertLessEqual(offsets, .005001)
        friction = env.sim.model.geom_friction[:, env.randomizer.friction_geoms, 0]
        self.assertTrue((friction >= .7).all() and (friction <= 1.2).all())
        initial_v = object_world_state(actual, env.object_state())[2]
        torch.testing.assert_close(initial_v, m.object_v[frame], atol=1e-5, rtol=0)
        self.assertGreater(initial_v.norm(dim=-1).min().item(), 0)
        print(f"Sharpa reset: max per-axis shift={offsets*1000:.3f} mm, friction={friction.min():.3f}..{friction.max():.3f}, reference object velocity verified")

    def test_sim_and_imagination_share_executed_ema(self):
        env = TrackingSim(make_sim(self.robot), 2, self.robot, self.motion, self.mdp, "cpu",
                          eval_mode=True, action_mode="dex_residual", residual_scale=.5,
                          residual_clip=.6, residual_ema=.4)
        env.reset(torch.arange(2), self.motion.clip_start[:2])
        logits = torch.stack((torch.linspace(-1, 1, 28), torch.linspace(-.1, .1, 28)))
        maximum = 0.
        for direction in (1, -1, 1, -1):
            previous = env.a_prev.clone()
            raw = (logits * direction).requires_grad_()
            imagined = imagined_action(raw, previous, "dex_residual", True, .5, .6, .4)
            with torch.no_grad():
                step = env.step_core(raw)
            maximum = max(maximum, (step["a"] - imagined).abs().max().item())
            torch.testing.assert_close(env.a_prev, imagined, atol=1e-7, rtol=0)
            torch.testing.assert_close(step["a_prev"], previous, atol=0, rtol=0)
            expected_fingers = previous[:, 6:] + .4 * (.5 * raw[:, 6:].tanh() - previous[:, 6:])
            torch.testing.assert_close(step["a"][:, 6:], expected_fingers, atol=1e-7, rtol=0)
            delta = (imagined - previous).abs()
            self.assertLessEqual(delta[:, :3].max().item(), WRIST_TRANSLATION_STEP + 1e-7)
            self.assertLessEqual(delta[:, 3:6].max().item(), WRIST_ROTATION_STEP + 1e-7)
            grad, = torch.autograd.grad(imagined.sum(), raw)
            self.assertTrue(torch.isfinite(grad).all() and (grad[:, 6:] > 0).all())
        self.assertLess(maximum, 1e-6)
        env.reset(torch.arange(2), self.motion.clip_start[:2])
        self.assertEqual(env.a_prev.abs().max().item(), 0)
        print(f"env.step_core / imagined_action: max action discrepancy {maximum:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    for flag in ("motion_dir", "object_mjcf_dir", "context_manifest", "cache_dir"):
        parser.add_argument(f"--{flag}", required=True)
    args, test_args = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *test_args])
