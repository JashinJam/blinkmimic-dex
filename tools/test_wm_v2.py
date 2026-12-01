"""The five V2.1 M0 checks, using the same Sharpa clip and assets as native training."""

import argparse
import sys
from types import SimpleNamespace
import unittest

import torch

from blinkmimic.actions import (
    WRIST_DIM, WRIST_ROTATION, WRIST_ROTATION_STEP, WRIST_TRANSLATION, WRIST_TRANSLATION_STEP,
    fixed_wrist, wrist_residual, wrist_target,
)
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Critic, WorldModel
from blinkmimic.robot import get_robot


class WorldModelV21Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = args.device
        cls.robot = get_robot("sharpa")
        cls.kin = Kinematics(cls.robot, cls.device)
        cls.motion = MotionLib.from_dir(args.motion_dir, cls.robot, cls.kin, cls.device, causal_goal=True)
        cls.layout = XiLayout(cls.robot, cls.device)
        cls.object_mjcfs = resolve_object_mjcfs(args.object_mjcf_dir, cls.motion.clip_object_ids, True)
        cls.context_mjcfs = resolve_context_mjcfs(args.context_manifest, cls.motion.names)
        cls.env = cls.make_env(wrist=True)

    @classmethod
    def make_env(cls, wrist):
        cfg = make_sim(cls.robot, object_count=len(cls.object_mjcfs) + len(set(cls.context_mjcfs.values())))
        mdp = MDP(cls.kin, cls.motion, torch.tensor(cls.robot.default_joint_pos_list(), device=cls.device),
                  cls.layout.dim, cls.robot.sensing,
                  include_root_position_error=cls.robot.include_root_position_error, wrist_residual=wrist)
        return TrackingSim(cfg, 1, cls.robot, cls.motion, mdp, cls.device, eval_mode=True,
                           dynamic_object=True, object_mjcfs=cls.object_mjcfs, context_mjcfs=cls.context_mjcfs,
                           action_mode="dex_residual", residual_ema=1.0)

    def reset(self, env):
        ids = torch.zeros(1, dtype=torch.long, device=self.device)
        env.done_eval.zero_()
        env.failed_eval.zero_()
        env.reset(ids, self.motion.clip_start[:1])
        env.refresh()

    def test_1_compiled_collision_dimensions(self):
        self.reset(self.env)
        self.env.step(torch.zeros(1, 28, device=self.device))
        model = self.env.sim.mj_model
        for name, prefix in (("hand", "robot/collision_"), ("object", "object_")):
            dims = [int(model.geom_condim[i]) for i in range(model.ngeom)
                    if model.geom(i).name.startswith(prefix) and (model.geom_contype[i] or model.geom_conaffinity[i])]
            self.assertTrue(dims, name)
            self.assertEqual(set(dims), {4})
            print(f"{name}: {len(dims)} active geoms, condim=4")

    def test_2_action_limits_and_zero_matches_legacy(self):
        legacy = self.make_env(wrist=False)
        for env in (self.env, legacy):
            self.reset(env)
        self.assertEqual(self.env.a_prev.shape, (1, 28))
        for _ in range(2):
            self.env.step(torch.zeros(1, 28, device=self.device))
            legacy.step(torch.zeros(1, 22, device=self.device))
            for actual, original in zip(self.env.state()[:4], legacy.state()[:4]):
                torch.testing.assert_close(actual, original, rtol=0.0, atol=0.0)
        self.reset(self.env)
        zero = torch.zeros(1, WRIST_DIM, device=self.device)
        previous = zero
        max_step, max_offset = zero, zero
        for sign in [1] * 6 + [-1] * 10 + [1] * 10:
            action = torch.full((1, 28), float(sign * 20), device=self.device)
            transition = self.env.step(action)
            actual, fingers = transition["a"].split((WRIST_DIM, 22), -1)
            torch.testing.assert_close(transition["a_prev"][..., :WRIST_DIM], previous, rtol=0.0, atol=0.0)
            torch.testing.assert_close(fingers, 0.5 * action[..., WRIST_DIM:].tanh(), rtol=0.0, atol=0.0)
            max_step = torch.maximum(max_step, (actual - previous).abs())
            max_offset = torch.maximum(max_offset, actual.abs())
            previous = actual
        for value, linear, angular in (
            (max_step, WRIST_TRANSLATION_STEP, WRIST_ROTATION_STEP),
            (max_offset, WRIST_TRANSLATION, WRIST_ROTATION),
        ):
            self.assertLessEqual(value[..., :3].max().item(), linear + 1e-8)
            self.assertLessEqual(value[..., 3:].max().item(), angular + 1e-8)
        print(f"max step: {1000 * max_step[..., :3].max():.6f} mm, {max_step[..., 3:].rad2deg().max():.6f} deg")
        print(f"max offset: {100 * max_offset[..., :3].max():.6f} cm, {max_offset[..., 3:].rad2deg().max():.6f} deg")
        self.reset(self.env)
        self.assertEqual(self.env.a_prev.count_nonzero().item(), 0)
        print("zero action wrist values match the legacy path exactly")

    def test_3_imagined_wrist_matches_physics_and_backpropagates(self):
        self.reset(self.env)
        S = self.env.state()
        previous = self.env.a_prev.clone()
        logits = torch.tensor([[0.03, -0.04, 0.06, -0.07, 0.05, 0.08]], device=self.device, requires_grad=True)
        executed = wrist_residual(logits, previous[..., :WRIST_DIM])
        residual = torch.cat((executed, previous[..., WRIST_DIM:]), dim=-1)
        f1 = self.env.f + 1
        wrist = wrist_target(S, self.motion.ref_state(f1)[:4], executed, CONTROL_DT,
                             fixed_wrist(executed, previous[..., :WRIST_DIM]))
        wm = WorldModel(22, self.layout.dim, hidden=(32,), object_state_dim=13, object_rotation_geometry=True,
                        use_prev_action=True, action_dim=28, kinematic_wrist=True).to(self.device)
        self.assertEqual(wm.out_dim, 57)  # 22 joint positions + 22 velocities + 13 object fields
        predicted, _ = wm.step(S, residual, previous, self.layout.normalize(self.env.xi),
                               self.env.object_state(), reference_root=wrist)
        self.env.step(torch.cat((logits.detach(), previous[..., WRIST_DIM:]), dim=-1))
        errors = [(imagined.detach() - real).abs().max().item()
                  for imagined, real in zip(predicted[:4], self.env.state()[:4])]
        self.assertLess(max(errors), 1e-5)
        gradient = torch.autograd.grad(predicted[2].sum() + predicted[3].sum(), logits)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue((gradient != 0).all())
        print(f"wrist p/R/v/w max component error: {errors}, min abs gradient: {gradient.abs().min():.5g}")

    def test_4_soft_object_failure_in_world_coordinates(self):
        root = torch.tensor([[1.0, 2.0, 0.5]], device=self.device)
        rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], device=self.device)
        ref_obj = root + torch.tensor([[0.0, 0.1, 0.0]], device=self.device)
        motion = SimpleNamespace(root_p=root, root_R=rotation, object_p=ref_obj)
        mdp = MDP(self.kin, motion, torch.zeros(22, device=self.device), 0, task_object_fail_m=0.20)
        obj = torch.zeros(3, 13, device=self.device)
        obj[:, 0] = torch.tensor([0.1, 0.3, 0.4], device=self.device)
        obj.requires_grad_()
        frames = torch.zeros(3, dtype=torch.long, device=self.device)
        done = mdp.soft_termination((root, rotation), frames, object_state=obj)
        torch.testing.assert_close(done, done.new_tensor([0.0, 0.5, 0.9933]), atol=1e-4, rtol=0.0)
        done[-1].backward()
        self.assertGreater(obj.grad[-1, 0].item(), 0.0)
        print(f"object failure probabilities at 0/20/30 cm: {done.detach().tolist()}")

    def test_5_native_warmup_and_ten_critic_updates(self):
        ck = torch.load(args.native_checkpoint, map_location=self.device, weights_only=True)
        self.assertEqual(ck["args"]["warmup_steps"], 64)
        self.assertEqual(ck["args"]["wm_only_iters"], 80)
        self.assertEqual(ck["iteration"], 90)
        self.assertEqual(ck["sim_steps"], 154)
        for optimizer in ("opt_pi", "opt_v"):
            self.assertEqual({int(state["step"]) for state in ck[optimizer]["state"].values()}, {10})
        counts = [int(ck["pi"][f"{name}_norm.count"]) for name in ("obs", "goal", "object")]
        counts.append(int(ck["critic"]["norm.count"]))
        self.assertTrue(all(count > 0 for count in counts))
        self.assertEqual(counts[-1], int(ck["critic_target"]["norm.count"]))
        for key in ("mean", "var", "count"):
            torch.testing.assert_close(ck["critic"][f"norm.{key}"], ck["critic_target"][f"norm.{key}"])
        print(f"obs/goal/object/critic samples: {counts}; actor and critic optimizer steps: 10 each")
        self.reset(self.env)
        samples = []
        for _ in range(5):
            frame = self.env.f
            features = self.env.mdp.critic_features(self.env.state(), frame, self.layout.normalize(self.env.xi),
                                                   self.env.object_state())
            samples.append(torch.cat((features, self.motion.goal(frame, ck["args"]["goal_frames"]), self.env.a_prev), -1))
            self.env.step(torch.zeros_like(self.env.a_prev))
        inputs = torch.cat(samples)
        for name in ("critic", "critic_target"):
            model = Critic(inputs.shape[-1]).to(self.device)
            model.load_state_dict(ck[name], strict=True)
            self.assertTrue(all(torch.isfinite(value).all() for value in ck[name].values()))
            with torch.no_grad():
                values = model(inputs)
            self.assertTrue(torch.isfinite(values).all())
            self.assertGreaterEqual(values.min().item(), Critic.VALUE_MIN)
            self.assertLessEqual(values.max().item(), Critic.VALUE_MAX)
            print(f"{name} value range after 10 native updates: [{values.min():.6f}, {values.max():.6f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--motion_dir", required=True)
    parser.add_argument("--object_mjcf_dir", required=True)
    parser.add_argument("--context_manifest", required=True)
    parser.add_argument("--native_checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args, test_args = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *test_args])
