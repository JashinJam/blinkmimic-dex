"""Hard invariants for the Phase 2 causal command path."""

import argparse
import ast
import csv
import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from blinkmimic.actions import (
    WRIST_ROTATION, WRIST_ROTATION_STEP, WRIST_TRANSLATION, WRIST_TRANSLATION_STEP, wrist_step_target,
)
from blinkmimic.dr import XiLayout
from blinkmimic.env import TrackingSim, make_sim, resolve_context_mjcfs, resolve_object_mjcfs
from blinkmimic.kinematics import Kinematics
from blinkmimic.mdp import MDP, flashdex_object_features, wuji_wrist_finger_costs
from blinkmimic.motion import CONTROL_DT, MotionLib
from blinkmimic.networks import Policy, WorldModel
from blinkmimic.robot import get_robot
from blinkmimic.rotations import so3_exp
from blinkmimic.training_context import finger_pd_target, imagined_action
from build_spider_o1_commands import fold_commands, hold_command_cache, hold_teacher, smooth_commands
from convert_spider_sharpa import FoldedHand
from eval_hold_stability import HOLD_STEPS, checkpoint_for_nominal_commands, extend_motion, measure_clip


LIMITS = .08, .5236


def trainer_functions(namespace):
    # The CLI runs training at import time. Exercise just its actual transition
    # and feature functions against small real simulator and model instances.
    file = Path(__file__).resolve().parents[1]/"src/blinkmimic/train.py"
    names = {"_imag_action","_model_step","_imag_step","_actor_goal","_pd_target","_wm_norm_data","_reward_term"}
    defs = [node for node in ast.parse(file.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names]
    assert len(defs) == len(names)
    exec(compile(ast.Module(body=defs, type_ignores=[]), str(file), "exec"), namespace)
    return namespace


class O1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        cls.robot = get_robot("sharpa")
        cls.kin = Kinematics(cls.robot, "cpu")
        with (opts.run/"train_candidates.csv").open(newline="") as stream:
            cls.source = next(csv.DictReader(stream))
        cls.file = cls.source["motion_path"]
        cls.layout = XiLayout(cls.robot, "cpu")
        cls.motion = cls.make_motion()
        cls.motion.load_human_commands(opts.run/"train/commands")
        cls.mdp = MDP(cls.kin, cls.motion, torch.zeros(22), cls.layout.dim, cls.robot.sensing,
                      include_root_position_error=True, wrist_residual=True,
                      wrist_translation_limit=LIMITS[0], wrist_rotation_limit=LIMITS[1])
        objects = resolve_object_mjcfs(str(opts.run/"objects"), cls.motion.clip_object_ids, True)
        ctx = resolve_context_mjcfs(str(opts.run/"train/context_manifest.csv"), cls.motion.names)
        cls.env = TrackingSim(make_sim(cls.robot, object_count=len(objects)+len(set(ctx.values()))), 1, cls.robot,
                              cls.motion, cls.mdp, "cpu", eval_mode=True, dynamic_object=True,
                              object_mjcfs=objects, context_mjcfs=ctx, object_ref_velocity=True,
                              action_mode="dex_residual", residual_ema=.4, eval_init_human_command=True)

    @classmethod
    def make_motion(cls):
        return MotionLib([cls.file], cls.kin, "cpu", cls.robot.load_motion, causal_goal=True)

    def reset(self):
        self.env.done_eval.zero_()
        self.env.failed_eval.zero_()
        self.env.reset(torch.tensor([0]), self.motion.clip_start)
        self.env.refresh()

    def test_zero_teacher_leakage(self):
        pi = Policy(self.mdp.obs_dim, self.motion.goal_dim(5), 28, hist=1, enc_hidden=(32,),
                    dec_hidden=(32,), object_state_dim=13)
        self.motion.causal_goal = True

        def run():
            self.reset()
            s = self.env.state()
            torch.testing.assert_close(s[0], self.motion.command_root(self.env.f)[0], rtol=0, atol=1e-7)
            torch.testing.assert_close(s[4], self.motion.command_joints(self.env.f), rtol=0, atol=0)
            self.assertEqual(sum(torch.count_nonzero(s[j]).item() for j in (2,3,5)), 0)
            obs = self.env.observe()
            goal = self.env.command_goal(5)
            objects = flashdex_object_features(self.env.object_state()).unsqueeze(1)
            logits = pi(obs.unsqueeze(1), goal, object_hist=objects)
            with patch("blinkmimic.env.wrist_step_target", wraps=wrist_step_target) as wrist, patch.object(
                self.env.robot, "set_joint_position_target", wraps=self.env.robot.set_joint_position_target
            ) as target:
                out = self.env.step_core(logits)
                wrist_values, _ = wrist_step_target(*wrist.call_args.args)
                return obs, goal, logits, out["a"], target.call_args.args[0], *wrist_values

        with torch.no_grad():
            baseline = run()
            teacher_goal = self.motion.goal(self.motion.clip_start, 1, teacher=True).clone()
            original = self.motion.root_p, self.motion.root_R, self.motion.q
            try:
                self.motion.root_p = original[0] + torch.tensor([.3,-.8,.42])
                self.motion.root_R = so3_exp(torch.tensor([[.9,-.5,.8]])) @ original[1]
                self.motion.q = original[2] + .8
                changed = run()
                self.assertFalse(torch.equal(teacher_goal, self.motion.goal(self.motion.clip_start, 1, teacher=True)))
            finally:
                self.motion.root_p, self.motion.root_R, self.motion.q = original
        self.assertEqual(max((a-b).abs().max().item() for a,b in zip(baseline,changed)), 0.0)
        print("teacher perturbation: obs, goal, logits, applied residual and actuator targets max diff 0.0")

    def test_zoh_future_perturbation(self):
        source = mujoco.MjModel.from_xml_path(self.source["source_scene"])
        with np.load(self.source["kinematic_npz_path"], allow_pickle=False) as archive:
            qpos = archive["qpos"].copy()
        hand = FoldedHand.native()
        frames = int(self.motion.clip_len[0])
        for cutoff in (0, 3, 4, 11):
            wrist, q, indices, _ = fold_commands(hand, source, qpos, frames)
            self.assertTrue(np.all(indices * 4 <= np.arange(frames)))
            changed = qpos.copy()
            changed[(cutoff//4)+1:, :28] += .25
            new_wrist, new_q, _, _ = fold_commands(hand, source, changed, frames)
            np.testing.assert_array_equal(wrist[:cutoff+1], new_wrist[:cutoff+1])
            np.testing.assert_array_equal(q[:cutoff+1], new_q[:cutoff+1])
            for nominal, altered in zip(smooth_commands(wrist, q, .45), smooth_commands(new_wrist, new_q, .45)):
                np.testing.assert_array_equal(nominal[:cutoff+1], altered[:cutoff+1])
        print("future source perturbation: ZOH and two-stage EMA wrist pose and fingers max diff 0.0")

    def test_smoothing_initialization_and_no_step_overshoot(self):
        wrist = np.zeros((60, 7), dtype=np.float64)
        wrist[:4, 3] = 1.
        wrist[4:, :3] = (1., -2., .5)
        # Deliberately flip the sign of the target quaternion.
        wrist[4:, 3:] = (-.5, 0., 0., -np.sqrt(.75))
        q = np.zeros((60, 22))
        q[4:] = np.linspace(-1., 1., 22)
        filtered, joints = smooth_commands(wrist, q, .45)
        np.testing.assert_array_equal(filtered[0], wrist[0])
        np.testing.assert_array_equal(joints[0], q[0])
        np.testing.assert_allclose(np.linalg.norm(filtered[:, 3:], axis=1), 1., rtol=0, atol=1e-15)
        angle = 2 * np.arctan2(filtered[:, 6], filtered[:, 3])
        target_angle = 2 * np.pi / 3
        self.assertTrue(((angle >= 0) & (angle <= target_angle)).all())
        self.assertTrue((np.diff(angle) >= 0).all())
        self.assertAlmostEqual(angle[4], .45 ** 2 * target_angle)
        np.testing.assert_allclose(filtered[4, :3], .45 ** 2 * wrist[4, :3])
        np.testing.assert_allclose(joints[4], .45 ** 2 * q[4])
        for a, b in ((filtered[:, :3], wrist[:, :3]), (joints, q)):
            self.assertTrue(((a >= b.min(axis=0)) & (a <= b.max(axis=0))).all())
            self.assertTrue((np.diff(a, axis=0) * b[-1] >= 0).all())

    def test_hold_extension_preserves_original_frames_and_freezes_endpoint(self):
        motion = MotionLib([self.file, self.file], self.kin, "cpu", self.robot.load_motion, causal_goal=True)
        motion.load_human_commands(opts.run/"train/commands")
        last = motion.clip_end.clone()
        start = motion.clip_start.clone()
        commands = motion.human_commands
        targets = motion.ref_state(last)
        extend_motion(motion, HOLD_STEPS)
        self.assertEqual(motion.clip_start.tolist(), [0, int(start[1]) + HOLD_STEPS])
        for clip in range(2):
            end = int(motion.clip_end[clip])
            frames = torch.arange(end - HOLD_STEPS + 1, end + 1)
            for field in ("p", "R", "q"):
                samples = getattr(motion.human_commands, field)
                original = getattr(commands, field)
                torch.testing.assert_close(samples[frames], original[last[clip]].expand_as(samples[frames]),
                                           rtol=0, atol=0)
                torch.testing.assert_close(samples[motion.clip_start[clip]:end-HOLD_STEPS+1],
                                           original[start[clip]:last[clip]+1], rtol=0, atol=0)
            p, R, v, w, joints, qd = motion.ref_state(frames)
            for value, original in zip((p, R, joints), (targets[0], targets[1], targets[4])):
                torch.testing.assert_close(value, original[clip].expand_as(value), rtol=0, atol=0)
            for value in (v, w, qd, motion.human_commands.v_local[frames], motion.human_commands.qd[frames]):
                self.assertFalse(bool(value.any()))
        self.assertIs(motion.human_commands.sha256, commands.sha256)

    def test_hold_outcome_requires_strict_mt_and_all_50_steps(self):
        endpoint = 9
        pos = np.zeros((endpoint + 1 + HOLD_STEPS, 3))
        vz = np.arange(len(pos)) * -.1
        contact = np.zeros(len(pos), dtype=bool)
        contact[-40:] = True
        pos[endpoint, 2] = -.04
        pos[-1, 2] = -.05
        result = measure_clip(pos, vz, contact, np.zeros(3), endpoint, True)
        self.assertTrue(result["hold_1s_pass"])
        self.assertEqual(result["final_pos_cm"], 4.)
        self.assertEqual(result["final_z_lag_cm"], -4.)
        self.assertAlmostEqual(result["final_vz_mps"], -.7)
        self.assertEqual(result["hold_1s_z_drop_cm"], -5.)
        self.assertEqual(result["hold_1s_contact_frac"], .8)
        self.assertFalse(measure_clip(pos, vz, contact, np.zeros(3), endpoint, False)["hold_1s_pass"])
        pos[endpoint + 2, 0] = .21
        result = measure_clip(pos, vz, contact, np.zeros(3), endpoint, True)
        self.assertFalse(result["hold_1s_pass"])
        self.assertEqual(result["hold_1s_early_fail_step"], 2)
        with self.assertRaises(ValueError):
            measure_clip(pos[:-1], vz[:-1], contact[:-1], np.zeros(3), endpoint, True)

    def test_train_only_hold_seam_causality_and_original_checkpoint_prefix(self):
        name = self.motion.names[0]
        with np.load(opts.run/"train/commands"/f"{name}.npz", allow_pickle=False) as cache:
            raw = dict(cache)
        alpha = .35
        nominal = hold_command_cache(raw, alpha)
        extended = hold_command_cache(raw, alpha, HOLD_STEPS)
        n = len(nominal["control_tick"])
        fields = ("command_root_pos", "command_root_quat_wxyz", "command_q_geo")
        for key in (*fields, "control_tick", "human_source_frame"):
            self.assertEqual(extended[key][:n].tobytes(), nominal[key].tobytes())
        self.assertTrue(np.all(extended["human_source_frame"][n:] == raw["human_source_frame"][-1]))
        for key in ("command_root_pos", "command_q_geo"):
            samples = raw[key].astype(np.float64)
            stage1 = samples[0]
            for sample in np.concatenate((samples[1:], samples[-1:])):
                stage1 = stage1 + alpha * (sample - stage1)
            expected_seam = nominal[key][-1] + alpha * (stage1 - nominal[key][-1])
            np.testing.assert_allclose(extended[key][n], expected_seam, atol=1e-7, rtol=0)
            np.testing.assert_allclose(extended[key][-1], raw[key][-1], atol=1e-6, rtol=0)
        tail_wrist = np.column_stack((raw[fields[0]], raw[fields[1]]))
        tail_wrist = np.concatenate((tail_wrist, np.repeat(tail_wrist[-1:], HOLD_STEPS, axis=0)))
        tail_q = np.concatenate((raw[fields[2]], np.repeat(raw[fields[2]][-1:], HOLD_STEPS, axis=0)))
        tail_wrist[n+1:, :3] += .3
        tail_wrist[n+1:, 3:] = np.roll(tail_wrist[n+1:, 3:], 1, axis=1)
        tail_q[n+1:] -= .2
        wrist, joints = smooth_commands(tail_wrist, tail_q, alpha)
        for expected, actual in zip((extended[key] for key in fields), (wrist[:, :3], wrist[:, 3:], joints)):
            self.assertEqual(expected[:n+1].tobytes(), actual[:n+1].tobytes())
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            training_dir, evaluation_dir = folder/"commands_train_hold50", folder/"commands_eval"
            training_dir.mkdir(), evaluation_dir.mkdir()
            training_path, evaluation_path = training_dir/f"{name}.npz", evaluation_dir/f"{name}.npz"
            np.savez_compressed(training_path, **extended)
            np.savez_compressed(evaluation_path, **nominal)
            checkpoint = dict(args=dict(human_command_dir=str(training_dir),
                                        human_command_sha256={name: hashlib.sha256(training_path.read_bytes()).hexdigest()}))
            adapted = checkpoint_for_nominal_commands(checkpoint, evaluation_dir)
            self.assertEqual(adapted["args"]["human_command_sha256"][name],
                             hashlib.sha256(evaluation_path.read_bytes()).hexdigest())
            self.assertNotEqual(adapted["args"]["human_command_sha256"], checkpoint["args"]["human_command_sha256"])
            nominal["command_q_geo"][1, 0] += .01
            np.savez_compressed(evaluation_path, **nominal)
            with self.assertRaisesRegex(ValueError, "differs from the checkpoint"):
                checkpoint_for_nominal_commands(checkpoint, evaluation_dir)

            teacher_path = folder/"teacher.npz"
            with np.load(self.file, allow_pickle=False) as archive:
                train_teacher = hold_teacher(archive, n)
                for key in ("root_pos", "root_quat_wxyz", "joint_pos", "object_pos", "object_quat_wxyz"):
                    np.testing.assert_array_equal(train_teacher[key][n-1:],
                                                  np.repeat(archive[key][n-1:n], HOLD_STEPS+1, axis=0))
            np.savez_compressed(teacher_path, **train_teacher)
            motion = MotionLib([str(teacher_path)], self.kin, "cpu", self.robot.load_motion, causal_goal=True)
            self.assertEqual(motion.clip_len.tolist(), [n + HOLD_STEPS])
            for v in (motion.root_v, motion.root_w, motion.qd, motion.object_v, motion.object_w):
                torch.testing.assert_close(v[n:], torch.zeros_like(v[n:]), rtol=0, atol=1e-5)

    def test_native_and_imagined_o1_targets(self):
        self.reset()
        wm = WorldModel(22,self.layout.dim,use_prev_action=True,hidden=(32,),object_state_dim=13,
                        object_rotation_geometry=True,action_dim=28,kinematic_wrist=True,dex_pd_target=True)
        raw = torch.linspace(-.06,.06,28).unsqueeze(0).requires_grad_()
        mdp = self.mdp
        namespace = trainer_functions(dict(torch=torch, motion=self.motion, mdp=mdp, K=5, robot=self.robot,
            args=SimpleNamespace(wrist_residual=True,action_mode="dex_residual", action_residual_scale=.5,
                                 action_residual_clip=.6,action_residual_ema=.4,wrist_translation_limit=LIMITS[0],
                                 wrist_rotation_limit=LIMITS[1],pi_object_error=False),
            OBJECT_STATE_DIM=13, CONTROL_DT=CONTROL_DT, imagined_action=imagined_action,
            finger_pd_target=finger_pd_target, wrist_step_target=wrist_step_target,
            _scene_context=lambda f:None,_hand_object=lambda S,O,f:None, normalize_xi=self.layout.normalize,
            pi=lambda *a,**k:raw, wm=wm))
        f, state, prev, xi = self.env.f.clone(), self.env.state(), self.env.a_prev.clone(), self.env.xi.clone()
        # Test at a ZOH boundary where the next command differs from the current one.
        f.fill_(3)
        self.env.f.copy_(f)
        objects = self.env.object_state()
        with patch.object(wm,"step",wraps=wm.step) as model:
            imagined = namespace["_imag_step"](state, objects, mdp.obs(state,prev,xi,f).unsqueeze(1), prev,
                                                f, xi, self.layout.normalize(xi), self.motion.goal(f,5))
            sent = model.call_args.kwargs
        with torch.no_grad(), patch("blinkmimic.env.wrist_step_target", wraps=wrist_step_target) as wrist, patch.object(
            self.env.robot,"set_joint_position_target",wraps=self.env.robot.set_joint_position_target
        ) as finger:
            real = self.env.step_core(raw)
            native_wrist, _ = wrist_step_target(*wrist.call_args.args)
            target = finger.call_args.args[0]
        torch.testing.assert_close(imagined[2], real["a"], rtol=0, atol=0)
        torch.testing.assert_close(sent["pd_target"], target, rtol=0, atol=0)
        for model_value, real_value in zip(sent["reference_root"], native_wrist):
            torch.testing.assert_close(model_value, real_value, rtol=0, atol=0)
        self.assertTrue((self.motion.command_joints(f) != self.motion.command_joints(f+1)).any())
        with patch.object(wm,"inputs",wraps=wm.inputs) as inputs:
            namespace["_wm_norm_data"](state, imagined[0], real["a"], prev, xi, f, objects, imagined[1])
            for model_value, real_value in zip(inputs.call_args.kwargs["reference_root"], native_wrist):
                torch.testing.assert_close(model_value, real_value, rtol=0, atol=0)
            torch.testing.assert_close(inputs.call_args.kwargs["pd_target"], target, rtol=0, atol=0)
        grad, = torch.autograd.grad(imagined[2].sum() + imagined[0][0].sum() + imagined[0][4].sum(), raw)
        self.assertTrue(torch.isfinite(grad).all())
        print("O1 native / _imag_step max diff 0.0 on 28 channels and both actuator targets; gradient finite")

    def test_o2_legacy_defaults(self):
        m = self.make_motion()
        frame = m.clip_start + 3
        torch.testing.assert_close(m.goal(frame,5), m.goal(frame,5,teacher=True), rtol=0, atol=0)
        raw = torch.linspace(-2,2,28).unsqueeze(0)
        prev = torch.zeros_like(raw)
        out = imagined_action(raw,prev,"dex_residual",True,.5,.6,.4)
        p,r,q = raw.tanh().split((3,3,22),-1)
        old = torch.cat(((.4*(WRIST_TRANSLATION*p)).clamp(-WRIST_TRANSLATION_STEP,WRIST_TRANSLATION_STEP),
                         (.4*(WRIST_ROTATION*r)).clamp(-WRIST_ROTATION_STEP,WRIST_ROTATION_STEP),.4*(.5*q)), -1)
        torch.testing.assert_close(out, old, rtol=0, atol=0)
        for a,b in zip(wuji_wrist_finger_costs(out,prev), wuji_wrist_finger_costs(out,prev,WRIST_TRANSLATION,WRIST_ROTATION)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        print("O2 default reference, action bounds and reward normalization are bitwise compatible")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run", type=Path, required=True)
    opts, test_args = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *test_args])
