import unittest

import mujoco
import numpy as np
import torch

from convert_spider_sharpa import (
    DATA_ROOT, FK_LIMIT_M, FULL_ROOT, FoldedHand, Rejected, body_fixed_support, inspect_left, object_identity,
    mapped_finger_ctrl, ordered_states, read_json, writable_output,
)
from blinkmimic.actions import filtered_dex_action
from curate_clean_dataset import choose_balanced_split, p95_finger_acceleration, replay_gate, solve_split
from replay_spider_sharpa import ACTION_CLIP, ACTION_SCALE, spider_ctrl_logits


class ConversionTests(unittest.TestCase):
    def test_exact_even_frame_sampling_does_not_move_qpos(self):
        states = np.zeros((2, 6, 35))
        states[...,31] = 1
        states[...,0] = np.arange(12).reshape(2, 6) / 100
        times = (np.arange(12).reshape(2,6) + 1)/100
        out, t, exact = ordered_states(states, times, True)
        np.testing.assert_array_equal(out, states.reshape(-1,35)[::2])
        np.testing.assert_array_equal(t, times.ravel()[::2])
        self.assertTrue(exact)

    def test_position_actuators_are_mapped_by_transmission_in_qpos_order(self):
        names = [f"joint_{index}" for index in range(22)]
        bodies = "".join(f'<body><joint name="{name}"/><geom size=".01"/></body>' for name in names)
        actuators = "".join(f'<position joint="{name}" kp="2"/>' for name in reversed(names))
        model = mujoco.MjModel.from_xml_string(
            f"<mujoco><worldbody>{bodies}</worldbody><actuator>{actuators}</actuator></mujoco>"
        )
        t = np.arange(12) / 100
        controls = np.arange(264).reshape(2, 6, 22)
        aligned = mapped_finger_ctrl(model, names, controls, t.reshape(2, 6), t[::2], True)
        np.testing.assert_array_equal(aligned, controls.reshape(12, 22)[::2, ::-1])
        interpolated = mapped_finger_ctrl(model, names, controls, t, t[::2] + .005, False)
        np.testing.assert_array_equal(interpolated, aligned + 11)

    def test_invalid_time_and_nonunit_object_are_rejected(self):
        states = np.zeros((5,35))
        states[:,31] = 1.
        with self.assertRaisesRegex(Rejected, "not_100hz"):
            ordered_states(states,np.arange(5)*.015,True)
        states[:,31] = 0
        with self.assertRaisesRegex(Rejected, "not_unit"):
            ordered_states(states,np.arange(5)/100,True)

    def test_left_hand_placeholder_and_nearby_hand(self):
        sentinel = np.broadcast_to([0.,0.,0.,1.,0.,0.,0.],(4,7)).copy()
        record = dict(qpos_wrist_left=sentinel.copy(),qpos_finger_left=sentinel[:,None,:].copy(),
                      qpos_obj_left=sentinel.copy(),qpos_obj_right=sentinel.copy())
        self.assertIsNone(inspect_left(record,False))
        record["qpos_wrist_left"][:,0] = .10
        with self.assertRaisesRegex(Rejected,"within_15cm"):
            inspect_left(record,False)

    def test_canonical_source_is_not_an_output_path(self):
        with self.assertRaisesRegex(Rejected,"unsafe_source_output"):
            writable_output(DATA_ROOT / "raw/oakink2_full/generated")
        if FULL_ROOT.is_dir():
            with self.assertRaisesRegex(Rejected,"unsafe_source_output"):
                writable_output(FULL_ROOT.resolve() / "generated")

    def test_episode_number_does_not_change_held_out_object_identity(self):
        j = "dexycb_04_right_024_bowl_20200903_111938_00"
        k = "dexycb_05_right_024_bowl_20200727_112002_01"
        self.assertEqual(object_identity("dexycb_lifted",j,{}),object_identity("dexycb_lifted",k,{}))


class PublishedSceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = FULL_ROOT / "processed/dexycb_lifted"
        trials = sorted((root / "sharpa/right").glob("*/*/trajectory_mjwp.npz"))
        if not trials:
            raise unittest.SkipTest("verified SPIDER archive is not mounted")
        cls.raw = trials[0]
        cls.scene = cls.raw.parents[1] / "scene.xml"
        cls.info = read_json(cls.scene.with_name("task_info.json"))

    def test_same_source_tip_locations_survive_free_wrist_folding(self):
        model = mujoco.MjModel.from_xml_path(str(self.scene))
        with np.load(self.raw, allow_pickle=False) as stream:
            frames, time, exact = ordered_states(stream["qpos"], stream["time"], True)
            joints = FoldedHand.native().joints
            ctrl = mapped_finger_ctrl(model, joints, stream["ctrl"], stream["time"], time, exact)
            indices = [np.flatnonzero(model.actuator_trnid[:, 0] == model.joint(name).id).item() for name in joints]
            np.testing.assert_array_equal(ctrl, stream["ctrl"].reshape(-1, model.nu)[::2, indices].astype(np.float32))
        wrist, finger, error, builtin, _ = FoldedHand.native().fold(model, frames)
        self.assertLess(error, FK_LIMIT_M)
        self.assertGreater(builtin, .005)
        self.assertEqual(wrist.shape, (len(frames), 7))
        np.testing.assert_array_equal(finger, frames[:, 6:28].astype(np.float32))

    def test_support_is_a_mesh_in_the_released_object(self):
        convex = FULL_ROOT / self.info["right_object_convex_dir"]
        support = body_fixed_support(sorted(convex.glob("*.obj")), self.info)
        self.assertEqual(support["type"], "body_fixed_source_hull")
        self.assertAlmostEqual(support["width_m"], self.info["plate_size"])


class GateTests(unittest.TestCase):
    def test_p95_degree_and_zero_residual_boundaries(self):
        self.assertEqual(p95_finger_acceleration(np.zeros((150,22))),0)
        native = dict(object_pos_m=.10,hand_contact_frac=.15,early_fail=False,contact_frames=15,
                      frames_executed=100,full_replay=True,ctrl_clip_frac=0.,ctrl_applied_error_rad=0.,
                      object_rot_deg=10.,early_fail_step=None,wrist_d2_mm=.2,finger_d2_deg=.1)
        r = {}
        replay_gate(r,native)
        self.assertEqual(r["status"],"eligible")
        for patch in ({"early_fail":True}, {"hand_contact_frac":.149}, {"object_pos_m":.101}, {"full_replay":False}):
            row = {}
            replay_gate(row,{**native,**patch})
            self.assertEqual(row["status"],"rejected_replay")

    def test_open_loop_command_executes_clipped_pd_target_at_ema_one(self):
        qpos = torch.rand(3, 22)
        control = qpos + torch.linspace(-1, 1, 22)
        logits, expected, clipped = spider_ctrl_logits(control, qpos)
        previous = torch.rand_like(logits)
        previous[:, :6] = 0  # the replay resets wrist residuals to zero
        applied = filtered_dex_action(logits, previous, ACTION_SCALE, ACTION_CLIP, 1.0)
        torch.testing.assert_close(applied[:, :6], torch.zeros(3, 6), rtol=0, atol=0)
        torch.testing.assert_close(applied[:, 6:] + qpos,
                                   qpos + (control - qpos).clamp(-ACTION_SCALE, ACTION_SCALE), rtol=0, atol=1e-6)
        torch.testing.assert_close(applied[:, 6:], expected, rtol=0, atol=1e-6)
        self.assertTrue(bool(clipped.any()))
        zero, expected, clipped = spider_ctrl_logits(qpos, qpos)
        self.assertEqual(torch.count_nonzero(zero), 0)
        self.assertEqual(torch.count_nonzero(expected), 0)
        self.assertFalse(bool(clipped.any()))

    def test_provisional_split_keeps_object_id_disjoint_with_distinct_visual_assets(self):
        rows = [dict(object_id=str(i//2),object_asset_id=str(i),source_dataset="hot3d_v2",
                     clip=str(i),hand_contact_frac=.25,it0_object_pos_cm=1.) for i in range(20)]
        train,test = solve_split(rows,False)
        self.assertEqual(len(test),6)
        self.assertTrue({r["object_id"] for r in train}.isdisjoint(r["object_id"] for r in test))

    def test_imbalanced_pool_keeps_minorities_and_minimizes_largest_source(self):
        eligible = []
        for source, size in (("dexycb_lifted", 2), ("oakink_lifted", 4), ("hot3d_v2", 14), ("hrdexdb_24f", 23)):
            eligible.extend(dict(source_dataset=source, object_id=f"{source}-{i}", clip=f"{source}-{i}",
                                 hand_contact_frac=.3, it0_object_pos_cm=1.) for i in range(size))
        train, test, bounds = choose_balanced_split(eligible)
        self.assertEqual(bounds, (2, 12))
        self.assertEqual(sum(row["source_dataset"] == "dexycb_lifted" for row in train), 2)
        self.assertEqual(sum(row["source_dataset"] == "oakink_lifted" for row in train), 4)
        self.assertEqual(len(train), 30)
        self.assertGreaterEqual(len(test), 6)

    def test_formal_split_balances_sources_and_keeps_both_gated_mugs(self):
        datasets = ["dexycb_lifted","hot3d_v2","hrdexdb_24f","oakink_lifted"]
        rows = [dict(object_id=f"released_{i}",source_dataset=datasets[i%4],clip=f"released_{i}",
                     hand_contact_frac=.3,it0_object_pos_cm=1.) for i in range(42)]
        rows += [dict(object_id=f"fresh_{i}",source_dataset="oakink2",clip=f"fresh_{i}",
                      hand_contact_frac=.25,it0_object_pos_cm=1.) for i in range(4)]
        rows += [dict(object_id="S10021",source_dataset="oakink2_legacy",clip=prefix,
                      hand_contact_frac=.5,it0_object_pos_cm=2.) for prefix in ("9decc2b1","4e9026b0")]
        train,test = solve_split(rows,True)
        self.assertGreaterEqual(len(train),30)
        self.assertGreaterEqual(len(test),6)
        self.assertEqual({r["clip"] for r in train if r["object_id"] == "S10021"}, {"9decc2b1", "4e9026b0"})
        for source in datasets:
            self.assertIn(sum(r["source_dataset"] == source for r in train), range(6, 9))
        self.assertTrue({r["object_id"] for r in train}.isdisjoint(r["object_id"] for r in test))


if __name__ == "__main__":
    unittest.main()
