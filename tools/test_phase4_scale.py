"""Phase 4 representation, trajectory dropout and evaluation aggregation checks."""

import ast
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from blinkmimic.evaluation_aggregation import merge_traces, wrist_smoothness
from blinkmimic.buffer import ReplayBuffer
from blinkmimic.networks import Policy, TacReconstruction
from blinkmimic.sharding import evaluation_shards, training_shard_layout
from blinkmimic.tacdfm import (
    PAD_DIM, PadContext, contacted_history, modality_dropout_mask, reconstruction_errors, reconstruction_proprio,
    reconstruction_target,
)
from audit_spider_scale import SOURCES
from build_spider_scale_inputs import choose_partition
from screen_spider_scale import physical_verdict


class Phase4Tests(unittest.TestCase):
    def test_dataset_selection_preserves_cohorts_and_accepts_nonexplosive_drift(self):
        def clips(source, start):
            return [dict(clip=f"clip-{j}-{k}", object_id=f"obj-{j}", source_dataset=source,
                         physical_sanity_passed="true", hand_contact_frac=".7")
                    for j in range(start, start+2) for k in range(2)]

        rows = [row for i, source in enumerate(SOURCES) for row in clips(source, 2*i)]
        with TemporaryDirectory() as temp:
            continuity = Path(temp)
            for split, row in (("train", rows[0]), ("holdout", rows[-1])):
                with (continuity/f"{split}_candidates.csv").open("w", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerow(row)
            splits = choose_partition(rows, continuity, 7, 4, 4, 4)
            self.assertIn(rows[0], splits["train"])
            self.assertIn(rows[-1], splits["holdout"])
            self.assertEqual(len(splits["train"]), 7)
            self.assertEqual(len(splits["holdout"]), 4)
            self.assertTrue({r["object_id"] for r in splits["train"]}.isdisjoint(
                r["object_id"] for r in splits["holdout"]))
            self.assertEqual({r["source_dataset"] for r in splits["holdout"]}, set(SOURCES))
        native = dict(nonfinite_native=False, full_replay=True, peak_object_displacement_per_step_m=.03,
                      object_pos_m=.5, hand_contact_frac=.2)
        self.assertEqual(physical_verdict(native), "")
        native["peak_object_displacement_per_step_m"] = 1.1
        self.assertEqual(physical_verdict(native), "one_step_object_ejection_at_least_one_metre")

    def test_balanced_decoder_uses_only_relative_kinematics(self):
        state = (torch.zeros(3, 3), torch.eye(3).repeat(3, 1, 1), torch.ones(3, 3), torch.randn(3, 3))
        obj = torch.randn(3, 13)
        target = reconstruction_target(state, obj)
        torch.testing.assert_close(target[:, 9:], obj[:, 6:12], rtol=0, atol=0)
        self.assertEqual(target.shape, (3, 15))
        self.assertEqual(reconstruction_errors(target, target).shape, (3, 4))
        dec = TacReconstruction(870, 64, kinematics_only=True)
        self.assertEqual((dec.proprio_encoder[0].in_features, dec.proprio_encoder[0].out_features), (870, 128))
        self.assertEqual((dec.proprio_encoder[3].in_features, dec.proprio_encoder[3].out_features), (128, 64))
        self.assertEqual((dec.decoder[0].in_features, dec.decoder[-1].out_features), (128, 15))
        touch, proprio = torch.randn(3, 64, requires_grad=True), torch.randn(3, 870, requires_grad=True)
        loss = dec.loss(touch, proprio, target, torch.tensor([True, True, False]))
        loss.backward()
        self.assertGreater(float(touch.grad[:2].abs().sum()), 0)
        self.assertGreater(float(proprio.grad[:2].abs().sum()), 0)
        self.assertTrue(torch.equal(touch.grad[2], torch.zeros_like(touch.grad[2])))
        self.assertEqual(TacReconstruction(870, 32).decoder[-1].out_features, 19)
        obs, p = torch.randn(3, 10, 78), torch.randn(3, 10, 3)
        R = torch.eye(3).expand(3, 10, -1, -1)
        relative = reconstruction_proprio(obs, p, R)
        self.assertEqual(relative.shape, (3, 870))
        torch.testing.assert_close(relative, reconstruction_proprio(obs, p + torch.tensor([1., 2., 3.]), R))

    def test_scale_finite_window_and_imagined_touch_detach(self):
        torch.manual_seed(14)
        enc = PadContext(128, 64, finite_window=True)
        window = torch.randn(2, 10, PAD_DIM)
        sequence = torch.cat((window, torch.randn(2, 116, PAD_DIM), window), 1)
        cache = None
        matched = []
        with torch.no_grad():
            for t, frame in enumerate(sequence.unbind(1), 1):
                cache, z = enc.step(frame, cache)
                if t in (10, 136):
                    matched.append(z)
        torch.testing.assert_close(*matched, atol=1e-6, rtol=0)
        cache, _ = enc.warm_start(window, torch.ones(2, 10, dtype=torch.bool))
        prediction = torch.randn(2, PAD_DIM, requires_grad=True)
        _, z = enc.imagined_step(prediction, cache)
        z.square().sum().backward()
        self.assertIsNone(prediction.grad)
        for layer in (enc.pad_mlp, enc.gru, enc.to_z):
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters()))
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in layer.parameters()))
        rb = ReplayBuffer(16, 1, "cpu", 22, 2, tactile_dim=PAD_DIM, command_dr=True)
        frame = {key: value[0].clone() for key, value in rb.data.items()}
        frame["tactile"].fill_(1.)
        rb.add(frame)
        start, history = rb.starts_at(torch.tensor([0]), torch.tensor([0]), 10)
        self.assertNotIn("tactile_properties", start)
        self.assertEqual(history["tactile_valid"].sum().item(), 1)
        self.assertTrue(torch.equal(history["tactile"][:, :-1], torch.zeros(1, 9, PAD_DIM)))

    def test_training_dropout_is_trajectory_constant_and_decoder_sees_undropped_context(self):
        generator = torch.Generator().manual_seed(9)
        drawn = modality_dropout_mask(torch.empty(20000, 64), generator=generator)
        self.assertAlmostEqual(float(drawn.float().mean()), .15, delta=.008)
        batch = 10
        selected = (torch.arange(batch) % 4 == 0)[:, None]
        pi = Policy(78, 5, 28, hist=10, enc_hidden=(16,), dec_hidden=(16,),
                    context_dim=64, context_hidden=128, context_z_dim=64,
                    physical_tactile=True, tactile_v2=True)
        rec = TacReconstruction(870, 64, kinematics_only=True)
        state = (torch.randn(batch, 3), torch.eye(3).repeat(batch, 1, 1))
        raw_touch = torch.randn(batch, 10, PAD_DIM)
        raw_touch[..., 0] = 1.
        obs = torch.randn(batch, 10, 78)
        wrist = (torch.randn(batch, 10, 3), torch.eye(3).expand(batch, 10, 3, 3))
        valid = torch.ones(batch, 10, dtype=torch.bool)
        samples = dict(s=state, object_s=torch.randn(batch, 13), xi=torch.zeros(batch, 2),
                       f=torch.zeros(batch, dtype=torch.long), a_prev=torch.zeros(batch, 28))
        history = dict(o=obs, s=wrist, tactile=raw_touch, tactile_valid=valid)
        consumed = []

        def imagine(S, O, hist, action, f, xi, xi_n, g, context, obj, bias, geometry):
            consumed.append(context.detach().clone())
            return S, O, action, hist, f + 1, g, obj, action

        source = Path(__file__).resolve().parents[1] / "src/blinkmimic/train.py"
        fn = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == "policy_update")
        boundary = next(i for i, node in enumerate(fn.body) if isinstance(node, ast.Assign)
                        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "flat")
        fn.body = fn.body[:boundary] + ast.parse("return aux_loss").body
        mock = Mock(return_value=selected)
        ns = dict(torch=torch, dev="cpu", args=SimpleNamespace(pi_batch=batch, horizon=24, blind_actor=True,
                  tactile_gru=False, tacdfm=True, tacdfm_v2=True, tacdfm_scale=True, wrist_residual=True),
                  sample_valid_starts=lambda *a: (samples, history), unflatten_state=lambda x: x,
                  OBJECT_STATE_DIM=13, hand_object_dim=0, normalize_xi=lambda x: x, pipe=SimpleNamespace(stateful=False),
                  pi=pi, reconstruction=rec, reconstruction_target=reconstruction_target,
                  reconstruction_proprio=reconstruction_proprio,
                  contacted_history=contacted_history, modality_dropout_mask=mock, wm=Mock(),
                  set_requires_grad=lambda *unused: None, PI_OBJECT=False,
                  _actor_goal=lambda *a: torch.zeros(batch, 5), imag_step=imagine,
                  _pd_target=lambda *a: None,
                  predict_tactile_c=lambda *a: torch.zeros(batch, PAD_DIM))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), str(source), "exec"), ns)
        actual = ns["policy_update"]()
        mock.assert_called_once()
        full = pi.tactile_encoder(raw_touch, valid)
        expected = rec.loss(full, reconstruction_proprio(pi.obs_norm(obs), *wrist), reconstruction_target(state, samples["object_s"]),
                            contacted_history(raw_touch, valid), update=False)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(len(consumed), 24)
        for z in consumed:
            self.assertTrue(torch.equal(z.eq(0).all(-1), selected[:, 0]))
        consumed.clear()
        ns["policy_update"](update_actor=False)
        mock.assert_called_once()
        self.assertTrue(all(not z.eq(0).all(-1).any() for z in consumed))
        evaluator = source.with_name("evaluate.py").read_text()
        self.assertNotIn("modality_dropout_mask", evaluator)

    def test_shards_are_disjoint_and_trace_offsets_follow_original_order(self):
        layout = training_shard_layout([str(i) for i in range(130)], 28, 500)
        self.assertEqual([(len(row["assets"]), row["worlds"]) for row in layout], [(26, 100)] * 5)
        self.assertEqual(len({asset for row in layout for asset in row["assets"]}), 130)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b = root / "a.npz", root / "b.npz"
            np.savez_compressed(a, object_id="first", names=["a"], clip_len=[3], clip_start=[0],
                                f=[[0], [1]], alive=[[True], [True]], ref=np.arange(3))
            np.savez_compressed(b, object_id="second", names=["b"], clip_len=[4], clip_start=[0],
                                f=[[0], [1], [2]], alive=[[True], [True], [True]], ref=np.arange(4))
            self.assertEqual(evaluation_shards([str(a), str(b)], 1), [[str(a)], [str(b)]])
            merge_traces([b, a], root / "all.npz", starts="clip_start", lengths="clip_len", frames="f",
                         time_fields=("alive",), clip_fields=(), refs=("ref",))
            with np.load(root / "all.npz", allow_pickle=False) as blended:
                np.testing.assert_array_equal(blended["names"], ["a", "b"])
                np.testing.assert_array_equal(blended["clip_start"], [0, 3])
                np.testing.assert_array_equal(blended["f"], [[0, 3], [1, 4], [1, 5]])
                np.testing.assert_array_equal(blended["alive"][-1], [False, True])
                np.testing.assert_array_equal(blended["ref"], [0, 1, 2, 0, 1, 2, 3])
        smooth = wrist_smoothness([10., 11., 12., 13.], [10, 10, 10, 10], [2., 3.])
        self.assertAlmostEqual(smooth["mod4_ratio"], 1.3)
        self.assertEqual(smooth["wrist_d2_contact_mm"], 2.5)


if __name__ == "__main__":
    unittest.main()
