"""Regression checks for M2 query equivalence, frame bounds and resumed logging."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unittest

import torch
from torch.nn import functional as F

from blinkmimic.buffer import ReplayBuffer, assert_frame_indices
from blinkmimic.motion import MotionLib
from blinkmimic.object_sdf import GRID_SIZE, ObjectSDF
from blinkmimic.training_context import open_training_log


def loop_query(sdf, ids, points):
    values = points.new_zeros((*points.shape[:-1], 4))
    block = GRID_SIZE + 2
    for i in range(sdf.num_objects):
        lo, hi = sdf.lower[i].to(points), sdf.upper[i].to(points)
        clamped = points.clamp(lo, hi)
        coords = 2 * (clamped - lo) / (hi - lo) - 1
        grid = sdf.packed_grid[:, :, i * block + 1:(i + 1) * block - 1]
        result = F.grid_sample(grid, coords[None, :, :, None], mode="bilinear",
                               padding_mode="border", align_corners=True)
        result = result[0, :, :, :, 0].permute(1, 2, 0)
        outside = points - clamped
        offset = torch.linalg.vector_norm(outside, dim=-1, keepdim=True)
        normal = F.normalize(result[..., 1:], dim=-1, eps=1e-6)
        normal = torch.where(offset > 0, F.normalize(normal * (points == clamped) + outside / offset.clamp_min(1e-8),
                                                     dim=-1, eps=1e-6), normal)
        values = values + torch.cat((result[..., :1] + offset, normal), dim=-1) * (ids == i)[:, None, None]
    return values[..., 0], values[..., 1:]


class M2Test(unittest.TestCase):
    def test_packed_query_on_ten_objects(self):
        t0 = monotonic()
        paths = [Path(args.object_mjcf_dir) / name / ".isaac_usd" / "blinkmimic_dynamic.xml"
                 for name in Path(args.object_ids).read_text().split()]
        sdf = ObjectSDF(paths, args.cache_dir, "cuda")
        self.assertEqual(sdf.num_objects, 10)
        self.assertEqual(sdf.packed_grid.shape, (1, 4, 500, 48, 48))
        print(f"Ten-object SDF cache loaded in {monotonic() - t0:.2f} s", flush=True)
        torch.manual_seed(4)
        ids = torch.randperm(10, device="cuda")
        points = torch.rand(10, 40, 3, device="cuda")
        upper_face = (torch.arange(10, device="cuda") % 2).bool()
        points[:, 30:, :] = points[:, 30:, :] * 2 - .5
        for row, asset in enumerate(ids.tolist()):
            offset = asset * (GRID_SIZE + 2) + 1
            grid = sdf.packed_grid[0, 0, offset:offset+GRID_SIZE]
            closest = grid.abs().flatten().topk(5, largest=False).indices
            idx = torch.stack((closest % GRID_SIZE, closest // GRID_SIZE % GRID_SIZE,
                               closest // GRID_SIZE**2), -1)
            points[row, :5] = (idx + .125) / (GRID_SIZE - 1)

        lo, hi = sdf.lower[ids, None], sdf.upper[ids, None]
        p = lo + points * (hi - lo)
        # Write exact box faces, where the border-mode derivative is defined by
        # the sampler. Constructing hi via lo+(hi-lo) can land one ULP outside.
        p[:, 20:30, 2] = torch.where(upper_face, hi[:, 0, 2], lo[:, 0, 2])[:, None]
        p.requires_grad_()
        d_weight = torch.randn_like(p[..., 0])
        n_weight = .01 * torch.randn_like(p)

        def result(query):
            d, n = query(ids, p)
            grad, = torch.autograd.grad((d * d_weight).sum() + (n * n_weight).sum(), p)
            self.assertTrue(all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in (d, n, grad)))
            return d, n, grad

        self.assertTrue(all(buf.dtype == torch.float32 for buf in sdf.buffers()))
        expected = result(lambda ids, p: loop_query(sdf, ids, p))
        actual = result(torch.compile(sdf.query, fullgraph=True))
        errors = [(a - b).abs().max().item() for a, b in zip(actual, expected)]
        print(f"FP32 packed/grid loop CUDA errors (distance, normal, point gradient): {errors}", flush=True)
        self.assertLess(max(errors), 1e-4)

    def test_clip_end_and_replay_bounds(self):
        motion = MotionLib.__new__(MotionLib)
        motion.clip_id = torch.tensor([0, 0, 0, 1, 1])
        motion.clip_end = torch.tensor([2, 4])
        frames = torch.arange(5)
        assert_frame_indices(frames, 5, "test")
        torch.testing.assert_close(motion.next_frame(frames), torch.tensor([1, 2, 2, 4, 4]))
        for invalid in (-1, 5):
            with self.assertRaisesRegex(RuntimeError, "frame outside"):
                assert_frame_indices(torch.tensor([invalid]), 5, "test")
        buffer = ReplayBuffer(8, 2, "cpu", 22, 1, track_failures=True)
        self.assertEqual(buffer.failure_window_starts(3, 5).shape, (0, 2))
        buffer.size = 2
        self.assertEqual(buffer.failure_window_starts(3, 5).shape, (0, 2))

    def test_resume_log_header(self):
        header = "iteration,nonfinite,wm_obj_mm"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train_log.csv"
            with open_training_log(path, 1000, header) as stream:
                stream.write("1001,0,3.5\n")
            with open_training_log(path, 1001, header) as stream:
                stream.write("1002,0,3.4\n")
            self.assertEqual(path.read_text().splitlines(), [header, "1001,0,3.5", "1002,0,3.4"])
            path.write_text("")
            with open_training_log(path, 1002, header):
                pass
            self.assertEqual(path.read_text().splitlines(), [header])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    for flag in ("object_ids", "object_mjcf_dir", "cache_dir"):
        parser.add_argument(f"--{flag}", required=True)
    args, test_args = parser.parse_known_args()
    unittest.main(argv=[sys.argv[0], *test_args])
