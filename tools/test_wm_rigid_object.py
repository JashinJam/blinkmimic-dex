"""A zero physical increment must leave the object fixed in world coordinates."""

import unittest

import torch

from blinkmimic.networks import WorldModel
from blinkmimic.rotations import mm3, mv3, so3_exp


class RigidObjectTest(unittest.TestCase):
    def test_zero_increment_changes_coordinates_only(self):
        torch.manual_seed(0)
        batch = 16
        p0, theta0, v0, w0 = (0.2 * torch.randn(batch, 3) for _ in range(4))
        R0 = so3_exp(theta0)
        q = torch.zeros(batch, 22)
        S = (p0, R0, v0, w0, q, q)
        O = torch.cat((0.2 * torch.randn(batch, 12), torch.ones(batch, 1)), -1)
        delta = (torch.rand(batch, 6) - 0.5) * torch.tensor([0.01] * 3 + [0.10472] * 3)
        delta[0] = torch.tensor([0.005, 0, 0, 0, 0, 0.05236])
        delta.requires_grad_()
        p1 = p0 + delta[..., :3]
        R1 = mm3(R0, so3_exp(delta[..., 3:]))
        v1, w1 = (torch.randn(batch, 3) for _ in range(2))
        wrist = (p1, R1, v1, w1)

        wm = WorldModel(22, 1, use_prev_action=True, hidden=(16,), object_state_dim=13,
                        object_rotation_geometry=True, action_dim=28, kinematic_wrist=True)
        action = torch.cat((delta, q), -1)
        S1, O1 = wm.step(S, action, torch.zeros_like(action), torch.zeros(batch, 1), O, reference_root=wrist)
        world_p = p1 + mv3(R1, O1[..., :3])
        expected_p = p0 + mv3(R0, O[..., :3])
        drift = (world_p - expected_p).norm(dim=-1).max().item()
        self.assertLess(drift, 1e-6)
        gradient, = torch.autograd.grad(world_p.sum(), delta)
        self.assertLess(gradient.abs().max().item(), 1e-6)
        torch.testing.assert_close(mm3(R1, so3_exp(O1[..., 3:6])), mm3(R0, so3_exp(O[..., 3:6])),
                                   atol=1e-6, rtol=0)
        torch.testing.assert_close(v1 + mv3(R1, O1[..., 6:9]), v0 + mv3(R0, O[..., 6:9]), atol=1e-6, rtol=0)
        torch.testing.assert_close(w1 + mv3(R1, O1[..., 9:12]), w0 + mv3(R0, O[..., 9:12]), atol=1e-6, rtol=0)
        torch.testing.assert_close(O1[..., -1], O[..., -1], atol=0, rtol=0)
        targets = wm.targets(S, S1, O, O1)
        self.assertLess(targets.abs().max().item(), 1e-6)
        print(f"max world object drift {drift:.3g} m; max wrist-to-object gradient {gradient.abs().max():.3g}")


if __name__ == "__main__":
    unittest.main()
