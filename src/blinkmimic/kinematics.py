"""Differentiable forward kinematics of the robot in torch, built from its MJCF.

The same FK computes tracked-body poses and velocities for the reference motion, for logged
simulator states, and for world-model predictions, so the analytic reward head matches the
reward the simulator transitions are labeled with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch

from .rotations import axis_angle_to_mat, mm3, mv3, quat_to_mat

if TYPE_CHECKING:
    from .robot import RobotSpec


class Kinematics:
    def __init__(self, robot: RobotSpec, device: str):
        m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
        self.device = device
        self.kinematic_root = robot.kinematic_root
        tracked = robot.tracked_bodies
        jname_to_idx = {n: i for i, n in enumerate(robot.joint_names)}
        # moving bodies in tree order (mujoco orders parents before children)
        bodies, parent, joint_idx, axes, offs_p, offs_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            name = m.body(b).name
            if m.body_jntnum[b] == 0:
                continue  # fixed links are merged visually only; none are tracked
            jid = m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1)
                joint_idx.append(-1)
            else:
                pb = m.body_parentid[b]
                while pb not in mj_to_local:  # skip fixed parents
                    raise RuntimeError(f"fixed parent for {name}")
                parent.append(mj_to_local[pb])
                joint_idx.append(jname_to_idx[m.joint(jid).name])
            axes.append(m.jnt_axis[jid].copy())
            offs_p.append(m.body_pos[b].copy())
            offs_R.append(m.body_quat[b].copy())
        self.body_names = bodies
        self.parent = parent
        self.joint_idx = joint_idx
        self.axes = torch.tensor(np.array(axes), dtype=torch.float32, device=device)
        self.off_p = torch.tensor(np.array(offs_p), dtype=torch.float32, device=device)
        self.off_R = quat_to_mat(torch.tensor(np.array(offs_R), dtype=torch.float32, device=device))
        self.tracked_idx = [bodies.index(n) for n in tracked]
        self.num_bodies = len(bodies)
        requested_sites = tuple(dict.fromkeys(robot.evaluation_tip_sites + robot.evaluation_keypoint_sites))
        site_ids = {m.site(i).name: i for i in range(m.nsite)}
        missing_sites = [name for name in requested_sites if name not in site_ids]
        if missing_sites:
            raise ValueError(f"{robot.name}: evaluation sites missing from MJCF {missing_sites}")
        site_body, site_pos = [], []
        for name in requested_sites:
            sid = site_ids[name]
            body_id = int(m.site_bodyid[sid])
            if body_id not in mj_to_local:
                raise ValueError(f"{robot.name}: evaluation site {name} has an unsupported fixed parent body")
            site_body.append(mj_to_local[body_id])
            site_pos.append(m.site_pos[sid].copy())
        self.evaluation_site_names = requested_sites
        self.evaluation_site_body = tuple(site_body)
        self.evaluation_site_pos = torch.tensor(np.array(site_pos), dtype=torch.float32, device=device) \
            if site_pos else torch.empty((0, 3), dtype=torch.float32, device=device)
        self.evaluation_site_index = {name: i for i, name in enumerate(requested_sites)}
        self.evaluation_tip_indices = tuple(self.evaluation_site_index[name] for name in robot.evaluation_tip_sites)
        self.evaluation_keypoint_indices = tuple(self.evaluation_site_index[name] for name in robot.evaluation_keypoint_sites)
        self.contact_site_indices = self.evaluation_tip_indices + self.evaluation_keypoint_indices[::2]
        # joint limits (in joint_names order)
        lo, hi = np.zeros(robot.num_joints), np.zeros(robot.num_joints)
        for j in range(m.njnt):
            n = m.joint(j).name
            if n in jname_to_idx:
                lo[jname_to_idx[n]], hi[jname_to_idx[n]] = m.jnt_range[j]
        self.q_lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.q_hi = torch.tensor(hi, dtype=torch.float32, device=device)

    def _forward_all(self, p, R, v, w, q, qd):
        P, Rs, V, W = [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies, [None] * self.num_bodies
        for i in range(self.num_bodies):
            par = self.parent[i]
            if par < 0:
                P[i], Rs[i], V[i], W[i] = p, R, v, w
                continue
            j = self.joint_idx[i]
            Rp = Rs[par]
            pi = P[par] + mv3(Rp, self.off_p[i])
            R_off = mm3(Rp, self.off_R[i])
            Ri = mm3(R_off, axis_angle_to_mat(self.axes[i], q[..., j]))
            axis_w = mv3(R_off, self.axes[i])
            wi = W[par] + axis_w * qd[..., j : j + 1]
            vi = V[par] + torch.cross(W[par], pi - P[par], dim=-1)
            P[i], Rs[i], V[i], W[i] = pi, Ri, vi, wi
        return P, Rs, V, W

    def forward(self, p, R, v, w, q, qd, all_bodies: bool = False):
        """Tracked-body world positions, rotations, linear (link-origin) and angular velocities.

        Args:
            p, R, v, w: root position (B,3), rotation (B,3,3), world lin/ang velocity (B,3).
            q, qd: joint positions/velocities (B,J) in joint_names order.
        """
        P, Rs, V, W = self._forward_all(p, R, v, w, q, qd)
        idx = range(self.num_bodies) if all_bodies else self.tracked_idx
        return (
            torch.stack([P[i] for i in idx], -2),
            torch.stack([Rs[i] for i in idx], -3),
            torch.stack([V[i] for i in idx], -2),
            torch.stack([W[i] for i in idx], -2),
        )

    def evaluation_sites(self, p, R, v, w, q, qd):
        """World positions of the robot's configured evaluation sites.

        Sites are fixed offsets on moving MJCF bodies. They are used for the strict MT
        fingertip and hand-keypoint metrics, while the ordinary tracking reward continues
        to use its configured tracked bodies.
        """
        if not self.evaluation_site_names:
            return p.new_empty((*p.shape[:-1], 0, 3))
        P, Rs, _, _ = self._forward_all(p, R, v, w, q, qd)
        return torch.stack(
            [P[body] + mv3(Rs[body], self.evaluation_site_pos[i])
             for i, body in enumerate(self.evaluation_site_body)], -2
        )

    def hand_contact_points(self, p, R, v, w, q, qd):
        """World palm, five tips, five proximal sites, and velocities at palm/tips."""
        if len(self.evaluation_tip_indices) != 5 or len(self.contact_site_indices) != 10:
            raise ValueError("hand contact features require five fingertip and five proximal sites")
        P, Rs, V, W = self._forward_all(p, R, v, w, q, qd)
        points, velocities = [p], [v]
        for j, site in enumerate(self.contact_site_indices):
            body = self.evaluation_site_body[site]
            offset = mv3(Rs[body], self.evaluation_site_pos[site])
            points.append(P[body] + offset)
            if j < 5:
                velocities.append(V[body] + torch.cross(W[body], offset, dim=-1))
        return torch.stack(points, dim=-2), torch.stack(velocities, dim=-2)
