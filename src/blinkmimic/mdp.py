"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .actions import WRIST_DIM, WRIST_ROTATION, WRIST_ROTATION_STEP, WRIST_TRANSLATION, WRIST_TRANSLATION_STEP, normalize_wrist_delta, validate_wrist_limits
from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_exp, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_dim(J: int, include_root_position_error: bool = False, action_dim: int | None = None) -> int:
    A = J if action_dim is None else action_dim
    return J + J + 3 + 3 + A + 6 + (3 if include_root_position_error else 0)


def obs_scale(J: int, include_root_position_error: bool = False, action_dim: int | None = None) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    A = J if action_dim is None else action_dim
    parts = (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(A), torch.ones(6))
    if include_root_position_error:
        parts += (torch.ones(3),)
    return torch.cat(parts)


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


def wuji_object_rot_score(angle_sq: torch.Tensor, rot_std: float) -> torch.Tensor:
    scale_sq = rot_std**2
    return 0.7 * torch.exp(-angle_sq / scale_sq) + 0.3 * torch.exp(-angle_sq / (16 * scale_sq))


def wuji_wrist_finger_costs(a, previous, translation_limit=WRIST_TRANSLATION, rotation_limit=WRIST_ROTATION):
    dp, dr, df = (a - previous).split((3, 3, a.shape[-1] - WRIST_DIM), dim=-1)
    wrist_rate = 0.5 * ((dp / WRIST_TRANSLATION_STEP).square().mean(-1)
                        + (dr / WRIST_ROTATION_STEP).square().mean(-1))
    finger_rate = (df / 0.05).square().mean(-1)
    magnitude = (0.5 * (a[..., :3] / translation_limit).square().mean(-1)
                 + 0.5 * (a[..., 3:6] / rotation_limit).square().mean(-1)
                 + (a[..., WRIST_DIM:] / 0.5).square().mean(-1))
    return wrist_rate, finger_rate, magnitude


@dataclass
class RewardCfg:
    # ``blinkmimic`` is the released analytic reward. ``wuji_v1`` is an
    # isolated hand-object A/B profile and is never selected implicitly.
    profile: str = "blinkmimic"
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    w_object_rel: float = 0.0
    object_rel_std: float = 0.05
    w_object_pose: float = 0.0
    object_pose_pos_std: float = 0.03
    object_pose_rot_std: float = 0.5235987755982988  # 30 degrees in radians
    object_pose_harmonic: bool = False
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    wuji_object_pose_weight: float = 0.5
    wuji_hand_object_weight: float = 0.3
    wuji_hand_tracking_weight: float = 0.2
    wuji_action_smooth_weight: float = -0.05
    wuji_object_pos_std: float = 0.03
    wuji_object_rot_std: float = 0.5235987755982988  # 30 degrees in radians
    wuji_hand_tracking_std: float = 0.08
    # Keep the weighted Wuji profile on the same per-step numerical scale as the
    # released reward. The four positive weights sum to one, while the released
    # reward has five unit-equivalent components before CONTROL_DT.
    wuji_reward_scale: float = MAX_STEP_REWARD / CONTROL_DT
    object_pose_mix: float = 0.0  # share of the BlinkMimic tracking budget transferred to object pose


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def flashdex_object_features(object_state: torch.Tensor, *, limit_velocity: bool = True) -> torch.Tensor:
    """Convert the training object slot to FlashDex's privileged observation layout.

    BlinkMimic stores relative position, rotation vector, relative linear velocity,
    relative angular velocity, and an active mask. FlashDex exposes position,
    quaternion, linear velocity, and angular velocity in the current wrist frame.
    Limit the velocity channels of new O2 policies smoothly; legacy checkpoints
    can still use their original normalization.
    The active mask is omitted because BlinkMimic selects one active object per env.
    """
    if object_state.shape[-1] != 13:
        raise ValueError(f"expected 13-dimensional object state, got {object_state.shape[-1]}")
    velocity = object_state[..., 6:12]
    if limit_velocity:
        velocity = torch.cat((velocity[..., :3].tanh(), (velocity[..., 3:] / 5.0).tanh()), dim=-1)
    return torch.cat((
        object_state[..., :3],
        mat_to_quat(so3_exp(object_state[..., 3:6])),
        velocity,
    ), -1)


def flashdex_object_error_features(S, object_state: torch.Tensor, frames: torch.Tensor, motion) -> torch.Tensor:
    """Build a 13-D privileged object-error input from current and reference state."""
    p, R = S[0], S[1]
    current_rel_p = object_state[..., :3]
    current_rel_R = so3_exp(object_state[..., 3:6])
    ref_rel_p = mv3(R.transpose(-1, -2), motion.object_p[frames] - p)
    ref_rel_R = mm3(R.transpose(-1, -2), motion.object_R[frames])
    error_R = mm3(ref_rel_R.transpose(-1, -2), current_rel_R)
    error_rot = so3_log(error_R)
    return torch.cat((
        current_rel_p - ref_rel_p,
        mat_to_quat(so3_exp(error_rot)),
        object_state[..., 6:12],
    ), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg(),
                 include_root_position_error: bool = False,
                 task_object_fail_m: float | None = None, wrist_residual: bool = False,
                 wrist_translation_limit: float = WRIST_TRANSLATION,
                 wrist_rotation_limit: float = WRIST_ROTATION,
                 proprio_only: bool = False):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.kinematic_root = getattr(kin, "kinematic_root", False)
        self.task_object_fail_m = task_object_fail_m
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.wrist_residual = wrist_residual
        self.set_wrist_limits(wrist_translation_limit, wrist_rotation_limit)
        self.action_dim = J + WRIST_DIM if wrist_residual else J
        self.include_root_position_error = include_root_position_error
        self.proprio_only = proprio_only
        self.obs_dim, self.xi_dim = obs_dim(J, include_root_position_error, self.action_dim), xi_dim
        if proprio_only:
            self.obs_dim -= 6 + (3 if include_root_position_error else 0)
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        if self.full_wrist_reference:
            self.critic_extra += 9  # world wrist position and full 6D rotation
        self.obs_noise = obs_noise(sensing, J, include_root_position_error, self.action_dim)[:self.obs_dim].to(dev)
        self.obs_scale = obs_scale(J, include_root_position_error, self.action_dim)[:self.obs_dim].to(dev)
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []

    def set_wrist_limits(self, translation_limit, rotation_limit):
        validate_wrist_limits(translation_limit, rotation_limit)
        self.wrist_translation_limit = translation_limit
        self.wrist_rotation_limit = rotation_limit

    @property
    def full_wrist_reference(self):
        return self.kinematic_root and not getattr(self.motion, "legacy_goal", False)

    def wrist_basis_t(self, R):
        return (R if self.full_wrist_reference else yaw_mat(R)).transpose(-1, -2)

    def align_reference_points(self, points, p, R, rp, rR, *, full_wrist):
        dR = mm3(R, rR.transpose(-1, -2))
        if not full_wrist:
            dR = yaw_mat(dR)
            p = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        return p.unsqueeze(-2) + mv3(dR.unsqueeze(-3), points - rp.unsqueeze(-2)), dR

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f, command_root=None) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        parts = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev)
        if self.proprio_only:
            return torch.cat(parts, -1)
        command_p, command_R = self.motion.command_root(f) if command_root is None else command_root
        rel = mat_to_6d(mm3(Rt, command_R))
        parts += (rel,)
        if self.include_root_position_error:
            parts += (mv3(self.wrist_basis_t(R), command_p - p),)
        return torch.cat(parts, -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0,
               object_state: torch.Tensor | None = None):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        ref_bp, dR = self.align_reference_points(m.body_p[f], p, R, rp, rR,
                                                  full_wrist=self.full_wrist_reference and c.profile == "wuji_v1")
        ref_bR = mm3(dR.unsqueeze(-3), m.body_R[f])
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
        e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        r_track = (
            torch.exp(-e_pos / c.body_pos_std**2)
            + torch.exp(-e_ori / c.body_ori_std**2)
            + torch.exp(-e_lv / c.body_linvel_std**2)
            + torch.exp(-e_av / c.body_angvel_std**2)
            + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
            + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
        )
        if c.object_pose_mix:
            r_track = r_track * (1.0 - c.object_pose_mix)
        action_delta = a - a_prev
        if self.wrist_residual:
            action_delta = normalize_wrist_delta(action_delta, self.wrist_translation_limit, self.wrist_rotation_limit)
        r_rate = action_delta.square().sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        if c.profile == "wuji_v1":
            if m.object_p is None or m.object_R is None:
                raise ValueError("wuji_v1 requires motion files with object_pos/object_quat_wxyz")
            if object_state is not None:
                if object_state.shape[-1] < 6:
                    raise ValueError("wuji_v1 object_state must contain relative position and rotation")
                # The privileged slot is expressed in the current robot-root frame.
                # Reconstruct the world pose only inside the reward. The causal Actor
                # receives neither this pose nor the derived error.
                cur_obj_p = p + mv3(R, object_state[..., :3])
                cur_obj_R = mm3(R, so3_exp(object_state[..., 3:6]))
            else:
                cur_obj_p, cur_obj_R = m.object_p[f], m.object_R[f]
            e_obj_pos = ((cur_obj_p - m.object_p[f]) ** 2).sum(-1)
            e_obj_rot = rot_angle_sq(cur_obj_R, m.object_R[f])
            pos_scale_sq = c.wuji_object_pos_std**2
            r_obj_pos = 0.7 * torch.exp(-e_obj_pos / pos_scale_sq) + 0.3 * torch.exp(-e_obj_pos / (25 * pos_scale_sq))
            r_obj_rot = wuji_object_rot_score(e_obj_rot, c.wuji_object_rot_std)
            r_obj_pose = 0.5 * (r_obj_pos + r_obj_rot)

            # Hand/object relation is measured in each frame's root coordinates,
            # which removes global translation while retaining the grasp geometry.
            if object_state is not None:
                cur_obj_rel = object_state[..., :3]
            else:
                cur_obj_rel = mv3(R.transpose(-1, -2), m.object_p[f] - p)
            hand_rel = mv3(R.transpose(-1, -2).unsqueeze(-3), bp[..., 1:, :] - p.unsqueeze(-2)) - cur_obj_rel.unsqueeze(-2)
            ref_hand_rel = mv3(m.root_R[f].transpose(-1, -2).unsqueeze(-3),
                               m.body_p[f][..., 1:, :] - m.object_p[f].unsqueeze(-2))
            e_hand_object = ((hand_rel - ref_hand_rel) ** 2).sum(-1).mean(-1)
            r_hand_object = torch.exp(-e_hand_object / c.object_rel_std**2)

            # Track the non-root hand bodies in the same root-anchored convention
            # used by the BlinkMimic reward, with the 8 cm keypoint scale used by MT.
            e_hand_track = ((ref_bp[..., 1:, :] - bp[..., 1:, :]) ** 2).sum(-1).mean(-1)
            r_hand_track = torch.exp(-e_hand_track / c.wuji_hand_tracking_std**2)
            if self.wrist_residual:
                wrist_rate, finger_rate, magnitude = wuji_wrist_finger_costs(
                    a, a_prev, self.wrist_translation_limit, self.wrist_rotation_limit)
                smooth_cost = 0.12 * wrist_rate + 0.08 * finger_rate + 0.015 * magnitude
            else:
                smooth_cost = -c.wuji_action_smooth_weight * action_delta.square().mean(-1)
            r = (
                c.wuji_object_pose_weight * r_obj_pose
                + c.wuji_hand_object_weight * r_hand_object
                + c.wuji_hand_tracking_weight * r_hand_track
                - smooth_cost
            ) * c.wuji_reward_scale * CONTROL_DT
        else:
            r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        w_object_pose = c.w_object_pose + c.object_pose_mix * (MAX_STEP_REWARD / CONTROL_DT)
        if w_object_pose:
            if m.object_p is None or m.object_R is None:
                raise ValueError("object-pose reward requires motion files with object_pos/object_quat_wxyz")
            if c.object_pose_mix and object_state is None:
                raise ValueError("object_pose_mix requires actual or predicted object state")
            if object_state is not None:
                cur_obj_p = p + mv3(R, object_state[..., :3])
                cur_obj_R = mm3(R, so3_exp(object_state[..., 3:6]))
            else:
                cur_obj_p, cur_obj_R = m.object_p[f], m.object_R[f]
            e_pose_p = ((cur_obj_p - m.object_p[f]) ** 2).sum(-1)
            e_pose_R = rot_angle_sq(cur_obj_R, m.object_R[f])
            pos_cost = e_pose_p / c.object_pose_pos_std**2
            rot_cost = e_pose_R / c.object_pose_rot_std**2
            if c.object_pose_harmonic:
                # Harmonic mean of exp(-cost) without dividing by a sum of tiny scores.
                worst_cost = torch.maximum(pos_cost, rot_cost)
                r_object_pose = 2.0 * torch.exp(-worst_cost) * torch.sigmoid((pos_cost - rot_cost).abs())
            else:
                r_object_pose = 0.5 * (torch.exp(-pos_cost) + torch.exp(-rot_cost))
            r = r + w_object_pose * r_object_pose * CONTROL_DT
        if c.w_object_rel:
            if c.profile == "wuji_v1":
                raise ValueError("wuji_v1 and --object_rel_reward are mutually exclusive")
            if m.object_p is None:
                raise ValueError("object-relative reward requires motion files with object_pos/object_quat_wxyz")
            if object_state is None:
                obj_p = m.object_p[f]
                rel = bp[..., 1:, :] - obj_p.unsqueeze(-2)
                rel_ref = m.body_p[f][..., 1:, :] - obj_p.unsqueeze(-2)
            else:
                if object_state.shape[-1] < 3:
                    raise ValueError("object_state must contain relative position")
                # The privileged object slot stores the object's position in the current robot-root frame.
                # Express the reference hand/object displacement in the reference root frame as well.
                rel = mv3(R.transpose(-1, -2).unsqueeze(-3), bp[..., 1:, :] - p.unsqueeze(-2))
                rel = rel - object_state[..., None, :3]
                rel_ref = mv3(m.root_R[f].transpose(-1, -2).unsqueeze(-3),
                              m.body_p[f][..., 1:, :] - m.object_p[f].unsqueeze(-2))
            e_obj = ((rel - rel_ref) ** 2).sum(-1).mean(-1)
            r_object = torch.exp(-e_obj / c.object_rel_std**2)
            r = r + c.w_object_rel * r_object * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (--ref_contact_fix), else the fixed 4.5 cm
            c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            out = {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
            if c.w_object_rel:
                out["object_rel"] = e_obj
            if w_object_pose:
                out["object_pose"] = r_object_pose
            if c.profile == "wuji_v1":
                out.update({
                    "wuji_object_pose": r_obj_pose,
                    "wuji_hand_object": r_hand_object,
                    "wuji_hand_tracking": r_hand_track,
                    "wuji_action_smooth": smooth_cost if self.wrist_residual else action_delta.square().mean(-1),
                })
                if self.wrist_residual:
                    out.update(wuji_wrist_rate=wrist_rate, wuji_finger_rate=finger_rate, wuji_residual_magnitude=magnitude)
            return r, out
        return r

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04,
                         *, object_state: torch.Tensor | None = None) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        if object_state is not None and self.task_object_fail_m is not None and self.motion.object_p is not None:
            obj_p = p + mv3(R, object_state[..., :3])
            e_obj_pos = torch.linalg.vector_norm(obj_p - self.motion.object_p[f], dim=-1)
            alive = alive * torch.sigmoid((self.task_object_fail_m - e_obj_pos) / 0.02)
        return 1 - alive

    def object_tracking_error(self, S, f, object_state):
        """Eight training-only pose errors for the current object reference."""
        p, R = S[:2]
        obj_p = p + mv3(R, object_state[..., :3])
        obj_R = mm3(R, so3_exp(object_state[..., 3:6]))
        e_p = self.motion.object_p[f] - obj_p
        e_rot = so3_log(mm3(obj_R.transpose(-1, -2), self.motion.object_R[f]))
        return torch.cat((mv3(R.transpose(-1, -2), e_p), e_rot,
                          torch.linalg.vector_norm(e_p, dim=-1, keepdim=True),
                          torch.linalg.vector_norm(e_rot, dim=-1, keepdim=True)), dim=-1)

    def critic_features(self, S, f, xi, object_state: torch.Tensor | None = None, *,
                        scene_ctx=None, hand_object=None) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        Ht = self.wrist_basis_t(R)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        ref_bp, _ = self.align_reference_points(m.body_p[f], p, R, rp, rR, full_wrist=self.full_wrist_reference)
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        parts = (invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi)
        if object_state is not None:
            parts += (object_state,)
        if scene_ctx is not None:
            parts += (scene_ctx,)
        if self.full_wrist_reference:
            parts += (p, mat_to_6d(R))
        if hand_object is not None:
            parts += (hand_object, self.object_tracking_error(S, f, object_state))
        return torch.cat(parts, -1)
